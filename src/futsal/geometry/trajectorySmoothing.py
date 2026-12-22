import math
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from futsal.inventory.catalog import readYaml

smoothingFields = ("schemaVersion", "framesPerSecond", "windowFrames", "polynomialOrder", "minWindowFrames",
                   "maxSpeedMetersPerSecond")


def loadSmoothingConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != set(smoothingFields):
        raise ValueError("Unexpected or missing trajectory smoothing configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only trajectory smoothing schemaVersion 1 is supported.")
    for key in ("framesPerSecond", "maxSpeedMetersPerSecond"):
        value = config[key]
        if type(value) not in {int, float} or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be a positive finite number.")
    order = config["polynomialOrder"]
    if type(order) is not int or order < 0:
        raise ValueError("polynomialOrder must be a non-negative integer.")
    for key in ("minWindowFrames", "windowFrames"):
        value = config[key]
        if type(value) is not int or value % 2 == 0 or value <= order:
            raise ValueError(f"{key} must be an odd integer greater than polynomialOrder.")
    if config["windowFrames"] < config["minWindowFrames"]:
        raise ValueError("windowFrames must be at least minWindowFrames.")
    return config, evidence


def gateRadiusMeters(config):
    """Farthest a player at the maximum speed can be from the middle of one smoothing window."""
    return config["maxSpeedMetersPerSecond"] * config["windowFrames"] / (2 * config["framesPerSecond"])


def evaluatePolynomial(coefficients, offsets):
    return np.vander(offsets, len(coefficients), increasing=True) @ coefficients


def savitzkyGolay(points, window, order):
    """Least-squares polynomial smoothing of consecutive points.

    Interior points take the value of the polynomial fitted to their centred window; the first and
    last half windows take the polynomial fitted to the first and last full window.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    half = window // 2
    offsets = np.arange(-half, half + 1, dtype=float)
    fit = np.linalg.pinv(np.vander(offsets, order + 1, increasing=True))
    smoothed = np.empty_like(points)
    windows = sliding_window_view(points, window, axis=0)
    smoothed[half:len(points) - half] = windows @ fit[0]
    smoothed[:half] = evaluatePolynomial(fit @ points[:window], offsets[:half])
    smoothed[len(points) - half:] = evaluatePolynomial(fit @ points[-window:], offsets[half + 1:])
    return smoothed


def gateFragment(points, config):
    """Mask of positions within the gate radius of their centred, edge-truncated window median."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    half, radius = config["windowFrames"] // 2, gateRadiusMeters(config)
    medians = np.asarray([np.median(points[max(0, index - half):index + half + 1], axis=0)
                          for index in range(len(points))]).reshape(-1, 2)
    return np.linalg.norm(points - medians, axis=1) <= radius


def consecutiveRuns(rows):
    runs, current = [], []
    for row in rows:
        if row["positionStatus"] != "valid":
            current = []
            continue
        if current and current[-1]["frameIndex"] + 1 != row["frameIndex"]:
            current = []
        if not current:
            runs.append(current)
        current.append(row)
    return runs


def smoothRun(run, config):
    window = min(config["windowFrames"], len(run) if len(run) % 2 else len(run) - 1)
    if window < config["minWindowFrames"]:
        for row in run:
            row["smoothing"] = "shortFragment"
        return
    points = [(row["courtXMeters"], row["courtYMeters"]) for row in run]
    for row, (x, y) in zip(run, savitzkyGolay(points, window, config["polynomialOrder"]), strict=True):
        row.update(courtXMeters=float(x), courtYMeters=float(y), smoothing="smoothed")


def smoothTrack(rows, config):
    """Gate and smooth the valid court positions of one track in place.

    Gated positions become implausiblePosition and split their run like any other invalid position.
    Returns the number of gated positions.
    """
    rows.sort(key=lambda row: row["frameIndex"])
    for row in rows:
        row.update(rawCourtXMeters=row["courtXMeters"], rawCourtYMeters=row["courtYMeters"], smoothing=None)
    gated = 0
    for run in consecutiveRuns(rows):
        keep = gateFragment([(row["rawCourtXMeters"], row["rawCourtYMeters"]) for row in run], config)
        for row, kept in zip(run, keep, strict=True):
            if not kept:
                row.update(positionStatus="implausiblePosition", courtXMeters=None, courtYMeters=None)
                gated += 1
    for run in consecutiveRuns(rows):
        smoothRun(run, config)
    return gated
