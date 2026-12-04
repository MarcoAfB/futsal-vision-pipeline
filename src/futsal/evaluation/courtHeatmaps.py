import math
from pathlib import Path

import numpy as np

from futsal.inventory.catalog import readYaml

lengthFields = ("zoneCellMeters", "displayCellMeters", "smoothingSigmaMeters")
thirdNames = ("sideA", "middle", "sideB")


def loadHeatmapConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != {"schemaVersion", "minTrackPositions", *lengthFields}:
        raise ValueError("Unexpected or missing heatmap configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only heatmap schemaVersion 1 is supported.")
    for key in lengthFields:
        if type(config[key]) not in {int, float} or not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive finite number of metres.")
    if type(config["minTrackPositions"]) is not int or config["minTrackPositions"] < 1:
        raise ValueError("minTrackPositions must be a positive integer.")
    return config, evidence


def asPoints(points):
    return np.asarray(points, dtype=float).reshape(-1, 2)


def gridCells(points, court, cell):
    """Cell indices of court positions; positions in the margin are clamped into the edge cell."""
    columns = math.ceil(court["length"] / cell - 1e-9)
    rows = math.ceil(court["width"] / cell - 1e-9)
    points = asPoints(points)
    x = np.clip(np.floor(points[:, 0] / cell).astype(int), 0, columns - 1)
    y = np.clip(np.floor(points[:, 1] / cell).astype(int), 0, rows - 1)
    return x, y, (columns, rows)


def inMargin(points, court):
    points = asPoints(points)
    return int(((points[:, 0] < 0) | (points[:, 0] > court["length"]) |
                (points[:, 1] < 0) | (points[:, 1] > court["width"])).sum())


def zoneCounts(points, court, cell):
    x, y, shape = gridCells(points, court, cell)
    counts = np.zeros(shape, dtype=int)
    np.add.at(counts, (x, y), 1)
    return counts


def shares(counts):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    return counts / total if total else None


def thirdShares(points, court):
    points = asPoints(points)
    if not len(points):
        return None
    thirds = np.clip(np.floor(3 * points[:, 0] / court["length"]).astype(int), 0, 2)
    return dict(zip(thirdNames, (np.bincount(thirds, minlength=3) / len(points)).tolist(), strict=True))


def totalVariation(first, second):
    if first is None or second is None:
        return None
    return float(0.5 * np.abs(np.asarray(first) - np.asarray(second)).sum())


def centroid(points):
    points = asPoints(points)
    return points.mean(axis=0).tolist() if len(points) else None


def dispersion(points):
    """Root-mean-square distance in metres from the centroid."""
    points = asPoints(points)
    if not len(points):
        return None
    return float(np.sqrt(((points - points.mean(axis=0)) ** 2).sum(axis=1).mean()))


def smoothAxis(values, sigmaCells, axis):
    radius = max(1, math.ceil(3 * sigmaCells))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigmaCells) ** 2)
    kernel /= kernel.sum()
    size = values.shape[axis]
    return np.apply_along_axis(lambda row: np.convolve(row, kernel)[radius:radius + size], axis, values)


def densityGrid(points, court, cell, sigmaMeters):
    """Smoothed share of positions per display cell, indexed [y, x]; used for figures only."""
    counts = zoneCounts(points, court, cell).astype(float)
    if not counts.sum():
        return None
    smoothed = smoothAxis(smoothAxis(counts, sigmaMeters / cell, 0), sigmaMeters / cell, 1)
    return (smoothed / smoothed.sum()).T
