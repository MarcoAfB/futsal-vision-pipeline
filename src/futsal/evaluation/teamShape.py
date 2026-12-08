import math
from pathlib import Path

import numpy as np

from futsal.inventory.catalog import readYaml

shapeMetrics = ("centroidXMeters", "centroidYMeters", "widthMeters", "depthMeters", "ownGoalDistanceMeters")


def loadShapeConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != {"schemaVersion", "minPlayers", "includeGoalkeepers", "framesPerSecond"}:
        raise ValueError("Unexpected or missing team shape configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only team shape schemaVersion 1 is supported.")
    if type(config["minPlayers"]) is not int or config["minPlayers"] < 2:
        raise ValueError("minPlayers must be an integer of at least 2.")
    if type(config["includeGoalkeepers"]) is not bool:
        raise ValueError("includeGoalkeepers must be true or false.")
    rate = config["framesPerSecond"]
    if type(rate) not in {int, float} or not math.isfinite(rate) or rate <= 0:
        raise ValueError("framesPerSecond must be a positive finite number.")
    return config, evidence


def frameShape(points, team, length):
    """Centroid and extent of one team's visible positions in one frame, in court metres.

    Depth runs along the court length and width across it. The own goal distance assumes that
    team A defends Side A in the clip.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    centroidX, centroidY = points.mean(axis=0)
    return {"centroidXMeters": float(centroidX), "centroidYMeters": float(centroidY),
            "widthMeters": float(np.ptp(points[:, 1])), "depthMeters": float(np.ptp(points[:, 0])),
            "ownGoalDistanceMeters": float(centroidX if team == "A" else length - centroidX)}


def distribution(values):
    if not values:
        return None
    first, median, third = np.percentile(values, [25, 50, 75])
    return {"mean": float(np.mean(values)), "median": float(median), "p25": float(first), "p75": float(third)}
