import math
from collections import Counter
from itertools import pairwise
from pathlib import Path

from futsal.inventory.catalog import readYaml

teamStates = ("teamA", "teamB")
frameStates = ("teamA", "teamB", "contested", "unlabelled", "free", "noBall", "ambiguousBall")
timelineStates = ("teamA", "teamB", "none")


def loadPossessionConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != {"schemaVersion", "maxRelativeDistance", "contestedRatio", "holdFrames", "switchFrames",
                       "framesPerSecond"}:
        raise ValueError("Unexpected or missing possession configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only possession schemaVersion 1 is supported.")
    for key, minimum in (("maxRelativeDistance", 0), ("framesPerSecond", 0)):
        value = config[key]
        if type(value) not in {int, float} or not math.isfinite(value) or value <= minimum:
            raise ValueError(f"{key} must be a positive finite number.")
    ratio = config["contestedRatio"]
    if type(ratio) not in {int, float} or not math.isfinite(ratio) or ratio < 1:
        raise ValueError("contestedRatio must be a finite number of at least 1.")
    if type(config["holdFrames"]) is not int or config["holdFrames"] < 0:
        raise ValueError("holdFrames must be a non-negative integer.")
    if type(config["switchFrames"]) is not int or config["switchFrames"] < 1:
        raise ValueError("switchFrames must be a positive integer.")
    return config, evidence


def boxCentre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def relativeDistance(ball, box):
    """Ball-centre to foot distance in units of the athlete box height, which absorbs perspective."""
    height = box[3] - box[1]
    if height <= 0:
        return math.inf
    return math.dist(ball, ((box[0] + box[2]) / 2, box[3])) / height


def frameState(ball, athletes, config):
    """Possession state of one frame from a ball centre and (box, team) athletes; team is A, B or None."""
    if ball is None:
        return {"state": "noBall", "distance": None, "athleteIndex": None}
    candidates = sorted((distance, index, team) for index, (box, team) in enumerate(athletes)
                        if (distance := relativeDistance(ball, box)) <= config["maxRelativeDistance"])
    if not candidates:
        return {"state": "free", "distance": None, "athleteIndex": None}
    distance, index, team = candidates[0]
    if team is None:
        state = "unlabelled"
    elif any(other not in (None, team) and rival <= config["contestedRatio"] * distance
             for rival, _, other in candidates[1:]):
        state = "contested"
    else:
        state = f"team{team}"
    return {"state": state, "distance": distance, "athleteIndex": index}


def smoothTimeline(states, holdFrames, switchFrames):
    """Team possession over consecutive frames of one block.

    A team needs switchFrames consecutive frames to take or change possession; those frames are
    then assigned to it. Frames without a team state keep the current team for up to holdFrames.
    """
    smoothed = ["none"] * len(states)
    current, gap, candidate, start = None, 0, None, None
    for index, state in enumerate(states):
        if state not in teamStates:
            candidate, gap = None, gap + 1
            if gap > holdFrames:
                current = None
            smoothed[index] = current or "none"
            continue
        gap = 0
        if state == current:
            candidate = None
            smoothed[index] = current
            continue
        if candidate != state:
            candidate, start = state, index
        if index - start + 1 >= switchFrames:
            current, candidate = state, None
            smoothed[start:index + 1] = [state] * (index - start + 1)
        else:
            smoothed[index] = current or "none"
    return smoothed


def possessionSpells(frameIndices, smoothed, framesPerSecond):
    spells = []
    for frameIndex, state in zip(frameIndices, smoothed, strict=True):
        if state in teamStates and spells and spells[-1]["team"] == state and spells[-1]["endFrame"] + 1 == frameIndex:
            spells[-1]["endFrame"] = frameIndex
        elif state in teamStates:
            spells.append({"team": state, "startFrame": frameIndex, "endFrame": frameIndex})
    for spell in spells:
        spell["frames"] = spell["endFrame"] - spell["startFrame"] + 1
        spell["seconds"] = spell["frames"] / framesPerSecond
    return spells


def possessionSwitches(spells):
    return sum(previous["team"] != spell["team"] for previous, spell in pairwise(spells))


def possessionShares(states):
    counts = Counter(states)
    teamA, teamB = counts["teamA"], counts["teamB"]
    return {"teamAFrames": teamA, "teamBFrames": teamB,
            "teamAShare": teamA / (teamA + teamB) if teamA + teamB else None}


def stateConfusion(first, second):
    counts = Counter(zip(first, second, strict=True))
    labels = sorted({*first, *second}, key=lambda name: (frameStates + timelineStates).index(name))
    return {"labels": labels, "matrix": [[counts[row, column] for column in labels] for row in labels]}
