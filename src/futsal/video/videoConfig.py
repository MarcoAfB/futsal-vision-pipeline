import math
import re
from pathlib import Path

import futsal
from futsal.evaluation.courtHeatmaps import loadHeatmapConfig
from futsal.evaluation.evaluationData import loadEvaluationConfig
from futsal.evaluation.homographyFillRun import loadFillConfig
from futsal.evaluation.homographyMetrics import positionPolicies
from futsal.evaluation.homographyRun import loadHomographyConfig
from futsal.evaluation.possession import loadPossessionConfig
from futsal.evaluation.ptzRun import loadPtzConfig
from futsal.evaluation.teamFeatureRun import loadTeamFeatureConfig
from futsal.evaluation.teamRun import loadTeamAssignmentConfig
from futsal.evaluation.teamShape import loadShapeConfig
from futsal.geometry.courtModel import landmarkNames, loadCourtGeometry
from futsal.inventory.catalog import readYaml
from futsal.tracking.trackingConfig import loadTrackingConfig, trackerNames
from futsal.training.modelWeights import modelSizes

roleClasses = {"ball": ["ball"], "player": ["player"], "court": list(landmarkNames)}
configLoaders = {"tracking": loadTrackingConfig, "research": loadEvaluationConfig,
                 "homography": loadHomographyConfig, "homographyFill": loadFillConfig, "ptzCamera": loadPtzConfig,
                 "teamFeatures": loadTeamFeatureConfig, "teamAssignment": loadTeamAssignmentConfig,
                 "possession": loadPossessionConfig, "heatmaps": loadHeatmapConfig, "teamShape": loadShapeConfig}
topFields = {"schemaVersion", "models", "detection", "playerTracker", "positionPolicy", "referenceFramesPerSecond",
             "configs", "reservedVideos"}


def projectPath(value):
    path = Path(value)
    return path if path.is_absolute() else Path(futsal.__file__).resolve().parents[2] / path


def checkModels(models):
    if not isinstance(models, dict) or set(models) != set(roleClasses):
        raise ValueError(f"models must define exactly {sorted(roleClasses)}.")
    for role, model in models.items():
        if not isinstance(model, dict) or set(model) != {"modelSize", "checkpointSha256", "sourceRun"}:
            raise ValueError(f"Model {role} must define modelSize, checkpointSha256 and sourceRun.")
        if model["modelSize"] not in modelSizes or not re.fullmatch(r"[0-9a-f]{64}", str(model["checkpointSha256"])):
            raise ValueError(f"Model {role} needs a YOLO26 size and a SHA-256 checkpoint hash.")


def checkDetection(detection):
    if not isinstance(detection, dict) or set(detection) != {"imgsz", "rect", "confidenceFloor", "maxDetections",
                                                             "seed"}:
        raise ValueError("detection must define imgsz, rect, confidenceFloor, maxDetections and seed.")
    if type(detection["imgsz"]) is not int or detection["imgsz"] % 32 or type(detection["rect"]) is not bool:
        raise ValueError("detection needs a multiple-of-32 imgsz and a boolean rect.")
    floor = detection["confidenceFloor"]
    if type(floor) not in {int, float} or not math.isfinite(floor) or not 0 < floor <= 1:
        raise ValueError("detection confidenceFloor must be in (0, 1].")
    if type(detection["maxDetections"]) is not int or detection["maxDetections"] < 1 or \
            type(detection["seed"]) is not int or detection["seed"] < 0:
        raise ValueError("detection maxDetections must be positive and seed non-negative.")


def checkReserved(entries):
    if not isinstance(entries, list):
        raise ValueError("reservedVideos must be a list.")
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"sourceId", "sha256", "permittedIntervals"} or \
                not re.fullmatch(r"[0-9a-f]{64}", str(entry["sha256"])):
            raise ValueError("Each reserved video needs sourceId, sha256 and permittedIntervals.")
        for interval in entry["permittedIntervals"]:
            if set(interval) != {"matchId", "startFrame", "endFrame"} or \
                    not 0 <= interval["startFrame"] <= interval["endFrame"]:
                raise ValueError(f"Invalid permitted interval of {entry['sourceId']}.")


def loadVideoConfig(path, courtLength=None, courtWidth=None):
    """The video manifest with every frozen configuration it names, loaded by its own validator."""
    path = projectPath(path)
    config, evidence = readYaml(path)
    if set(config) != topFields or config["schemaVersion"] != 1:
        raise ValueError(f"Video configuration needs schemaVersion 1 and exactly {sorted(topFields)}.")
    checkModels(config["models"])
    checkDetection(config["detection"])
    checkReserved(config["reservedVideos"])
    if config["playerTracker"] not in trackerNames:
        raise ValueError(f"playerTracker must be one of {trackerNames}.")
    if config["positionPolicy"] not in positionPolicies:
        raise ValueError(f"positionPolicy must be one of {sorted(positionPolicies)}.")
    rate = config["referenceFramesPerSecond"]
    if type(rate) not in {int, float} or not math.isfinite(rate) or rate <= 0:
        raise ValueError("referenceFramesPerSecond must be a positive finite number.")
    if not isinstance(config["configs"], dict) or set(config["configs"]) != {*configLoaders, "courtGeometry"}:
        raise ValueError(f"configs must name exactly {sorted({*configLoaders, 'courtGeometry'})}.")
    settings, evidences = {}, {"video": evidence}
    for name, loader in configLoaders.items():
        loaded = loader(projectPath(config["configs"][name]))
        settings[name], evidences[name] = loaded if isinstance(loaded, tuple) else (loaded, None)
    settings["geometry"] = loadCourtGeometry(projectPath(config["configs"]["courtGeometry"]), courtLength, courtWidth)
    evidences["courtGeometry"] = settings["geometry"]["evidence"]
    if config["playerTracker"] not in settings["tracking"]["trackers"]:
        raise ValueError("The player tracker is not declared by the tracking configuration.")
    return {**settings, "video": config, "evidence": evidences}


def framesAt(referenceFrames, referenceRate, videoRate, minimum):
    # Half up, so that the same duration never rounds down to fewer frames at an even boundary.
    return max(minimum, math.floor(referenceFrames * videoRate / referenceRate + 0.5))


def clipTiming(settings, framesPerSecond):
    """Frame-count parameters converted through seconds from the reference frame rate to the clip's."""
    reference = settings["video"]["referenceFramesPerSecond"]
    possession, fill, team = settings["possession"], settings["homographyFill"], settings["teamAssignment"]
    original = {"holdFrames": possession["holdFrames"], "switchFrames": possession["switchFrames"],
                "maxGapFrames": fill["maxGapFrames"]}
    converted = {"holdFrames": framesAt(possession["holdFrames"], reference, framesPerSecond, 0),
                 "switchFrames": framesAt(possession["switchFrames"], reference, framesPerSecond, 1),
                 "maxGapFrames": framesAt(fill["maxGapFrames"], reference, framesPerSecond, 1)}
    rules = team.get("trackRules")
    if rules is not None:
        # One crop per frame of a track, so the clean-crop run converts like a frame count.
        for key in ("splitMinVotes", "minOverflowFrames"):
            original[key] = rules[key]
            converted[key] = framesAt(rules[key], reference, framesPerSecond, 1)
        team = {**team, "trackRules": {**rules, **{key: converted[key]
                                                   for key in ("splitMinVotes", "minOverflowFrames")}}}
    return {"framesPerSecond": framesPerSecond, "referenceFramesPerSecond": reference,
            "reference": original, "clip": converted, "teamAssignment": team,
            "possession": {**possession, "holdFrames": converted["holdFrames"],
                           "switchFrames": converted["switchFrames"], "framesPerSecond": framesPerSecond},
            "teamShape": {**settings["teamShape"], "framesPerSecond": framesPerSecond}}
