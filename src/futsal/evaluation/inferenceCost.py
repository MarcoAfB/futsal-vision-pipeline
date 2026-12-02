import math
import re
from collections import Counter
from pathlib import Path

from futsal.datasets.mediaStore import readBindings, resolveAsset
from futsal.evaluation.evaluationData import readJsonLines
from futsal.inventory.catalog import hashFile, readYaml, resolveSourcePath
from futsal.reporting.researchReport import verifyEvaluation

precisionNames = ("fp32", "fp16")
frameIdentity = ("matchId", "sourceId", "frameIndex", "imageSha256", "dimensions")
fractionFields = ("detectorConfidence", "retainedConfidence", "agreementIou")
positiveFields = ("imgsz", "maxDetections", "repetitions", "numThreads")
pathFields = ("teamFeaturesConfig", "teamAssignmentConfig", "homographyConfig", "courtGeometryConfig")
configFields = {"schemaVersion", "rect", "precisions", "warmupFrames", "seed", "cohort", "components",
                "configurations", "teamRecovery", *fractionFields, *positiveFields, *pathFields}


def isInteger(value, minimum):
    return type(value) is int and value >= minimum


def loadCostConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != configFields:
        raise ValueError("Unexpected or missing inference cost configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only inference cost schemaVersion 1 is supported.")
    for key in fractionFields:
        value = config[key]
        if type(value) not in {int, float} or not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{key} must be finite and in (0, 1].")
    if config["detectorConfidence"] > config["retainedConfidence"]:
        raise ValueError("detectorConfidence must not exceed retainedConfidence.")
    if not all(isInteger(config[key], 1) for key in positiveFields) or not isInteger(config["warmupFrames"], 0) \
            or not isInteger(config["seed"], 0) or type(config["rect"]) is not bool:
        raise ValueError("Integer fields must be in their supported range and rect must be boolean.")
    precisions = config["precisions"]
    if not isinstance(precisions, list) or not precisions or precisions[0] != "fp32" or \
            len(set(precisions)) != len(precisions) or not set(precisions) <= set(precisionNames):
        raise ValueError(f"precisions must start with fp32 and use distinct values from {precisionNames}.")
    components = config["components"]
    if not isinstance(components, dict) or not components or any(
            not isinstance(item, dict) or set(item) != {"taskId", "checkpointSha256"}
            or not re.fullmatch(r"[a-f0-9]{64}", str(item["checkpointSha256"])) for item in components.values()):
        raise ValueError("Each component must declare a taskId and a pinned checkpoint SHA-256.")
    configurations = config["configurations"]
    if not isinstance(configurations, dict) or not configurations or any(
            not isinstance(labels, list) or not labels or len(set(labels)) != len(labels)
            or not set(labels) <= set(components) for labels in configurations.values()):
        raise ValueError("Each configuration must list distinct declared components.")
    if {label for labels in configurations.values() for label in labels} != set(components):
        raise ValueError("Every declared component must belong to a configuration.")
    if not isinstance(config["teamRecovery"], list) or not set(config["teamRecovery"]) <= set(configurations):
        raise ValueError("teamRecovery must list declared configurations.")
    cohort = config["cohort"]
    if not isinstance(cohort, dict) or set(cohort) != {"frames", "matches"} or not isInteger(cohort["frames"], 1) \
            or not isinstance(cohort["matches"], dict) or not all(isInteger(value, 1) for value in cohort["matches"].values()) \
            or sum(cohort["matches"].values()) != cohort["frames"]:
        raise ValueError("cohort must declare positive match frame counts that sum to its frame count.")
    if any(not isinstance(config[key], str) or not config[key] for key in pathFields):
        raise ValueError("Post-processing configuration paths must be nonempty strings.")
    return config, evidence


def parseLabelledPaths(specs, labels, description):
    paths = {}
    for spec in specs or ():
        label, separator, value = spec.partition("=")
        if not separator or not value or label not in labels or label in paths:
            raise ValueError(f"{description} must be LABEL=PATH with distinct labels from {sorted(labels)}.")
        paths[label] = Path(value).resolve()
    return paths


def sealedComponent(label, evaluationDir, runDir, expected):
    root = Path(evaluationDir).resolve()
    state, contract = verifyEvaluation(root)
    if state["status"] != "completed" or state.get("testEvaluated") is not False or \
            state.get("selection") not in {"runValidation", "fullValidation"}:
        raise ValueError(f"{label}: a completed validation-only training evaluation is required.")
    stage = state["stages"][-1]
    if stage["status"] != "completed" or stage["taskId"] != expected["taskId"]:
        raise ValueError(f"{label}: the final evaluated stage must be a completed {expected['taskId']} stage.")
    checkpoint = stage["checkpoint"]
    if checkpoint["sha256"] != expected["checkpointSha256"]:
        raise ValueError(f"{label}: the evaluated checkpoint differs from the pinned benchmark identity.")
    runRoot = Path(runDir or state["trainingDirectory"]).resolve()
    path = resolveSourcePath(runRoot, checkpoint["path"])
    if not path.is_file() or hashFile(path) != checkpoint["sha256"]:
        raise ValueError(f"{label}: checkpoint is missing or changed under {runRoot}.")
    evidence = root / stage["evidenceDirectory"]
    references, predictions = (readJsonLines(evidence / name) for name in ("references.jsonl", "predictions.jsonl"))
    if [row["recordId"] for row in references] != [row["recordId"] for row in predictions]:
        raise ValueError(f"{label}: sealed predictions do not align with references.")
    identity = {"label": label, "taskId": stage["taskId"], "classes": stage["classes"],
                "evaluationDirectory": str(root), "contractId": contract["contractId"],
                "evaluationSha256": contract["evaluationSha256"], "trainingRunId": state.get("trainingRunId"),
                "runDirectory": str(runRoot), "checkpointPath": str(path), "checkpointSha256": checkpoint["sha256"],
                "checkpointBytes": path.stat().st_size}
    return identity, references, predictions


def commonCohort(references, expected):
    """Intersect the sealed validation records of every component in temporal order.

    Every component must describe a shared record with the same image and frame identity.
    """
    byLabel = {label: {row["recordId"]: row for row in rows} for label, rows in references.items()}
    common = set.intersection(*(set(rows) for rows in byLabel.values()))
    cohort = []
    for recordId in common:
        rows = [rows[recordId] for rows in byLabel.values()]
        if any(any(row[key] != rows[0][key] for key in frameIdentity) for row in rows[1:]):
            raise ValueError(f"Components disagree on the frame identity of {recordId}.")
        cohort.append({"recordId": recordId, **{key: rows[0][key] for key in frameIdentity}})
    cohort.sort(key=lambda row: (row["matchId"], row["sourceId"], row["frameIndex"], row["recordId"]))
    counts = dict(sorted(Counter(row["matchId"] for row in cohort).items()))
    if len(cohort) != expected["frames"] or counts != dict(sorted(expected["matches"].items())):
        raise ValueError(f"Common cohort has {len(cohort)} frames {counts}; expected {expected['frames']} "
                         f"{expected['matches']}.")
    return cohort


def cohortImages(mediaStoreDir, cohort):
    bindings = readBindings(mediaStoreDir)
    images = []
    for row in cohort:
        path = resolveAsset(mediaStoreDir, row["imageSha256"], bindings=bindings)
        if hashFile(path) != row["imageSha256"]:
            raise ValueError(f"Validation image integrity mismatch: {row['recordId']}.")
        images.append(str(path))
    return images
