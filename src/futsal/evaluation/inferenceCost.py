import math
import os
import re
import shutil
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path

from futsal.datasets.datasetFiles import hashJson, readJson, writeJson
from futsal.datasets.mediaStore import protectMediaOutput, readBindings, resolveAsset
from futsal.evaluation.costMetrics import agreementSummary, detectorSummary, postprocessingSummary
from futsal.evaluation.evaluationData import readJsonLines, validateResearchOutput
from futsal.evaluation.evaluationRun import saveEvaluation, sealEvaluation
from futsal.evaluation.homographyRun import loadHomographyConfig
from futsal.evaluation.teamFeatureRun import loadTeamFeatureConfig
from futsal.evaluation.teamRun import loadTeamAssignmentConfig
from futsal.geometry.courtModel import landmarkNames, loadCourtGeometry, matchCourt
from futsal.inventory.catalog import hashFile, readYaml, resolveSourcePath
from futsal.reporting.researchReport import verifyEvaluation, writeCsv
from futsal.training.trainingEnvironment import inspectEnvironment
from futsal.training.trainingRun import snapshotCode, utcNow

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


def gpuSnapshot(device):
    """Read the requested GPU state and every other compute process that shares it."""
    if device == "cpu":
        return None
    query = ["nvidia-smi", "-i", device, "--format=csv,noheader,nounits"]
    gpu = subprocess.run([*query, "--query-gpu=name,temperature.gpu,clocks.sm,clocks.mem,power.draw,"
                          "utilization.gpu,memory.used"], capture_output=True, text=True, timeout=30, check=True)
    apps = subprocess.run([*query, "--query-compute-apps=pid,process_name,used_memory"],
                          capture_output=True, text=True, timeout=30, check=True)
    others = [line.strip() for line in apps.stdout.splitlines()
              if line.strip() and line.split(",")[0].strip() != str(os.getpid())]
    return {"readAt": utcNow(), "gpu": gpu.stdout.strip(), "otherProcesses": others}


def requireIdleGpu(snapshot):
    if snapshot and snapshot["otherProcesses"]:
        raise ValueError(f"The GPU is shared with other processes {snapshot['otherProcesses']}; timings would be invalid.")


def launchCostWorker(requestPath):
    root = requestPath.parent
    with (root / "console.log").open("w", encoding="utf-8") as stream:
        result = subprocess.run([sys.executable, "-m", "futsal.evaluation.costWorker", "--request", str(requestPath)],
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    state = readJson(root / "worker.json") if (root / "worker.json").is_file() else {
        "status": "failed", "frames": 0, "error": f"Worker exited without state: {result.returncode}."}
    if result.returncode and state["status"] == "completed":
        state.update(status="failed", error=f"Worker exited with code {result.returncode}.")
    return state


def detectorConditions(config):
    names = list(config["configurations"])
    conditions = []
    for repetition in range(1, config["repetitions"] + 1):
        shift = (repetition - 1) % len(names)
        for name in names[shift:] + names[:shift]:
            for precision in config["precisions"]:
                conditionId = f"r{repetition}_{name}_{precision}"
                conditions.append({"conditionId": conditionId, "stage": "detector", "configuration": name,
                                   "precision": precision, "repetition": repetition,
                                   "evidenceDirectory": f"evidence/conditions/{conditionId}"})
    return conditions


def postprocessConditions(config):
    names = config["teamRecovery"]
    conditions = []
    for repetition in range(1, config["repetitions"] + 1):
        shift = (repetition - 1) % max(len(names), 1)
        for name in names[shift:] + names[:shift]:
            conditionId = f"r{repetition}_{name}_postprocess"
            conditions.append({"conditionId": conditionId, "stage": "postprocess", "configuration": name,
                               "precision": "fp32", "repetition": repetition,
                               "evidenceDirectory": f"evidence/conditions/{conditionId}"})
    return conditions


def recoveryRoles(config, components):
    """Name the generic player component and the court component of each team-recovery configuration."""
    roles = {}
    for configuration in config["teamRecovery"]:
        labels = config["configurations"][configuration]
        players = [label for label in labels if "player" in components[label]["classes"]]
        courts = [label for label in labels if set(landmarkNames) & set(components[label]["classes"])]
        if len(players) != 1 or len(courts) != 1:
            raise ValueError(f"{configuration}: team recovery needs one generic player and one court component.")
        roles[configuration] = {"playerLabel": players[0], "courtLabel": courts[0]}
    return roles


def workerConfig(config):
    keys = ("imgsz", "rect", "detectorConfidence", "maxDetections", "warmupFrames", "seed", "numThreads",
            "retainedConfidence")
    return {key: config[key] for key in keys}


def detectorRequest(state, condition, inputs):
    components = [{"label": label, "checkpoint": state["components"][label]["checkpointPath"],
                   "checkpointSha256": state["components"][label]["checkpointSha256"],
                   "classNames": state["components"][label]["classes"]}
                  for label in state["protocol"]["configurations"][condition["configuration"]]]
    return {"mode": "detector", "config": workerConfig(state["protocol"]), "device": state["requestedDevice"],
            "precision": condition["precision"], "components": components, "references": inputs["cohort"],
            "images": inputs["images"], "courts": inputs["courts"], "pointConfidence": inputs["pointConfidence"],
            "savePredictions": condition["repetition"] == 1,
            "staticCost": condition["repetition"] == 1 and condition["precision"] == "fp32"}


def postprocessRequest(root, state, condition, inputs):
    source = next((item for item in state["conditions"] if item["stage"] == "detector" and item["repetition"] == 1
                   and item["precision"] == "fp32" and item["configuration"] == condition["configuration"]
                   and item["status"] == "completed"), None)
    if source is None:
        raise ValueError(f"{condition['configuration']}: post-processing needs completed fp32 detections.")
    return {"mode": "postprocess", "config": workerConfig(state["protocol"]), "device": state["requestedDevice"],
            "references": inputs["cohort"], "images": inputs["images"], "courts": inputs["courts"],
            "predictionsPath": str(root / source["evidenceDirectory"] / "predictions.jsonl"),
            **inputs["roles"][condition["configuration"]], "homography": inputs["homography"],
            "teamFeatures": inputs["teamFeatures"], "teamAssignment": inputs["teamAssignment"]}


def executeCondition(root, state, condition, request):
    work = Path(state["workDirectory"]) / condition["conditionId"]
    work.mkdir(parents=True)
    evidence = root / condition["evidenceDirectory"]
    evidence.mkdir(parents=True)
    condition["gpuBefore"] = gpuSnapshot(state["requestedDevice"])
    requireIdleGpu(condition["gpuBefore"])
    writeJson(work / "request.json", request)
    try:
        result = launchCostWorker(work / "request.json")
    finally:
        for name in ("worker.json", "console.log", "frames.csv", "matches.csv", "predictions.jsonl", "failure.txt"):
            if (work / name).is_file():
                shutil.copyfile(work / name, evidence / name)
    condition.update(result)
    condition["gpuAfter"] = gpuSnapshot(state["requestedDevice"])
    if condition["status"] == "completed" and condition["frames"] != len(request["references"]):
        raise ValueError("Worker completed with an incomplete frame count.")


def runConditions(root, state, conditions, requestFor, progress):
    for condition in conditions:
        condition["status"] = "running"
        state["conditions"].append(condition)
        saveEvaluation(root, state)
        progress(f"Timing {condition['conditionId']}...")
        try:
            executeCondition(root, state, condition, requestFor(condition))
        except Exception as error:
            condition.update(status="failed", error=f"{type(error).__name__}: {error}")
            folder = root / condition["evidenceDirectory"]
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        progress(f"{condition['conditionId']}: {condition['status']}")
        saveEvaluation(root, state)


def verifyBenchmarkInputs(components, mediaStoreDir, cohort, images):
    for label, component in components.items():
        if hashFile(Path(component["checkpointPath"])) != component["checkpointSha256"]:
            raise ValueError(f"{label}: checkpoint changed during the benchmark.")
    if cohortImages(mediaStoreDir, cohort) != images:
        raise ValueError("Validation image bindings changed during the benchmark.")


def writeSummary(root, state, sealedPredictions, cohort):
    summary = detectorSummary(root, state)
    summary["postprocessing"] = postprocessingSummary(root, state, summary["systems"])
    summary["agreement"] = agreementSummary(root, state, sealedPredictions, cohort)
    evidence = root / "evidence"
    writeJson(evidence / "summary.json", summary)
    if summary["systems"]:
        writeCsv(evidence / "summary.csv", [{key: value for key, value in row.items() if key != "repetitionMedianMs"}
                                            for row in summary["systems"]])
    return summary


def benchmarkInference(evaluationSpecs, mediaStoreDir, outputDir, *, configPath="configs/evaluation/inferenceCost.yaml",
                       runSpecs=None, device="0", progress=print):
    config, configEvidence = loadCostConfig(configPath)
    labels = set(config["components"])
    evaluationDirs = parseLabelledPaths(evaluationSpecs, labels, "--evaluation")
    if set(evaluationDirs) != labels:
        raise ValueError(f"Supply one --evaluation for each component: {sorted(labels - set(evaluationDirs))} missing.")
    runDirs = parseLabelledPaths(runSpecs, labels, "--runDir")
    if device != "cpu" and not device.isdecimal():
        raise ValueError("device must be cpu or a nonnegative CUDA device index.")
    if device == "cpu" and "fp16" in config["precisions"]:
        raise ValueError("fp16 timing requires a CUDA device.")
    homography, homographyEvidence = loadHomographyConfig(config["homographyConfig"])
    teamFeatures, teamFeaturesEvidence = loadTeamFeatureConfig(config["teamFeaturesConfig"])
    teamAssignment, teamAssignmentEvidence = loadTeamAssignmentConfig(config["teamAssignmentConfig"])
    if config["retainedConfidence"] > min(homography["pointConfidence"], teamFeatures["detectionConfidence"]):
        raise ValueError("retainedConfidence must not exceed the court point or team crop confidence.")
    geometry = loadCourtGeometry(config["courtGeometryConfig"])
    mediaStoreDir = Path(mediaStoreDir).resolve()
    roots = [mediaStoreDir, *evaluationDirs.values(), *runDirs.values()]
    protectedPaths = [Path(configPath), *(Path(config[key]) for key in pathFields)]
    root = validateResearchOutput(outputDir, roots, protectedPaths)
    protectMediaOutput(root, mediaStoreDir)
    work = root.parent / ".inferenceCostWork" / hashJson(str(root))[:16]
    validateResearchOutput(work, [*roots, root], protectedPaths)
    components, references, sealedPredictions = {}, {}, {}
    for label, expected in config["components"].items():
        components[label], references[label], sealedPredictions[label] = sealedComponent(
            label, evaluationDirs[label], runDirs.get(label), expected)
    cohort = commonCohort(references, config["cohort"])
    images = cohortImages(mediaStoreDir, cohort)
    inputs = {"cohort": cohort, "images": images, "pointConfidence": homography["pointConfidence"],
              "courts": {matchId: matchCourt(geometry, matchId) for matchId in config["cohort"]["matches"]},
              "roles": recoveryRoles(config, components), "homography": homography,
              "teamFeatures": teamFeatures, "teamAssignment": teamAssignment}

    root.mkdir(parents=True)
    evidence = root / "evidence"
    evidence.mkdir()
    state = {"schemaVersion": 1, "kind": "inferenceCost", "status": "running", "startedAt": utcNow(),
             "purpose": "inferenceCostBenchmark", "selection": "sealedValidation", "testEvaluated": False,
             "protocol": config, "configurationEvidence": {"inferenceCost": configEvidence,
                                                           "homography": homographyEvidence,
                                                           "teamFeatures": teamFeaturesEvidence,
                                                           "teamAssignment": teamAssignmentEvidence,
                                                           "courtGeometry": geometry["evidence"]},
             "postprocessing": {"roles": inputs["roles"], "homography": homography, "teamFeatures": teamFeatures,
                                "teamAssignment": teamAssignment},
             "requestedDevice": device, "components": components, "conditions": [], "workDirectory": str(work),
             "cohort": {"frames": len(cohort), "matches": config["cohort"]["matches"],
                        "cohortId": hashJson([row["recordId"] for row in cohort])}}
    writeJson(evidence / "cohort.json", cohort)
    writeJson(evidence / "components.json", components)
    try:
        state["environment"] = inspectEnvironment(device)
        if not state["environment"]["ready"]:
            raise ValueError(f"Benchmark environment is not ready: {state['environment']['findings']}")
        state["code"] = snapshotCode(evidence)
        saveEvaluation(root, state)
        runConditions(root, state, detectorConditions(config),
                      lambda condition: detectorRequest(state, condition, inputs), progress)
        runConditions(root, state, postprocessConditions(config),
                      lambda condition: postprocessRequest(root, state, condition, inputs), progress)
        state["status"] = "completed" if all(c["status"] == "completed" for c in state["conditions"]) else "partial"
        writeSummary(root, state, sealedPredictions, cohort)
    except (Exception, KeyboardInterrupt) as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=f"{type(error).__name__}: {error}")
        for condition in state["conditions"]:
            if condition["status"] == "running":
                condition["status"] = state["status"]
        (evidence / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        try:
            verifyBenchmarkInputs(components, mediaStoreDir, cohort, images)
        except Exception as error:
            state.update(status="failed", integrityError=f"{type(error).__name__}: {error}")
        sealEvaluation(root, state)
    return state
