import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from futsal.cli import main
from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.costWorker import frameFields, postFields
from futsal.evaluation.evaluationData import writeJsonLines
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.inferenceCost import (
    benchmarkInference,
    cohortImages,
    commonCohort,
    loadCostConfig,
    requireIdleGpu,
    sealedComponent,
)
from futsal.inventory.catalog import hashFile
from futsal.reporting.researchReport import verifyEvaluation

componentClasses = {
    "unified": ("unified25", ["ball", "outfieldPlayerTeamA", "upperCornerSideA"]),
    "detailed": ("detailedObjects", ["ball", "outfieldPlayerTeamA"]),
    "ballPlayer": ("ballPlayer", ["ball", "player"]),
    "ball": ("ballOnly", ["ball"]),
    "player": ("playerOnly", ["player"]),
    "court": ("courtPoints", ["upperCornerSideA", "lowerCornerSideA"]),
}


def frameReference(frame, image):
    return {"recordId": f"video:{frame}", "matchId": "match01" if frame < 3 else "match11", "sourceId": "video",
            "frameIndex": frame, "imageSha256": image, "dimensions": [64, 48], "targets": []}


@pytest.fixture
def costInputs(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    assets = {}
    for frame in range(6):
        image = np.full((48, 64, 3), frame * 20, dtype=np.uint8)
        path = store / f"frame{frame}.png"
        path.write_bytes(cv2.imencode(".png", image)[1].tobytes())
        assets[hashFile(path)] = {"root": str(store), "path": path.name}
    writeJson(store / "bindings.json", {"schemaVersion": 1, "assets": assets})
    images = list(assets)
    evaluations, components = [], {}
    for label, (taskId, classes) in componentClasses.items():
        run, evaluation = tmp_path / "runs" / label, tmp_path / "evaluations" / label
        (run / "weights").mkdir(parents=True)
        (run / "weights/best.pt").write_bytes(f"isolated software fixture {label}".encode())
        checkpoint = {"path": "weights/best.pt", "sha256": hashFile(run / "weights/best.pt")}
        frames = range(6) if label == "court" else range(5)
        references = [frameReference(frame, images[frame]) for frame in frames]
        evidence = evaluation / "evidence" / taskId
        evidence.mkdir(parents=True)
        writeJsonLines(evidence / "references.jsonl", references)
        writeJsonLines(evidence / "predictions.jsonl", [
            {"recordId": row["recordId"], "dimensions": row["dimensions"], "detections": [
                {"classId": 0, "className": classes[0], "confidence": 0.9, "box": [1, 1, 9, 9]}]}
            for row in references])
        sealEvaluation(evaluation, {"status": "completed", "testEvaluated": False, "selection": "runValidation",
                                    "trainingDirectory": str(run), "trainingRunId": label, "stages": [
                                        {"taskId": taskId, "status": "completed", "classes": classes,
                                         "checkpoint": checkpoint, "evidenceDirectory": f"evidence/{taskId}"}]})
        evaluations.append(f"{label}={evaluation}")
        components[label] = {"taskId": taskId, "checkpointSha256": checkpoint["sha256"]}
    config = yaml.safe_load(Path("configs/evaluation/inferenceCost.yaml").read_text(encoding="utf-8"))
    config.update(components=components, warmupFrames=1, repetitions=2,
                  cohort={"frames": 5, "matches": {"match01": 3, "match11": 2}})
    configPath = tmp_path / "inferenceCost.yaml"
    configPath.write_text(yaml.safe_dump(config), encoding="utf-8")
    return evaluations, store, configPath


def sealedInputs(evaluations, config):
    sealed = {}
    for spec in evaluations:
        label, _, path = spec.partition("=")
        sealed[label] = sealedComponent(label, path, None, config["components"][label])
    return sealed


def testRepositoryConfigPinsTheSixComparisonCheckpoints():
    config, _ = loadCostConfig("configs/evaluation/inferenceCost.yaml")
    assert sorted(config["components"]) == sorted(componentClasses)
    assert config["cohort"]["frames"] == 539 and config["precisions"] == ["fp32", "fp16"]
    assert [len(labels) for labels in config["configurations"].values()] == [1, 2, 2, 3]


def testCohortIntersectsSealedComponentsAndResolvesImages(costInputs):
    evaluations, store, configPath = costInputs
    config, _ = loadCostConfig(configPath)
    sealed = sealedInputs(evaluations, config)
    assert sealed["court"][0]["checkpointBytes"] == len(b"isolated software fixture court")
    cohort = commonCohort({label: item[1] for label, item in sealed.items()}, config["cohort"])
    assert [row["recordId"] for row in cohort] == [f"video:{frame}" for frame in range(5)]
    images = cohortImages(store, cohort)
    assert [hashFile(Path(path)) for path in images] == [row["imageSha256"] for row in cohort]


@pytest.fixture
def fakeBenchmark(costInputs, monkeypatch):
    evaluations, store, configPath = costInputs
    config = yaml.safe_load(configPath.read_text(encoding="utf-8"))
    configPath.write_text(yaml.safe_dump({**config, "precisions": ["fp32"]}), encoding="utf-8")
    requests = []

    def postprocessWorker(requestPath, request):
        frames = [{"recordId": reference["recordId"], "matchId": reference["matchId"], "crops": 2, "cropMs": 1.0,
                   "embeddingMs": 4.0, "homographyMs": 2.0 + index, "landmarks": 4, "homographyStatus": "verified"}
                  for index, reference in enumerate(request["references"])]
        matches = [{"matchId": "match01", "crops": 6, "clusteringMs": 30.0},
                   {"matchId": "match11", "crops": 4, "clusteringMs": 20.0}]
        for name, rows, fields in (("frames.csv", frames, postFields),
                                   ("matches.csv", matches, ["matchId", "crops", "clusteringMs"])):
            with (requestPath.parent / name).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        state = {"status": "completed", "frames": len(frames)}
        writeJson(requestPath.parent / "worker.json", state)
        return state

    def worker(requestPath):
        request = readJson(requestPath)
        requests.append(request)
        if request["mode"] == "postprocess":
            return postprocessWorker(requestPath, request)
        labels = [component["label"] for component in request["components"]]
        rows = []
        for index, reference in enumerate(request["references"]):
            row = {"recordId": reference["recordId"], "matchId": reference["matchId"], "decodeMs": 1.0,
                   "mergeMs": 0.5, "pointsMs": 0.5, "landmarks": 2}
            for label in labels:
                row.update({f"{label}Ms": 10.0 + index, f"{label}PreprocessMs": 1.0, f"{label}InferenceMs": 8.0,
                            f"{label}PostprocessMs": 1.0, f"{label}Detections": 3})
            row["systemMs"] = sum(row[f"{label}Ms"] for label in labels) + 1.0
            rows.append(row)
        with (requestPath.parent / "frames.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=frameFields(labels))
            writer.writeheader()
            writer.writerows(rows)
        if request["savePredictions"]:
            detection = {"classId": 0, "confidence": 0.9, "box": [1, 1, 9, 9]}
            writeJsonLines(requestPath.parent / "predictions.jsonl", [
                {"recordId": reference["recordId"], "dimensions": reference["dimensions"],
                 "components": {label: [{**detection, "box": [1, 1, 9, 9 + 27 * (label == "court")],
                                         "className": componentClasses[label][1][0]}] for label in labels}}
                for reference in request["references"]])
        state = {"status": "completed", "frames": len(rows), "peakAllocatedBytes": len(labels) * 1024 ** 2}
        if request["staticCost"]:
            state["staticCost"] = {label: {"parameters": 10, "gflopsSquareInput": 2.0} for label in labels}
        writeJson(requestPath.parent / "worker.json", state)
        return state

    monkeypatch.setattr("futsal.evaluation.inferenceCost.launchCostWorker", worker)
    monkeypatch.setattr("futsal.evaluation.inferenceCost.inspectEnvironment",
                        lambda device: {"ready": True, "requestedDevice": device, "findings": []})
    monkeypatch.setattr("futsal.evaluation.inferenceCost.snapshotCode", lambda directory: {"files": []})
    return evaluations, store, configPath, requests


def testDetectorConditionsRotateAndSummarizeEachConfiguration(fakeBenchmark, tmp_path):
    evaluations, store, configPath, requests = fakeBenchmark
    output = tmp_path / "output"
    state = benchmarkInference(evaluations, store, output, configPath=configPath, device="cpu",
                               progress=lambda message: None)
    assert state["status"] == "completed" and verifyEvaluation(output)[0]["testEvaluated"] is False
    assert [condition["conditionId"] for condition in state["conditions"]] == [
        "r1_unified_fp32", "r1_detailedCourt_fp32", "r1_ballPlayerCourt_fp32", "r1_separate_fp32",
        "r2_detailedCourt_fp32", "r2_ballPlayerCourt_fp32", "r2_separate_fp32", "r2_unified_fp32",
        "r1_ballPlayerCourt_postprocess", "r1_separate_postprocess",
        "r2_separate_postprocess", "r2_ballPlayerCourt_postprocess"]
    assert [request["savePredictions"] for request in requests[:8]] == [True] * 4 + [False] * 4
    assert [len(request["components"]) for request in requests[:4]] == [1, 2, 2, 3]
    assert requests[0]["courts"]["match01"]["landmarks"]["upperCornerSideA"] == [0.0, 0.0]
    post = requests[9]
    assert (post["playerLabel"], post["courtLabel"]) == ("player", "court")
    assert Path(post["predictionsPath"]).parent.name == "r1_separate_fp32"
    summary = readJson(output / "evidence/summary.json")
    systems = {row["configuration"]: row for row in summary["systems"]}
    separate = systems["separate"]
    assert (separate["passes"], separate["repetitions"], separate["frames"]) == (3, 2, 10)
    assert separate["systemMedianMs"] == 3 * 12 + 1 and separate["fpsAtMedian"] == pytest.approx(1000 / 37)
    assert separate["repetitionMedianMs"] == [37.0, 37.0] and separate["parameters"] == 30
    assert separate["peakAllocatedMiB"] == 3 and systems["unified"]["systemP95Ms"] == 15

    recovered = {row["configuration"]: row for row in summary["postprocessing"]}
    assert set(recovered) == {"ballPlayerCourt", "separate"}
    assert recovered["separate"]["onlineMeanMs"] == 9 and recovered["separate"]["clusteringPerFrameMs"] == 10
    assert recovered["separate"]["systemWithPostprocessingMeanMs"] == separate["systemMeanMs"] + 19
    agreement = {(row["configuration"], row["component"]): row for row in summary["agreement"]}
    assert len(agreement) == 8 and {row["comparison"] for row in summary["agreement"]} == {"sealedVsFp32"}
    assert agreement["unified", "unified"]["agreement"] == 1
    assert agreement["separate", "court"] == {"configuration": "separate", "component": "court",
                                              "comparison": "sealedVsFp32", "matched": 0, "firstDetections": 5,
                                              "secondDetections": 5, "agreement": 0.0}


def testCliReportsTheBenchmarkAndReplaysItIdentically(fakeBenchmark, tmp_path):
    evaluations, store, configPath, _ = fakeBenchmark
    output, replay = tmp_path / "output", tmp_path / "replay"
    arguments = [argument for spec in evaluations for argument in ("--evaluation", spec)]
    assert main(["benchmarkInference", *arguments, "--mediaStoreDir", str(store), "--outputDir", str(output),
                 "--config", str(configPath), "--device", "cpu"]) == 0
    text = (output / "report.md").read_text(encoding="utf-8")
    assert "## Detector system latency, fp32" in text and "| separate | ball+player+court | 3 | 37.00 |" in text
    assert main(["reportRun", "--evaluationDir", str(output), "--outputDir", str(replay)]) == 0
    assert verifyEvaluation(replay)[1] == verifyEvaluation(output)[1]
    assert (output / "report.md").read_bytes() == (replay / "report.md").read_bytes()


def testGpuSharingAndIncompleteInputsStopBeforeTiming(fakeBenchmark, tmp_path):
    evaluations, store, configPath, _ = fakeBenchmark
    with pytest.raises(ValueError, match="shared with other processes"):
        requireIdleGpu({"otherProcesses": ["123, python, 900"]})
    requireIdleGpu(None)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="one --evaluation for each component"):
        benchmarkInference(evaluations[1:], store, output, configPath=configPath, device="cpu")
    assert not output.exists()


def testChangedCheckpointsCohortsAndFramesAreRefused(costInputs, tmp_path):
    evaluations, _, configPath = costInputs
    config, _ = loadCostConfig(configPath)
    expected = {**config["components"]["ball"], "checkpointSha256": hashlib.sha256(b"other").hexdigest()}
    ballEvaluation = evaluations[3].partition("=")[2]
    with pytest.raises(ValueError, match="pinned benchmark identity"):
        sealedComponent("ball", ballEvaluation, None, expected)
    (tmp_path / "runs/ball/weights/best.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="missing or changed"):
        sealedComponent("ball", ballEvaluation, None, config["components"]["ball"])

    references = {label: item[1] for label, item in sealedInputs(evaluations[:3], config).items()}
    with pytest.raises(ValueError, match="Common cohort has 5 frames"):
        commonCohort(references, {"frames": 4, "matches": {"match01": 4}})
    references["detailed"][0] = {**references["detailed"][0], "frameIndex": 99}
    with pytest.raises(ValueError, match="frame identity of video:0"):
        commonCohort(references, config["cohort"])
