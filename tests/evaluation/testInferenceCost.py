import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from futsal.datasets.datasetFiles import writeJson
from futsal.evaluation.evaluationData import writeJsonLines
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.inferenceCost import (
    cohortImages,
    commonCohort,
    loadCostConfig,
    sealedComponent,
)
from futsal.inventory.catalog import hashFile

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
