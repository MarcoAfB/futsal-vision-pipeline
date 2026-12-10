import cv2
import numpy as np
import pytest

from futsal.datasets.datasetFiles import hashJson, readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, writeJsonLines
from futsal.evaluation.homographyFillRun import fillHomography
from futsal.evaluation.homographyRun import evaluateHomography
from futsal.geometry.courtModel import landmarkNames, loadCourtGeometry, matchCourt
from futsal.geometry.courtProjection import projectPoints
from futsal.inventory.catalog import hashFile
from futsal.reporting.researchReport import renderReport, verifyEvaluation
from futsal.training.trainingRun import fileEvidence

configPath, courtPath, fillPath = ("configs/evaluation/homography.yaml", "configs/courtGeometry.yaml",
                                   "configs/evaluation/homographyFill.yaml")
base = cv2.getPerspectiveTransform(
    np.float32([[0, 0], [40, 0], [40, 20], [0, 20]]),
    np.float32([[300, 150], [1620, 150], [1900, 1000], [20, 1000]])).astype(float)
landmarks = matchCourt(loadCourtGeometry(courtPath), "match01")["landmarks"]
feet = [(10.0, 5.0), (20.0, 12.0), (31.0, 16.0)]
# Frames 0 and 4 see every landmark; 1 sees three true ones, 2 none, 3 three displaced ones; 5 trails.
detected = {0: (landmarkNames, 0.0), 1: (landmarkNames[:3], 0.0), 2: ((), 0.0), 3: (landmarkNames[:3], 80.0),
            4: (landmarkNames, 0.0), 5: ((), 0.0)}


def cameraAt(frame):
    # The camera pans: the court image moves 6 px right and 3 px up per frame.
    return np.array([[1.0, 0.0, 6.0 * frame], [0.0, 1.0, -3.0 * frame], [0.0, 0.0, 1.0]]) @ base


def pixel(matrix, point):
    return projectPoints(matrix, point)[0][0].tolist()


def box(point, width=30.0, height=30.0, bottom=False):
    x, y = point
    return [x - width / 2, y - height, x + width / 2, y] if bottom else [
        x - width / 2, y - height / 2, x + width / 2, y + height / 2]


def frameRecord(frame):
    return {"recordId": f"video01:{frame}", "matchId": "match01", "sourceId": "video01", "frameIndex": frame,
            "imageSha256": str(frame) * 64, "dimensions": [1920, 1080]}


def courtPair(frame, shift=0.0):
    matrix, record = cameraAt(frame), frameRecord(frame)
    targets = [{"annotationIndex": index, "classId": index, "className": name,
                "box": box(pixel(matrix, landmarks[name])), "point": pixel(matrix, landmarks[name]),
                "truncated": False} for index, name in enumerate(landmarkNames)]
    names, offset = detected[frame]
    detections = [{"box": box(np.add(pixel(matrix, landmarks[name]), offset + shift).tolist()),
                   "classId": landmarkNames.index(name), "className": name, "confidence": 0.9} for name in names]
    return {**record, "targets": targets}, {"recordId": record["recordId"], "dimensions": record["dimensions"],
                                            "detections": detections, "correctAtIou": [], "nativeOrder": []}


def playerPair(frame):
    record, boxes = frameRecord(frame), [box(pixel(cameraAt(frame), foot), 40.0, 120.0, bottom=True) for foot in feet]
    targets = [{"annotationIndex": index, "classId": 0, "className": "player", "box": value, "point": None,
                "truncated": False} for index, value in enumerate(boxes)]
    detections = [{"box": value, "classId": 0, "className": "player", "confidence": 0.8} for value in boxes]
    return {**record, "targets": targets}, {"recordId": record["recordId"], "dimensions": record["dimensions"],
                                            "detections": detections, "correctAtIou": [], "nativeOrder": []}


def sealedArchive(root, taskId, classes, pairs):
    evidence = root / "evidence" / taskId
    evidence.mkdir(parents=True)
    writeJsonLines(evidence / "references.jsonl", [pair[0] for pair in pairs])
    writeJsonLines(evidence / "predictions.jsonl", [pair[1] for pair in pairs])
    writeJson(root / "evaluation.json", {
        "schemaVersion": 1, "status": "completed", "testEvaluated": False, "trainingRunId": f"{taskId}Run",
        "protocolId": "protocol", "stages": [{"taskId": taskId, "status": "completed", "classes": classes,
                                              "evidenceDirectory": f"evidence/{taskId}",
                                              "checkpoint": {"sha256": "0" * 64}}]})
    contract = {"schemaVersion": 1, "evaluationSha256": hashFile(root / "evaluation.json"),
                "artifacts": [fileEvidence(path, root) for path in sorted((root / "evidence").rglob("*"))
                              if path.is_file()]}
    contract["contractId"] = hashJson(contract)
    writeJson(root / "evaluationContract.json", contract)
    return root


@pytest.fixture
def parent(tmp_path):
    court = sealedArchive(tmp_path / "court", "courtPoints", list(landmarkNames), [courtPair(f) for f in range(6)])
    player = sealedArchive(tmp_path / "player", "playerOnly", ["player"], [playerPair(f) for f in range(6)])
    evaluateHomography(court, tmp_path / "parent", configPath, courtPath, playerEvaluationDir=player,
                       progress=lambda message: None)
    return tmp_path / "parent", court, player


def fill(parent, output, court=None):
    parentDir, courtDir, playerDir = parent
    return fillHomography(parentDir, court or courtDir, output, fillPath, playerEvaluationDir=playerDir,
                          progress=lambda message: None)


def testFillsBoundedFramesAndKeepsParentEvidence(parent, tmp_path):
    output = tmp_path / "filled"
    state = fill(parent, output)
    rows = readJsonLines(output / "evidence" / "frames.jsonl")
    parentRows = readJsonLines(parent[0] / "evidence" / "frames.jsonl")
    summary = readJson(output / "evidence" / "summary.json")
    overall = summary["temporalFill"]["overall"]

    assert verifyEvaluation(output)[0]["inputs"]["parentHomography"]["contractId"] == \
        readJson(parent[0] / "evaluationContract.json")["contractId"]
    assert [row["prediction"]["status"] for row in rows] == ["verified", "rejected", "rejected", "rejected",
                                                             "verified", "rejected"]
    assert [row["fill"] and row["fill"]["status"] for row in rows] == [
        None, "interpolatedChecked", "interpolatedUnchecked", "fillRejected", None, None]
    assert rows[3]["fill"]["reasons"] == ["candidatesDisagree"]
    assert all(rows[f]["fill"]["geometry"]["grid"]["p90Meters"] < 1e-3 for f in (1, 2, 3))
    assert [{key: value for key, value in row.items() if not key.startswith("fill")} for row in rows] == parentRows
    assert summary["overall"] == readJson(parent[0] / "evidence" / "summary.json")["overall"]

    assert {name: item["coverage"] for name, item in overall["policies"].items()} == pytest.approx(
        {"verified": 2 / 6, "interpolatedChecked": 3 / 6, "interpolated": 4 / 6})
    assert overall["policies"]["verified"]["coverage"] == summary["overall"]["cohorts"]["verified"]["verifiedOnly"][
        "coverage"]
    assert {name: overall["athletes"][name]["positions"] for name in ("verified", "interpolatedChecked")} == {
        "verified": 6, "interpolatedChecked": 9}
    assert overall["gapSensitivity"]["15"] == overall["policies"]["interpolatedChecked"]
    assert state["filledFrames"] == {"interpolatedChecked": 1, "interpolatedUnchecked": 1, "fillRejected": 1}


def testRefusesACourtEvaluationThatIsNotTheParentInput(parent, tmp_path):
    other = sealedArchive(tmp_path / "other", "courtPoints", list(landmarkNames),
                          [courtPair(f, shift=1.0) for f in range(6)])
    with pytest.raises(ValueError, match="not the input"):
        fill(parent, tmp_path / "filled", court=other)


def testRefusesToFillAFilledEvaluation(parent, tmp_path):
    fill(parent, tmp_path / "filled")
    with pytest.raises(ValueError, match="already temporally filled"):
        fill((tmp_path / "filled", *parent[1:]), tmp_path / "again")


def testReportAddsTemporalFillTables(parent, tmp_path):
    output = tmp_path / "filled"
    fill(parent, output)
    report = renderReport(output).read_text(encoding="utf-8")

    assert "## Temporal fill" in report and "Primary position policy: **interpolatedChecked**" in report
    assert "| all | interpolatedChecked | 3 | 50.00 |" in report and "| candidatesDisagree | 1 |" in report
    assert "Athlete ground-position error" in report
    assert report.index("| all | verified |") < report.index("| all | interpolatedChecked |")
    assert report.index("| 5 | 50.00") < report.index("| 10 | 50.00")
