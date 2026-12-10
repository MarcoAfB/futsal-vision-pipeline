import numpy as np
import pytest

from futsal.datasets.datasetFiles import hashJson, readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, writeJsonLines
from futsal.evaluation.homographyFillRun import fillHomography
from futsal.evaluation.homographyRun import evaluateHomography
from futsal.evaluation.ptzRun import estimatePtzHomography
from futsal.geometry.courtModel import landmarkNames, loadCourtGeometry, matchCourt
from futsal.geometry.courtProjection import projectPoints
from futsal.inventory.catalog import hashFile
from futsal.reporting.researchReport import renderReport, verifyEvaluation
from futsal.training.trainingRun import fileEvidence

configPath, courtPath = "configs/evaluation/homography.yaml", "configs/courtGeometry.yaml"
fillPath, ptzPath = "configs/evaluation/homographyFill.yaml", "configs/evaluation/ptzCamera.yaml"
landmarks = matchCourt(loadCourtGeometry(courtPath), "match01")["landmarks"]
halfway = ["upperCenterCourtPoint", "upperHalfwayLinePoint", "lowerHalfwayLinePoint", "lowerCenterCourtPoint"]
feet = [(14.0, 8.0), (20.0, 12.0), (25.0, 15.0)]
# video01: frames 0-5 and 10-15 see every visible landmark; 6-9 and the trailing 16 see only
# halfway points (3, 2, 4 collinear, 1, 3). video02 has no verified anchor.
partial = {6: halfway[:3], 7: halfway[:2], 8: halfway, 9: halfway[:1], 16: halfway[:3]}


def camera(frame):
    # A fixed centre that pans toward Side B and zooms in, frame by frame.
    position, target = np.array([20.0, 34.0, -9.0]), np.array([16.0 + 0.5 * frame, 9.0, 0.0])
    forward = (target - position) / np.linalg.norm(target - position)
    right = np.array([1.0, 0.0, 0.0]) - forward * forward[0]
    right /= np.linalg.norm(right)
    rotation = np.stack([right, np.cross(forward, right), forward])
    focal = 1300.0 + 15.0 * frame
    intrinsic = np.array([[focal, 0, 960.0], [0, focal, 540.0], [0, 0, 1]])
    return intrinsic @ np.column_stack([rotation[:, 0], rotation[:, 1], -rotation @ position])


def pixel(matrix, point):
    return projectPoints(matrix, point)[0][0].tolist()


def box(point, width=30.0, height=30.0, bottom=False):
    x, y = point
    return [x - width / 2, y - height, x + width / 2, y] if bottom else [
        x - width / 2, y - height / 2, x + width / 2, y + height / 2]


def visible(matrix):
    return [name for name in landmarkNames if 20 <= pixel(matrix, landmarks[name])[0] <= 1900
            and 20 <= pixel(matrix, landmarks[name])[1] <= 1060]


def frameRecord(sourceId, frame):
    return {"recordId": f"{sourceId}:{frame}", "matchId": "match01", "sourceId": sourceId, "frameIndex": frame,
            "imageSha256": f"{sourceId}{frame}".ljust(64, "0"), "dimensions": [1920, 1080]}


def courtPair(sourceId, frame):
    matrix, record = camera(frame), frameRecord(sourceId, frame)
    names = visible(matrix)
    targets = [{"annotationIndex": index, "classId": landmarkNames.index(name), "className": name,
                "box": box(pixel(matrix, landmarks[name])), "point": pixel(matrix, landmarks[name]),
                "truncated": False} for index, name in enumerate(names)]
    seen = partial.get(frame, names) if sourceId == "video01" else halfway[:3]
    detections = [{"box": box(pixel(matrix, landmarks[name])), "classId": landmarkNames.index(name),
                   "className": name, "confidence": 0.9} for name in seen]
    return {**record, "targets": targets}, {"recordId": record["recordId"], "dimensions": record["dimensions"],
                                            "detections": detections, "correctAtIou": [], "nativeOrder": []}


def playerPair(sourceId, frame):
    record = frameRecord(sourceId, frame)
    boxes = [box(pixel(camera(frame), foot), 40.0, 120.0, bottom=True) for foot in feet]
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
def archives(tmp_path):
    frames = [("video01", frame) for frame in range(17)] + [("video02", frame) for frame in range(2)]
    court = sealedArchive(tmp_path / "court", "courtPoints", list(landmarkNames), [courtPair(*item) for item in frames])
    player = sealedArchive(tmp_path / "player", "playerOnly", ["player"], [playerPair(*item) for item in frames])
    evaluateHomography(court, tmp_path / "parent", configPath, courtPath, playerEvaluationDir=player,
                       progress=lambda message: None)
    fillHomography(tmp_path / "parent", court, tmp_path / "filled", fillPath, playerEvaluationDir=player,
                   progress=lambda message: None)
    return {"parent": tmp_path / "parent", "filled": tmp_path / "filled", "court": court, "player": player}


def ptz(archives, parent, output):
    return estimatePtzHomography(archives[parent], archives["court"], output, ptzPath,
                                 playerEvaluationDir=archives["player"], progress=lambda message: None)


def contractId(root):
    return readJson(root / "evaluationContract.json")["contractId"]


def testPtzOnAFilledEvaluationKeepsItsFillsAndAddsCameraEstimates(archives, tmp_path):
    output = tmp_path / "ptz"
    state = ptz(archives, "filled", output)
    rows = readJsonLines(output / "evidence" / "frames.jsonl")
    summary = readJson(output / "evidence" / "summary.json")["ptzCamera"]
    statuses = {row["frameIndex"]: row["ptz"] and row["ptz"]["status"] for row in rows if row["sourceId"] == "video01"}

    assert verifyEvaluation(output)[0]["inputs"]["rootHomography"]["contractId"] == contractId(archives["parent"])
    assert [{key: value for key, value in row.items() if not key.startswith("ptz")} for row in rows] == \
        readJsonLines(archives["filled"] / "evidence" / "frames.jsonl")
    assert {frame: statuses[frame] for frame in partial} == {6: "ptzVerified", 7: "ptzMinimal", 8: "ptzVerified",
                                                             9: "ptzRejected", 16: "ptzVerified"}
    assert all(statuses[frame] is None for frame in (*range(6), *range(10, 16)))
    assert all(row["ptz"] is None for row in rows if row["sourceId"] == "video02")
    assert all(rows[frame]["ptz"]["geometry"]["grid"]["p90Meters"] < 1e-3 for frame in (6, 7, 8, 16))
    assert [(item["sourceId"], item["available"], item["reasons"]) for item in summary["sequences"]] == [
        ("video01", True, []), ("video02", False, ["tooFewAnchors"])]

    overall = summary["overall"]
    assert {name: item["accepted"] for name, item in overall["policies"].items()} == {
        "verified": 12, "interpolatedChecked": 16, "interpolated": 16, "ptzVerified": 15, "ptz": 16,
        "ptzVerifiedInterpolatedChecked": 17, "interpolatedCheckedPtzVerified": 17}
    assert overall["anchorRefit"]["agree"] == overall["anchorRefit"]["anchors"] == 12
    assert overall["ptzAndCheckedFill"]["frames"] == 2
    assert overall["athletes"]["ptzVerified"]["positions"] == 3 * 15
    assert state["ptzCamera"]["primaryPolicy"] == "ptzVerifiedInterpolatedChecked"


def testPtzOnAnUnfilledEvaluationUsesOnlyVerifiedAndPtzPolicies(archives, tmp_path):
    state = ptz(archives, "parent", tmp_path / "ptz")
    policies = readJson(tmp_path / "ptz" / "evidence" / "summary.json")["ptzCamera"]["overall"]["policies"]

    assert set(policies) == {"verified", "ptzVerified", "ptz"} and "temporalFill" not in state
    assert state["inputs"]["rootHomography"] == state["inputs"]["parentHomography"]


def testPtzRefusesASecondPassAndAForeignCourtEvaluation(archives, tmp_path):
    ptz(archives, "filled", tmp_path / "ptz")
    with pytest.raises(ValueError, match="already has PTZ"):
        estimatePtzHomography(tmp_path / "ptz", archives["court"], tmp_path / "again", ptzPath,
                              playerEvaluationDir=archives["player"], progress=lambda message: None)
    other = sealedArchive(tmp_path / "other", "courtPoints", list(landmarkNames),
                          [courtPair("video01", frame) for frame in range(6)])
    with pytest.raises(ValueError, match="not the input"):
        estimatePtzHomography(archives["filled"], other, tmp_path / "foreign", ptzPath,
                              playerEvaluationDir=archives["player"], progress=lambda message: None)


def testReportAddsPtzTablesAndNamesTheFillParent(archives, tmp_path):
    output = tmp_path / "ptz"
    ptz(archives, "filled", output)
    report = renderReport(output).read_text(encoding="utf-8")
    fill, camera = report.index("## Temporal fill"), report.index("## PTZ camera")

    assert f"contract `{contractId(archives['parent'])}`. Configuration" in report[fill:camera]
    assert "Primary position policy: **ptzVerifiedInterpolatedChecked**" in report[camera:]
    assert "| match01 | video01 | 12 | 12 | (20.00, 34.00, -9.00) |" in report
    assert "| match01 | video02 | 0 | 0 | N/A |" in report and "tooFewAnchors |" in report
    assert "| all | 3 / 0.00 / 0 | 1 / 0.00 / 0 | 1 / N/A / 0 |" in report
    policies = report[report.index("## PTZ position policies"):]
    assert policies.index("| all | verified |") < policies.index("| all | ptzVerified |") < \
        policies.index("| all | ptzVerifiedInterpolatedChecked |")
    assert "| insufficientPoints | fewer than two landmarks | 1 |" in report
