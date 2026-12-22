import csv
import math
from pathlib import Path

import pytest

from futsal.cli import main
from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, writeJsonLines
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.trackDistance import measureTrackDistance, projectPositions
from futsal.reporting.researchReport import verifyEvaluation


def reference(frame):
    return {"recordId": f"video:{frame}", "imageSha256": f"image-{frame}", "frameIndex": frame,
            "segmentId": "first" if frame < 9 else "second", "sourceId": "video", "matchId": "match01",
            "dimensions": [100, 100], "targets": []}


def player(trackId, x, y, confidence=0.25):
    return {"trackId": trackId, "classId": 0, "className": "player", "confidence": confidence,
            "box": [x - 1, y - 2, x + 1, y]}


def homography(status="verified", matrix=None):
    return {"status": status, "courtToImage": [[1, 0, 0], [0, 1, 0], [0, 0, 1]] if matrix is None else matrix}


def sealTracking(tracking, references, detections, segmentNames, operationalIou=None):
    selection = {"classes": ["player", "ball"], "taskId": "ballPlayer", "references": references,
                 "segments": [{"segmentId": name, "matchId": "match01", "internalCutsStatus": "pending"}
                              for name in segmentNames]}
    conditions = []
    for condition, tracker in (("player_botsort", "botsort"), ("player_detector", "detector")):
        path = Path("evidence/conditions") / condition
        (tracking / path).mkdir(parents=True)
        predictions = [{**ref, "detections": items if tracker == "botsort" else [
            {key: value for key, value in item.items() if key != "trackId"} for item in items]}
            for ref, items in zip(references, detections, strict=True)]
        writeJsonLines(tracking / path / "predictions.jsonl", predictions)
        conditions.append({"conditionId": condition, "tracker": tracker, "status": "completed",
                           "label": "player", "evidenceDirectory": path.as_posix()})
    writeJson(tracking / "evidence/selection.json", selection)
    protocol = {"detectorConfidence": 0.1, "operationalConfidence": 0.25, "maxDetections": 300}
    if operationalIou is not None:
        protocol["operationalIou"] = operationalIou
    sealEvaluation(tracking, {"kind": "trackingComparison", "status": "completed", "testEvaluated": False,
                              "selectionEvidence": selection, "campaignId": "campaign", "conditions": conditions,
                              "models": {"player": {"checkpointSha256": "checkpoint"}}, "protocol": protocol})


def sealGeometry(geometry, rows):
    (geometry / "evidence").mkdir(parents=True)
    writeJsonLines(geometry / "evidence/frames.jsonl", rows)
    sealEvaluation(geometry, {"kind": "homographyEvaluation", "status": "completed", "testEvaluated": False,
                              "configuration": {"courtMarginMeters": 2},
                              "courtGeometry": {"defaultDimensions": {"length": 40, "width": 20},
                                                "defaultSource": "nominalDefault", "matchDimensions": {}}})


@pytest.fixture
def distanceInputs(tmp_path, monkeypatch):
    monkeypatch.setattr("futsal.evaluation.trackDistance.snapshotCode", lambda _: {"files": []})
    tracking, geometry = tmp_path / "tracking", tmp_path / "homography"
    references = [reference(frame) for frame in range(11)]
    detections = [
        [player(1, 2, 4), player(2, 9, 8), {**player(9, 2, 4), "classId": 1, "className": "ball"}],
        [player(1, 5, 8), player(2, 9, 8)],
        [player(1, 10, 8)],
        [player(1, 14, 9)],
        [player(1, 16, 9, confidence=0.24)],
        [player(1, 18, 9)],
        [player(1, 19, 9)],
        [player(1, 20, 9)],
        [player(1, 20, 100), player(3, 8, 10)],
        [player(1, 20, 9), player(3, 11, 14)],
        [player(1, 20, 11)],
    ]
    sealTracking(tracking, references, detections, ("first", "second"))
    statuses = {6: "minimal", 7: "rejected"}
    sealGeometry(geometry, [{**ref, "prediction": homography(statuses.get(ref["frameIndex"], "verified"))}
                            for ref in references if ref["frameIndex"] != 2])
    return tracking, geometry


@pytest.fixture
def smoothingInputs(tmp_path, monkeypatch):
    """One 40-frame track: steady 0.5 m steps, +/-0.3 m lateral jitter, and a 5 m homography jump at frame 20."""
    monkeypatch.setattr("futsal.evaluation.trackDistance.snapshotCode", lambda _: {"files": []})
    tracking, geometry = tmp_path / "tracking", tmp_path / "homography"
    references = []
    for frame in range(40):
        x = 2 + 0.5 * frame
        target = {"annotationIndex": 0, "classId": 0, "className": "player", "box": [x - 1, 8, x + 1, 10]}
        references.append({**reference(frame), "segmentId": "first", "targets": [target]})
    detections = [[player(1, 2 + 0.5 * frame, 10 + 0.3 * (-1) ** frame)] for frame in range(40)]
    sealTracking(tracking, references, detections, ("first",), operationalIou=0.5)
    shifted = [[1, 0, 5], [0, 1, 0], [0, 0, 1]]
    sealGeometry(geometry, [{**ref, "prediction": homography(matrix=shifted if ref["frameIndex"] == 20 else None),
                             "reference": homography()} for ref in references])
    return tracking, geometry


def csvRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def testTrackDistanceCliMeasuresEachFragmentAndReplaysReport(distanceInputs, tmp_path):
    tracking, geometry = distanceInputs
    output, replay = tmp_path / "output", tmp_path / "replay"
    assert main(["measureTrackDistance", "--trackingDir", str(tracking), "--condition", "player_botsort",
                 "--homographyEvaluationDir", str(geometry), "--outputDir", str(output)]) == 0
    state, contract = verifyEvaluation(output)
    assert state["testEvaluated"] is False
    assert state["inputs"]["tracking"]["conditionId"] == "player_botsort"
    assert state["method"]["operationalConfidence"] == 0.25
    rows = {(row["segmentId"], row["trackId"]): row for row in csvRows(output / "evidence/trackDistances.csv")}
    assert set(rows) == {("first", "1"), ("first", "2"), ("first", "3"), ("second", "1"), ("second", "3")}
    first = rows["first", "1"]
    assert float(first["observedDistanceMeters"]) == 5
    assert float(first["positionCoverage"]) == pytest.approx(4 / 9)
    assert (first["measuredSteps"], first["fragmentCount"], first["internalCutsStatus"]) == ("1", "3", "pending")
    assert float(rows["first", "2"]["observedDistanceMeters"]) == 0
    assert float(rows["second", "1"]["observedDistanceMeters"]) == 2
    assert rows["first", "3"]["observedDistanceMeters"] == rows["second", "3"]["observedDistanceMeters"] == ""

    positions = {row["frameIndex"]: row for row in csvRows(output / "evidence/positions.csv")
                 if row["trackId"] == "1"}
    assert {frame: row["positionStatus"] for frame, row in positions.items() if row["positionStatus"] != "valid"} == {
        "2": "missingHomography", "6": "minimalHomography", "7": "rejectedHomography", "8": "footClipped",
    }
    assert "4" not in positions and positions["5"]["stepDistanceMeters"] == ""
    assert (positions["1"]["courtXMeters"], positions["1"]["courtYMeters"]) == ("5.0", "8.0")
    summary = readJson(output / "evidence/summary.json")["byMatch"]["match01"]
    assert summary["counts"]["trackingFrames"] == 11 and summary["counts"]["missingHomographyFrames"] == 1
    assert summary["counts"]["measuredTracks"] == 3 and summary["dimensionSource"] == "nominalDefault"
    assert summary["positionExclusions"]["footClipped"] == 1
    assert main(["reportRun", "--evaluationDir", str(output), "--outputDir", str(replay)]) == 0
    assert verifyEvaluation(replay)[1] == contract
    assert (output / "report.md").read_bytes() == (replay / "report.md").read_bytes()


def testTrackDistanceRejectsDetectorOnlyAndChangedEvidence(distanceInputs, tmp_path):
    tracking, geometry = distanceInputs
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="track IDs and athlete classes"):
        measureTrackDistance(tracking, "player_detector", geometry, output)
    path = geometry / "evidence/frames.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Evidence|evidence|size"):
        measureTrackDistance(tracking, "player_botsort", geometry, output)
    assert not output.exists()


@pytest.mark.parametrize(("field", "value"), [("imageSha256", "changed"), ("matchId", "wrongMatch"),
                                              ("sourceId", "wrongVideo"), ("frameIndex", 30),
                                              ("dimensions", [120, 100])])
def testTrackDistanceRefusesIncompatibleFrames(distanceInputs, tmp_path, field, value):
    tracking, geometry = distanceInputs
    path = geometry / "evidence/frames.jsonl"
    rows = readJsonLines(path)
    rows[0][field] = value
    writeJsonLines(path, rows)
    sealEvaluation(geometry, readJson(geometry / "evaluation.json"))
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="frames disagree for video:0"):
        measureTrackDistance(tracking, "player_botsort", geometry, output)
    assert not output.exists()


def testTrackDistanceValidatesCourtBoundsAndProjection():
    court = {"length": 40, "width": 20}
    boxes = [player(1, x, 5)["box"] for x in (41, 43)]
    assert projectPositions(boxes, homography(), 100, court, 2) == [
        ("valid", [41.0, 5.0]), ("outsideCourt", None),
    ]
    for matrix in ([[1, 0, 0], [0, 1, 0], [0, 0, 0]], [[-1, 0, 0], [0, -1, 0], [0, 0, -1]], [[1]]):
        assert projectPositions(boxes, homography(matrix=matrix), 100, court, 2) == [
            ("invalidProjection", None), ("invalidProjection", None),
        ]


def testHomographyPoliciesUseOnlyTheTemporalFillsTheyAccept(distanceInputs, tmp_path):
    tracking, geometry = distanceInputs
    with pytest.raises(ValueError, match="temporally filled"):
        measureTrackDistance(tracking, "player_botsort", geometry, tmp_path / "refused", "interpolatedChecked")
    path = geometry / "evidence/frames.jsonl"
    fills = {0: "interpolatedChecked", 6: "interpolatedUnchecked", 7: "interpolatedChecked"}
    writeJsonLines(path, [{**row, "fill": homography(fills[row["frameIndex"]], [[2, 0, 0], [0, 2, 0], [0, 0, 1]])
                           if row["frameIndex"] in fills else None} for row in readJsonLines(path)])
    state = readJson(geometry / "evaluation.json")
    sealEvaluation(geometry, {**state, "temporalFill": {}})

    statuses = {}
    for policy in ("verified", "interpolatedChecked", "interpolated"):
        measureTrackDistance(tracking, "player_botsort", geometry, tmp_path / policy, policy)
        positions = {row["frameIndex"]: row for row in csvRows(tmp_path / policy / "evidence/positions.csv")
                     if row["trackId"] == "1"}
        statuses[policy] = tuple(positions[frame]["positionStatus"] for frame in ("6", "7"))
        assert positions["0"]["courtXMeters"] == "2.0"
    counts = readJson(tmp_path / "interpolatedChecked/evidence/summary.json")["byMatch"]["match01"]["counts"]

    assert statuses == {"verified": ("minimalHomography", "rejectedHomography"),
                        "interpolatedChecked": ("minimalHomography", "valid"), "interpolated": ("valid", "valid")}
    assert (counts["rejectedFrames"], counts["interpolatedCheckedFrames"]) == (1, 1)
    assert verifyEvaluation(tmp_path / "interpolated")[0]["method"]["homographyPolicy"] == "interpolated"


def testPtzEstimatesComeBeforeFillsButNeverReplaceVerifiedFrames(distanceInputs, tmp_path):
    tracking, geometry = distanceInputs
    path, state = geometry / "evidence/frames.jsonl", readJson(geometry / "evaluation.json")
    fills, ptz = {6: "interpolatedChecked", 7: "interpolatedChecked"}, {0: "ptzVerified", 6: "ptzMinimal", 7: "ptzVerified"}
    writeJsonLines(path, [{**row, "fill": homography(fills[row["frameIndex"]], [[2, 0, 0], [0, 2, 0], [0, 0, 1]])
                           if row["frameIndex"] in fills else None,
                           "ptz": homography(ptz[row["frameIndex"]], [[4, 0, 0], [0, 4, 0], [0, 0, 1]])
                           if row["frameIndex"] in ptz else None} for row in readJsonLines(path)])
    sealEvaluation(geometry, {**state, "temporalFill": {}})
    with pytest.raises(ValueError, match="PTZ camera"):
        measureTrackDistance(tracking, "player_botsort", geometry, tmp_path / "refused", "ptzVerified")
    sealEvaluation(geometry, {**state, "temporalFill": {}, "ptzCamera": {}})

    positions = {}
    for policy in ("ptzVerified", "ptz", "ptzVerifiedInterpolatedChecked", "interpolatedCheckedPtzVerified"):
        measureTrackDistance(tracking, "player_botsort", geometry, tmp_path / policy, policy)
        rows = {row["frameIndex"]: row for row in csvRows(tmp_path / policy / "evidence/positions.csv")
                if row["trackId"] == "1"}
        positions[policy] = tuple(rows[frame]["courtXMeters"] or rows[frame]["positionStatus"] for frame in "067")
    counts = readJson(tmp_path / "ptzVerifiedInterpolatedChecked/evidence/summary.json")["byMatch"]["match01"]["counts"]

    assert positions == {"ptzVerified": ("2.0", "minimalHomography", "5.0"), "ptz": ("2.0", "4.75", "5.0"),
                         "ptzVerifiedInterpolatedChecked": ("2.0", "9.5", "5.0"),
                         "interpolatedCheckedPtzVerified": ("2.0", "9.5", "10.0")}
    assert (counts["ptzVerifiedFrames"], counts["interpolatedCheckedFrames"]) == (1, 1)


def testSmoothingGatesTheJumpSmoothsJitterAndMeasuresAccuracy(smoothingInputs, tmp_path):
    tracking, geometry = smoothingInputs
    raw, smoothed = tmp_path / "raw", tmp_path / "smoothed"
    arguments = ["measureTrackDistance", "--trackingDir", str(tracking), "--condition", "player_botsort",
                 "--homographyEvaluationDir", str(geometry)]
    assert main([*arguments, "--outputDir", str(raw)]) == 0
    assert main([*arguments, "--outputDir", str(smoothed),
                 "--smoothingConfig", "configs/evaluation/trajectorySmoothing.yaml"]) == 0
    state, _ = verifyEvaluation(smoothed)
    assert state["method"]["smoothing"]["gateRadiusMeters"] == 2.5
    assert state["configuration"]["windowFrames"] == 15
    assert not (raw / "evidence/positionAccuracy.csv").exists()
    assert "smoothing" not in csvRows(raw / "evidence/positions.csv")[0]

    positions = {int(row["frameIndex"]): row for row in csvRows(smoothed / "evidence/positions.csv")}
    assert positions[20]["positionStatus"] == "implausiblePosition"
    assert (positions[20]["courtXMeters"], float(positions[20]["rawCourtXMeters"])) == ("", 7.0)
    assert {positions[frame]["smoothing"] for frame in positions if frame != 20} == {"smoothed"}
    assert all(abs(float(row["courtYMeters"]) - 10) < 0.11 for frame, row in positions.items() if frame != 20)

    rawTrack, smoothedTrack = (csvRows(root / "evidence/trackDistances.csv")[0] for root in (raw, smoothed))
    assert (rawTrack["measuredSteps"], smoothedTrack["measuredSteps"]) == ("39", "37")
    assert float(smoothedTrack["observedDistanceMeters"]) == pytest.approx(18.5, rel=0.01)
    assert float(rawTrack["observedDistanceMeters"]) > 25
    summary = readJson(smoothed / "evidence/summary.json")
    counts = summary["byMatch"]["match01"]["counts"]
    assert (counts["validPositions"], counts["framesWithPosition"], counts["smoothedPositions"]) == (39, 39, 39)
    assert summary["byMatch"]["match01"]["positionExclusions"] == {"implausiblePosition": 1}

    accuracy = summary["accuracy"]["all"]
    assert (accuracy["pairs"], accuracy["gatedRaw"]["count"]) == (39, 1)
    assert accuracy["gatedRaw"]["max"] == pytest.approx(math.hypot(5, 0.3))
    assert accuracy["raw"]["median"] == pytest.approx(0.3)
    assert accuracy["smoothed"]["max"] < 0.11 and accuracy["smoothed"]["withinHalfMeterShare"] == 1
    assert len(csvRows(smoothed / "evidence/positionAccuracy.csv")) == 40
    report = (smoothed / "report.md").read_text(encoding="utf-8")
    assert "## Trajectory smoothing" in report and "| All | all | 39 | 0.30 |" in report
    assert "## Trajectory smoothing" not in (raw / "report.md").read_text(encoding="utf-8")
    replay = tmp_path / "replay"
    assert main(["reportRun", "--evaluationDir", str(smoothed), "--outputDir", str(replay)]) == 0
    assert (replay / "report.md").read_bytes() == (smoothed / "report.md").read_bytes()
