import csv
import sys
from pathlib import Path

import pytest

from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, writeJsonLines
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.heatmapRun import buildHeatmaps
from futsal.reporting.researchReport import verifyEvaluation

config = Path("configs/evaluation/heatmaps.yaml")
identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
markings = {"goalWidth": 3.0, "penaltyDistance": 6.0, "secondPenaltyDistance": 10.0, "centerCircleRadius": 3.0,
            "substitutionZoneOffset": 5.0, "substitutionZoneLength": 5.0}


def reference(frame):
    return {"recordId": f"video:{frame}", "imageSha256": f"image-{frame}", "frameIndex": frame, "segmentId": "segment",
            "sourceId": "video", "matchId": "match01", "dimensions": [100, 100], "targets": []}


def box(x, y):
    return [x - 1, y - 2, x + 1, y]


def player(trackId, x, y):
    return {"trackId": trackId, "classId": 0, "className": "player", "confidence": 0.5, "box": box(x, y)}


def contractId(root):
    return readJson(root / "evaluationContract.json")["contractId"]


def sealedTracking(root, references):
    detections = [[player(1, 2, 4), player(2, 30, 10), player(3, 20, 10)], [player(1, 3, 4), player(2, 31, 10)],
                  [player(1, 4, 4), player(2, 32, 10)], [player(1, 5, 4)]]
    path = Path("evidence/conditions/player_botsort")
    (root / path).mkdir(parents=True)
    writeJsonLines(root / path / "predictions.jsonl", [{**ref, "detections": items}
                                                       for ref, items in zip(references, detections, strict=True)])
    selection = {"classes": ["player"], "taskId": "player", "references": references,
                 "segments": [{"segmentId": "segment", "matchId": "match01", "internalCutsStatus": "pending"}]}
    writeJson(root / "evidence/selection.json", selection)
    sealEvaluation(root, {"kind": "trackingComparison", "status": "completed", "testEvaluated": False,
                          "selectionEvidence": selection, "campaignId": "campaign",
                          "conditions": [{"conditionId": "player_botsort", "tracker": "botsort", "status": "completed",
                                          "label": "player", "evidenceDirectory": path.as_posix()}],
                          "models": {"player": {"checkpointSha256": "checkpoint"}},
                          "protocol": {"detectorConfidence": 0.1, "operationalConfidence": 0.25, "maxDetections": 300}})


def sealedHomography(root, references):
    (root / "evidence").mkdir(parents=True)
    predicted = {3: "rejected"}
    annotated = {2: "minimal"}
    writeJsonLines(root / "evidence/frames.jsonl", [
        {**ref, "prediction": {"status": predicted.get(ref["frameIndex"], "verified"), "courtToImage": identity},
         "reference": {"status": annotated.get(ref["frameIndex"], "verified"), "courtToImage": identity}}
        for ref in references])
    sealEvaluation(root, {"kind": "homographyEvaluation", "status": "completed", "testEvaluated": False,
                          "configuration": {"courtMarginMeters": 2},
                          "courtGeometry": {"defaultDimensions": {"length": 40, "width": 20},
                                            "defaultSource": "nominalDefault", "matchDimensions": {},
                                            "markings": markings}})


def sealedReferences(root, references):
    targets = {0: [("outfieldPlayerTeamA", 2, 4), ("outfieldPlayerTeamB", 30, 10), ("goalkeeperTeamB", 39, 10)],
               1: [("outfieldPlayerTeamA", 3, 4), ("outfieldPlayerTeamB", 31, 10)],
               2: [("outfieldPlayerTeamA", 4, 4), ("outfieldPlayerTeamB", 32, 10)],
               3: [("outfieldPlayerTeamA", 5, 4)]}
    records = [{**ref, "targets": [{"annotationIndex": index, "className": name, "box": box(x, y)}
                                   for index, (name, x, y) in enumerate(targets[ref["frameIndex"]])]}
               for ref in references]
    (root / "evidence/detailed").mkdir(parents=True)
    writeJsonLines(root / "evidence/detailed/references.jsonl", records)
    writeJsonLines(root / "evidence/detailed/predictions.jsonl", [{**ref, "detections": []} for ref in references])
    classes = ["ball", "outfieldPlayerTeamA", "outfieldPlayerTeamB", "goalkeeperTeamA", "goalkeeperTeamB"]
    sealEvaluation(root, {"kind": "runValidation", "status": "completed", "testEvaluated": False,
                          "stages": [{"status": "completed", "classes": classes, "taskId": "detailedObjects",
                                      "evidenceDirectory": "evidence/detailed"}]})


def sealedTeams(features, teams, tracking, homography, detailed, assignments):
    (features / "evidence").mkdir(parents=True)
    writeJsonLines(features / "evidence/crops.jsonl", [])
    sealEvaluation(features, {"kind": "teamFeatures", "status": "completed", "testEvaluated": False,
                              "inputs": {"tracking": {"contractId": contractId(tracking),
                                                      "conditionId": "player_botsort"}}})
    (teams / "evidence").mkdir(parents=True)
    writeJsonLines(teams / "evidence/trackAssignments.jsonl", assignments)
    writeJson(teams / "evidence/trackMatches.json", {"match01": {"outfieldNaming": {"source": "homography"}}})
    sealEvaluation(teams, {"kind": "teamEvaluation", "status": "completed", "testEvaluated": False,
                           "aggregations": ["detection", "track"],
                           "inputs": {"features": {"contractId": contractId(features)},
                                      "homography": {"contractId": contractId(homography)},
                                      "references": {"contractId": contractId(detailed)}}})


def assignment(frame, trackId, className):
    return {"recordId": f"video:{frame}", "segmentId": "segment", "trackId": trackId, "className": className,
            "role": "goalkeeper" if className.startswith("goalkeeper") else "outfield"}


@pytest.fixture
def heatmapInputs(tmp_path, monkeypatch):
    monkeypatch.setattr("futsal.evaluation.heatmapRun.snapshotCode", lambda _: {"files": []})
    roots = {name: tmp_path / name for name in ("tracking", "homography", "detailed", "features", "teams")}
    references = [reference(frame) for frame in range(4)]
    sealedTracking(roots["tracking"], references)
    sealedHomography(roots["homography"], references)
    sealedReferences(roots["detailed"], references)
    assignments = [assignment(frame, 1, "outfieldPlayerTeamA") for frame in range(4)] + \
        [assignment(frame, 2, "outfieldPlayerTeamB") for frame in range(3)]
    sealedTeams(roots["features"], roots["teams"], roots["tracking"], roots["homography"], roots["detailed"],
                assignments)
    return roots


def build(roots, output, withReferences=True):
    return buildHeatmaps(roots["tracking"], "player_botsort", roots["homography"], roots["features"], roots["teams"],
                         output, config, referenceEvaluationDir=roots["detailed"] if withReferences else None)


def csvRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def testHeatmapsJoinTeamLabelsAndCompareWithReferences(heatmapInputs, tmp_path):
    output = tmp_path / "output"
    state = build(heatmapInputs, output)
    assert verifyEvaluation(output)[0]["kind"] == "courtHeatmaps" and state["testEvaluated"] is False
    assert state["method"]["cohorts"] == ["available", "commonGeometry"]
    positions = csvRows(output / "evidence/positions.csv")
    assert {(row["trackId"], row["teamClass"]) for row in positions} == {
        ("1", "outfieldPlayerTeamA"), ("2", "outfieldPlayerTeamB"), ("3", "")}
    assert [row["positionStatus"] for row in positions if row["frameIndex"] == "3"] == ["rejectedHomography"]
    assert {row["frameIndex"] for row in positions if row["commonGeometry"] == "True"} == {"0", "1"}

    comparison = {(row["cohort"], row["group"]): row for row in readJson(output / "evidence/summary.json")["comparison"]}
    teamA = comparison["commonGeometry", "teamA"]
    assert (teamA["predictedPositions"], teamA["referencePositions"]) == (2, 2)
    assert teamA["zoneTotalVariation"] == 0 and teamA["centroidDistanceMeters"] == 0
    assert teamA["predictedSideA"] == teamA["referenceSideA"] == 1
    assert comparison["commonGeometry", "teamB"]["zoneTotalVariation"] == pytest.approx(1 / 3)
    assert comparison["commonGeometry", "all"]["zoneTotalVariation"] == pytest.approx(0.2)
    assert comparison["commonGeometry", "goalkeeperTeamB"]["zoneTotalVariation"] is None
    available = comparison["available", "teamA"]
    assert (available["predictedPositions"], available["referencePositions"]) == (3, 3)

    match = readJson(output / "evidence/summary.json")["byMatch"]["match01"]
    assert match["frames"]["commonGeometry"] == 2 and match["teamNamingSource"] == "homography"
    assert match["predicted"]["unassignedValidPositions"] == 1
    assert match["reference"]["positionStatuses"] == {"valid": 6, "minimalHomography": 2}
    tracks = {row["trackId"]: row for row in csvRows(output / "evidence/tracks.csv")}
    assert (tracks["1"]["observations"], tracks["1"]["validPositions"], tracks["3"]["teamClass"]) == ("4", "3", "")
    zones = csvRows(output / "evidence/zones.csv")
    assert {row["source"] for row in zones} == {"predicted", "reference"}
    assert sum(float(row["share"]) for row in zones if (row["source"], row["cohort"], row["group"]) ==
               ("predicted", "available", "unassigned")) == pytest.approx(1)


def testHeatmapsWithoutReferencesKeepOnlyPredictedOccupancy(heatmapInputs, tmp_path):
    output = tmp_path / "output"
    state = build(heatmapInputs, output, withReferences=False)
    assert state["method"]["cohorts"] == ["available"] and "references" not in state["inputs"]
    assert not (output / "evidence/referencePositions.csv").exists()
    assert readJson(output / "evidence/summary.json")["byMatch"]["match01"]["reference"] is None


def testHeatmapsRefuseAssignmentsFromAnotherCondition(heatmapInputs, tmp_path):
    features = heatmapInputs["features"]
    state = readJson(features / "evaluation.json")
    state["inputs"]["tracking"]["conditionId"] = "player_bytetrack"
    sealEvaluation(features, state)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="not extracted from this tracking condition"):
        build(heatmapInputs, output)
    assert not output.exists()


def testHeatmapsRefuseTrajectoriesWithTwoTeamClasses(heatmapInputs, tmp_path):
    teams = heatmapInputs["teams"]
    path = teams / "evidence/trackAssignments.jsonl"
    rows = readJsonLines(path)
    rows[1]["className"] = "outfieldPlayerTeamB"
    writeJsonLines(path, rows)
    sealEvaluation(teams, readJson(teams / "evaluation.json"))
    with pytest.raises(ValueError, match="more than one class to track"):
        build(heatmapInputs, tmp_path / "output")


def testHeatmapsRefuseChangedEvidence(heatmapInputs, tmp_path):
    path = heatmapInputs["homography"] / "evidence/frames.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    output = tmp_path / "output"
    with pytest.raises(ValueError):
        build(heatmapInputs, output)
    assert not output.exists()


@pytest.mark.reportingIntegration
def testHeatmapCliDrawsFiguresAndReplaysReport(heatmapInputs, tmp_path, monkeypatch):
    from futsal.cli import main

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    roots, output, replay = heatmapInputs, tmp_path / "output", tmp_path / "replay"
    assert main(["buildHeatmaps", "--trackingDir", str(roots["tracking"]), "--condition", "player_botsort",
                 "--homographyEvaluationDir", str(roots["homography"]), "--teamFeaturesDir", str(roots["features"]),
                 "--teamEvaluationDir", str(roots["teams"]), "--referenceEvaluationDir", str(roots["detailed"]),
                 "--outputDir", str(output)]) == 0
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "match01CommonGeometry.png" in report and "Zone TVD" in report
    assert (output / "figures/match01Available.svg").is_file()
    assert "Predicted teamA" in (output / "figures/match01CommonGeometry.svg").read_text(encoding="utf-8")
    assert main(["reportRun", "--evaluationDir", str(output), "--outputDir", str(replay)]) == 0
    assert (output / "report.md").read_bytes() == (replay / "report.md").read_bytes()
    assert verifyEvaluation(replay)[1] == verifyEvaluation(output)[1]


def derivedHomography(root, parent, key, status, state):
    (root / "evidence").mkdir(parents=True)
    writeJsonLines(root / "evidence/frames.jsonl", [
        {**row, key: {"status": status, "courtToImage": identity} if row["frameIndex"] == 3 else None}
        for row in readJsonLines(parent / "evidence/frames.jsonl")])
    sealEvaluation(root, {**readJson(parent / "evaluation.json"), **state})
    return root


def filledHomography(root, parent, parentContractId):
    return derivedHomography(root, parent, "fill", "interpolatedChecked", {
        "temporalFill": {}, "inputs": {"parentHomography": {"contractId": parentContractId}}})


def testHeatmapsUseCheckedFillsOfTheTeamHomographyOnly(heatmapInputs, tmp_path):
    roots = heatmapInputs
    filled = filledHomography(tmp_path / "filled", roots["homography"], contractId(roots["homography"]))
    state = buildHeatmaps(roots["tracking"], "player_botsort", filled, roots["features"], roots["teams"],
                          tmp_path / "output", config, referenceEvaluationDir=roots["detailed"],
                          homographyPolicy="interpolatedChecked")
    positions = csvRows(tmp_path / "output/evidence/positions.csv")

    assert state["method"]["homographyStatuses"] == ["verified", "interpolatedChecked"]
    assert [row["positionStatus"] for row in positions if row["frameIndex"] == "3"] == ["valid"]
    assert {row["frameIndex"] for row in positions if row["commonGeometry"] == "True"} == {"0", "1", "3"}
    unrelated = filledHomography(tmp_path / "unrelated", roots["homography"], "otherContract")
    with pytest.raises(ValueError, match="different homography evaluation"):
        buildHeatmaps(roots["tracking"], "player_botsort", unrelated, roots["features"], roots["teams"],
                      tmp_path / "refused", config, homographyPolicy="interpolatedChecked")


def testHeatmapsAcceptPtzEstimatesWhoseRootIsTheTeamHomography(heatmapInputs, tmp_path):
    roots = heatmapInputs
    ptz = derivedHomography(tmp_path / "ptz", roots["homography"], "ptz", "ptzVerified", {
        "ptzCamera": {}, "inputs": {"parentHomography": {"contractId": "filledContract"},
                                    "rootHomography": {"contractId": contractId(roots["homography"])}}})
    state = buildHeatmaps(roots["tracking"], "player_botsort", ptz, roots["features"], roots["teams"],
                          tmp_path / "output", config, referenceEvaluationDir=roots["detailed"],
                          homographyPolicy="ptzVerified")
    positions = csvRows(tmp_path / "output/evidence/positions.csv")

    assert state["method"]["homographyStatuses"] == ["verified", "ptzVerified"]
    assert [row["positionStatus"] for row in positions if row["frameIndex"] == "3"] == ["valid"]
