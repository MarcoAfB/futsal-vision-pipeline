import pytest

from futsal.datasets.datasetFiles import writeJson
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.heatmapRun import positionFields, referenceFields, trackFields
from futsal.reporting.researchReport import writeCsv

markings = {"goalWidth": 3.0, "penaltyDistance": 6.0, "secondPenaltyDistance": 10.0, "centerCircleRadius": 3.0,
            "substitutionZoneOffset": 5.0, "substitutionZoneLength": 5.0}
court = {"length": 40.0, "width": 20.0, "dimensionSource": "courtGeometry"}
predictedPeople = [(1, "outfieldPlayerTeamA", (5, 5)), (2, "outfieldPlayerTeamA", (8, 10)),
                   (3, "outfieldPlayerTeamA", (11, 15)), (4, "goalkeeperTeamA", (1, 10)),
                   (5, "outfieldPlayerTeamB", (30, 4)), (6, "outfieldPlayerTeamB", (35, 10)), (7, None, (20, 10))]
referencePeople = [("outfieldPlayerTeamA", (5, 5)), ("outfieldPlayerTeamA", (8, 10)),
                   ("outfieldPlayerTeamA", (11, 17)), ("goalkeeperTeamA", (1, 10)),
                   ("outfieldPlayerTeamB", (30, 4)), ("outfieldPlayerTeamB", (35, 10)),
                   ("outfieldPlayerTeamB", (36, 16))]


def frame(index):
    return {"matchId": "match01", "sourceId": "video", "recordId": f"video:{index}", "frameIndex": index,
            "commonGeometry": index < 3}


def positions():
    rows = [{**frame(index), "segmentId": "segment", "trackId": trackId, "className": "player", "confidence": 0.9,
             "positionStatus": "valid", "courtXMeters": x, "courtYMeters": y, "teamClass": teamClass,
             "role": None if teamClass is None else teamClass.split("Team")[0]}
            for index in range(4) for trackId, teamClass, (x, y) in predictedPeople]
    rows.append({**frame(0), "segmentId": "segment", "trackId": 8, "className": "player", "confidence": 0.9,
                 "positionStatus": "clippedFoot", "teamClass": "outfieldPlayerTeamB", "role": "outfieldPlayer"})
    return rows


def referencePositions():
    return [{**frame(index), "annotationIndex": annotation, "className": className, "positionStatus": "valid",
             "courtXMeters": x, "courtYMeters": y}
            for index in range(4) for annotation, (className, (x, y)) in enumerate(referencePeople)]


def sealHeatmaps(root, withReferences=True, kind="courtHeatmaps"):
    evidence = root / "evidence"
    evidence.mkdir(parents=True)
    writeCsv(evidence / "positions.csv", positions(), positionFields)
    if withReferences:
        writeCsv(evidence / "referencePositions.csv", referencePositions(), referenceFields)
    writeCsv(evidence / "tracks.csv", [
        {"matchId": "match01", "segmentId": "segment", "trackId": trackId, "teamClass": teamClass,
         "observations": 4, "validPositions": 4 if trackId < 7 else 1, "centroidXMeters": x, "centroidYMeters": y,
         "dispersionMeters": 0.0, "inMargin": 0} for trackId, teamClass, (x, y) in predictedPeople], trackFields)
    writeJson(evidence / "summary.json", {"byMatch": {"match01": {"court": court, "teamNamingSource": "meanX"}}})
    inputs = {name: {"directory": str(root.parent / name), "contractId": f"{name}Contract"}
              for name in ("tracking", "homography", "teamFeatures", "teamEvaluation",
                           *(("references",) if withReferences else ()))}
    sealEvaluation(root, {"kind": kind, "status": "completed", "testEvaluated": False, "inputs": inputs,
                          "configuration": {"minTrackPositions": 2},
                          "method": {"markings": markings,
                                     "cohorts": ["available", *(["commonGeometry"] if withReferences else [])]}})
    return root


@pytest.fixture
def heatmapArchiveFactory(monkeypatch):
    for module in ("zoneOccupancyRun", "teamShapeRun"):
        monkeypatch.setattr(f"futsal.evaluation.{module}.snapshotCode", lambda _: {"files": []})
    return sealHeatmaps


@pytest.fixture
def heatmapArchive(heatmapArchiveFactory, tmp_path):
    """Four frames of match01; frame 3 lacks common geometry.

    Team A shows three outfield players and a goalkeeper in its own penalty area, team B two outfield
    players in the predictions and three in the reference, and one prediction has no team label.
    """
    return heatmapArchiveFactory(tmp_path / "heatmaps")
