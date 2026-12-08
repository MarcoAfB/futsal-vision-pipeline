import csv
from pathlib import Path

import pytest

from futsal.datasets.datasetFiles import readJson
from futsal.evaluation.teamShapeRun import measureTeamShape
from futsal.reporting.researchReport import verifyEvaluation

config = Path("configs/evaluation/teamShape.yaml")


def csvRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def testTeamShapeMeasuresVisibleOutfieldShapesAndComparesThem(heatmapArchive, tmp_path):
    output = tmp_path / "shape"
    state = measureTeamShape(heatmapArchive, output, config)
    assert verifyEvaluation(output)[0]["kind"] == "teamShape" and state["testEvaluated"] is False
    frames = csvRows(output / "evidence/frames.csv")
    teamA = [row for row in frames if row["source"] == "predicted" and row["cohort"] == "available"
             and row["team"] == "A"]
    assert len(teamA) == 4 and teamA[0]["status"] == "shape" and teamA[0]["players"] == "3"
    assert [float(teamA[0][key]) for key in ("centroidXMeters", "centroidYMeters", "widthMeters", "depthMeters",
                                             "ownGoalDistanceMeters")] == [8, 10, 10, 6, 8]
    teamB = [row for row in frames if row["source"] == "predicted" and row["team"] == "B"]
    assert {(row["status"], row["players"], row["widthMeters"]) for row in teamB} == {("insufficientPlayers", "2", "")}

    match = readJson(output / "evidence/summary.json")["byMatch"]["match01"]
    assert match["sources"]["reference"]["available"]["B"]["ownGoalDistanceMeters"]["median"] == pytest.approx(19 / 3)
    comparison = match["comparison"]["commonGeometry"]
    assert comparison["A"]["pairedFrames"] == 3
    assert comparison["A"]["centroidErrorMeters"]["median"] == pytest.approx(2 / 3)
    assert (comparison["A"]["widthMeanErrorMeters"], comparison["A"]["depthMeanErrorMeters"]) == (-2, 0)
    assert (comparison["B"]["pairedFrames"], comparison["B"]["referenceOnlyFrames"]) == (0, 3)
    assert [row["trackId"] for row in csvRows(output / "evidence/meanPositions.csv")] == ["1", "2", "3", "4", "5", "6"]


def testTeamShapeCanIncludeGoalkeepers(heatmapArchive, tmp_path):
    included = tmp_path / "teamShape.yaml"
    included.write_text(config.read_text(encoding="utf-8").replace("includeGoalkeepers: false",
                                                                   "includeGoalkeepers: true"), encoding="utf-8")
    measureTeamShape(heatmapArchive, tmp_path / "shape", included)
    row = next(row for row in csvRows(tmp_path / "shape/evidence/frames.csv")
               if row["source"] == "predicted" and row["team"] == "A")
    assert (row["players"], float(row["depthMeters"])) == ("4", 10)
