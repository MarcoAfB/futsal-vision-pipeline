import csv

import pytest

from futsal.datasets.datasetFiles import readJson
from futsal.evaluation.zoneOccupancyRun import measureCourtZones
from futsal.reporting.researchReport import verifyEvaluation


def shares(root):
    with (root / "evidence/occupancy.csv").open(encoding="utf-8", newline="") as stream:
        return {(row["source"], row["cohort"], row["group"], row["family"], row["zone"]): (int(row["count"]),
                float(row["share"])) for row in csv.DictReader(stream)}


def testZoneOccupancyCountsCourtAndTeamZonesAgainstTheReference(heatmapArchive, tmp_path):
    output = tmp_path / "zones"
    state = measureCourtZones(heatmapArchive, output)
    assert verifyEvaluation(output)[0]["kind"] == "courtZones" and state["testEvaluated"] is False
    assert state["method"]["heatmapInputs"]["references"] == "referencesContract"
    occupancy = shares(output)
    assert occupancy["predicted", "available", "teamA", "teamThird", "defensive"] == (16, 1.0)
    assert occupancy["predicted", "available", "teamA", "teamPenaltyArea", "own"] == (4, 0.25)
    assert occupancy["predicted", "available", "teamB", "teamPenaltyArea", "own"] == (4, 0.5)
    assert occupancy["predicted", "commonGeometry", "teamB", "teamPenaltyArea", "own"] == (3, 0.5)
    assert occupancy["predicted", "available", "all", "courtThird", "middle"] == (4, 4 / 28)
    assert ("predicted", "available", "all", "teamThird", "middle") not in occupancy
    assert occupancy["predicted", "available", "unassigned", "corridor", "central"] == (4, 1.0)

    summary = readJson(output / "evidence/summary.json")
    assert summary["byMatch"]["match01"]["validPositions"] == {
        "predicted": {"available": 28, "commonGeometry": 21}, "reference": {"available": 28, "commonGeometry": 21}}
    comparison = {(row["cohort"], row["group"], row["family"]): row for row in summary["comparison"]}
    assert comparison["commonGeometry", "teamB", "teamPenaltyArea"]["totalVariation"] == pytest.approx(1 / 6)
    assert comparison["commonGeometry", "teamB", "teamPenaltyArea"]["maxAbsoluteShareError"] == pytest.approx(1 / 6)
    assert comparison["commonGeometry", "teamA", "grid"]["totalVariation"] == 0


def testZoneOccupancyWithoutReferencesKeepsPredictions(heatmapArchiveFactory, tmp_path):
    archive = heatmapArchiveFactory(tmp_path / "plain", withReferences=False)
    output = tmp_path / "zones"
    state = measureCourtZones(archive, output)
    assert state["method"]["sources"] == ["predicted"] and not (output / "evidence/comparison.csv").exists()
    assert {key[0] for key in shares(output)} == {"predicted"}


def testZoneOccupancyRefusesOtherArchives(heatmapArchiveFactory, tmp_path):
    archive = heatmapArchiveFactory(tmp_path / "distance", kind="trackDistance")
    with pytest.raises(ValueError, match="courtHeatmaps"):
        measureCourtZones(archive, tmp_path / "zones")
    assert not (tmp_path / "zones").exists()
