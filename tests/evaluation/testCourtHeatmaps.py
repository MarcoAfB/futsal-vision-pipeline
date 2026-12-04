from pathlib import Path

import numpy as np
import pytest

from futsal.evaluation.courtHeatmaps import (
    densityGrid,
    dispersion,
    inMargin,
    loadHeatmapConfig,
    shares,
    thirdShares,
    totalVariation,
    zoneCounts,
)

court = {"length": 40.0, "width": 20.0}


def testZoneCountsClampMarginPositionsIntoEdgeZones():
    points = [[0, 0], [4.9, 4.9], [5, 5], [40, 20], [-1.5, 10], [41, -2]]
    counts = zoneCounts(points, court, 5)
    assert counts.shape == (8, 4)
    assert counts[0, 0] == 2 and counts[1, 1] == 1 and counts[7, 3] == 1
    assert counts[0, 2] == 1 and counts[7, 0] == 1 and counts.sum() == len(points)
    assert inMargin(points, court) == 2


def testZonesCoverCourtsThatDoNotDivideEvenly():
    counts = zoneCounts([[37.9, 18.5]], {"length": 38.0, "width": 19.0}, 5)
    assert counts.shape == (8, 4) and counts[7, 3] == 1


def testOccupancyComparisonUsesSharesNotCounts():
    first = shares(zoneCounts([[1, 1], [1, 1], [21, 11]], court, 5))
    second = shares(zoneCounts([[1, 1]] * 20 + [[21, 11]] * 10, court, 5))
    assert totalVariation(first, second) == pytest.approx(0)
    other = shares(zoneCounts([[39, 19]], court, 5))
    assert totalVariation(first, other) == pytest.approx(1)
    assert shares(np.zeros((8, 4))) is None and totalVariation(first, None) is None


def testThirdsFollowFixedCourtSides():
    assert thirdShares([[1, 1], [13.3, 5], [13.3, 5], [40, 1]], court) == {
        "sideA": 0.75, "middle": 0.0, "sideB": 0.25}
    assert thirdShares([], court) is None


def testDispersionIsRootMeanSquareDistanceFromCentroid():
    assert dispersion([[0, 0], [6, 8]]) == pytest.approx(5)
    assert dispersion([]) is None


def testDensityGridIsNormalisedAndIndexedByRowThenColumn():
    grid = densityGrid([[2.5, 17.5]], court, 1, 1)
    assert grid.shape == (20, 40) and grid.sum() == pytest.approx(1)
    assert np.unravel_index(grid.argmax(), grid.shape) == (17, 2)
    assert densityGrid([], court, 1, 1) is None
    assert densityGrid([[1, 1]], court, 1, 30).shape == (20, 40)


def testHeatmapConfigIsFrozenAndValidated(tmp_path):
    config, evidence = loadHeatmapConfig(Path("configs/evaluation/heatmaps.yaml"))
    assert config["zoneCellMeters"] == 5 and evidence["sha256"]
    path = tmp_path / "heatmaps.yaml"
    path.write_text("schemaVersion: 1\nzoneCellMeters: 0\ndisplayCellMeters: 1\nsmoothingSigmaMeters: 1\n"
                    "minTrackPositions: 20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="zoneCellMeters"):
        loadHeatmapConfig(path)
    path.write_text("schemaVersion: 1\nzoneCellMeters: 5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected or missing"):
        loadHeatmapConfig(path)
