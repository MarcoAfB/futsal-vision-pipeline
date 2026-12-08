import pytest

from futsal.evaluation.teamShape import distribution, frameShape, loadShapeConfig


def testFrameShapeMeasuresCentroidWidthDepthAndOwnGoalDistance():
    shape = frameShape([(5, 5), (8, 10), (11, 15)], "A", 40)
    assert shape == {"centroidXMeters": 8, "centroidYMeters": 10, "widthMeters": 10, "depthMeters": 6,
                     "ownGoalDistanceMeters": 8}
    assert frameShape([(30, 4), (36, 16)], "B", 40)["ownGoalDistanceMeters"] == 7


def testDistributionSummarisesValues():
    assert distribution([1, 2, 3, 4, 5]) == {"mean": 3, "median": 3, "p25": 2, "p75": 4}
    assert distribution([]) is None


def testShapeConfigRefusesSingletonShapes(tmp_path):
    path = tmp_path / "teamShape.yaml"
    path.write_text("schemaVersion: 1\nminPlayers: 1\nincludeGoalkeepers: false\nframesPerSecond: 30\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="minPlayers"):
        loadShapeConfig(path)
