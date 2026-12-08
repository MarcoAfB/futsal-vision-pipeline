from pathlib import Path

import pytest

from futsal.evaluation.possession import (
    frameState,
    loadPossessionConfig,
    possessionShares,
    possessionSpells,
    possessionSwitches,
    relativeDistance,
    smoothTimeline,
    stateConfusion,
)

config = {"maxRelativeDistance": 0.5, "contestedRatio": 1.25}


def athlete(x, footY, height=100):
    return [x - 10, footY - height, x + 10, footY]


def testRelativeDistanceScalesWithAthleteHeight():
    near, far = athlete(100, 500, height=200), athlete(100, 500, height=50)
    assert relativeDistance((100, 450), near) == pytest.approx(0.25)
    assert relativeDistance((100, 450), far) == pytest.approx(1.0)


def testFrameStateNamesTheNearestTeamWithinTheRadius():
    athletes = [(athlete(100, 500), "A"), (athlete(160, 500), "B")]
    assert frameState((110, 495), athletes, config) == {"state": "teamA", "distance": pytest.approx(0.1118, abs=1e-4),
                                                         "athleteIndex": 0}
    assert frameState(None, athletes, config)["state"] == "noBall"
    assert frameState((400, 100), athletes, config)["state"] == "free"
    assert frameState((110, 495), [(athlete(100, 500), None), (athlete(160, 500), "B")], config)["state"] == \
        "unlabelled"


def testFrameStateMarksCloseRivalsAsContested():
    athletes = [(athlete(100, 500), "A"), (athlete(130, 500), "B"), (athlete(104, 500), "A")]
    assert frameState((116, 500), athletes, config)["state"] == "contested"
    assert frameState((105, 500), athletes, config)["state"] == "teamA"


def testTimelineConfirmsSwitchesAndHoldsShortGaps():
    states = ["teamA", "teamA", "teamA", "noBall", "teamA", "teamB", "teamB", "teamB", "free", "free", "free",
              "teamA"]
    assert smoothTimeline(states, holdFrames=2, switchFrames=3) == [
        "teamA"] * 5 + ["teamB"] * 5 + ["none", "none"]


def testTimelineIgnoresInterruptedSwitchesAndStartsUnknown():
    assert smoothTimeline(["teamA", "teamA", "teamA", "teamB", "teamB", "noBall", "teamB"], 2, 3) == ["teamA"] * 7
    assert smoothTimeline(["teamB", "teamB", "free"], 2, 3) == ["none", "none", "none"]
    assert smoothTimeline(["teamB", "contested", "teamB"], 0, 1) == ["teamB", "none", "teamB"]


def testSpellsSwitchesAndSharesFollowTheSmoothedTimeline():
    smoothed = ["teamA", "teamA", "none", "teamA", "teamB", "teamB"]
    spells = possessionSpells([10, 11, 12, 13, 14, 15], smoothed, 30)
    assert [(spell["team"], spell["startFrame"], spell["frames"]) for spell in spells] == [
        ("teamA", 10, 2), ("teamA", 13, 1), ("teamB", 14, 2)]
    assert spells[0]["seconds"] == pytest.approx(2 / 30) and possessionSwitches(spells) == 1
    assert possessionShares(smoothed) == {"teamAFrames": 3, "teamBFrames": 2, "teamAShare": 0.6}
    assert possessionShares(["none", "free"])["teamAShare"] is None


def testStateConfusionKeepsStateOrder():
    confusion = stateConfusion(["teamB", "teamA", "noBall"], ["teamA", "teamA", "noBall"])
    assert confusion["labels"] == ["teamA", "teamB", "noBall"]
    assert confusion["matrix"] == [[1, 0, 0], [1, 0, 0], [0, 0, 1]]


def testPossessionConfigIsFrozenAndValidated(tmp_path):
    loaded, evidence = loadPossessionConfig(Path("configs/evaluation/possession.yaml"))
    assert loaded["framesPerSecond"] == 30 and evidence["sha256"]
    path = tmp_path / "possession.yaml"
    path.write_text("schemaVersion: 1\nmaxRelativeDistance: 0.5\ncontestedRatio: 0.9\nholdFrames: 6\n"
                    "switchFrames: 3\nframesPerSecond: 30\n", encoding="utf-8")
    with pytest.raises(ValueError, match="contestedRatio"):
        loadPossessionConfig(path)
