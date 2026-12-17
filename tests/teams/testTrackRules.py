import numpy as np
import pytest

from futsal.evaluation.trackTeamLabels import trackLabels
from futsal.teams.trackRoles import assignTracks
from futsal.teams.trackRules import splitTrack

court = {"length": 40.0, "width": 20.0}
baseConfig = {"minEvidence": 3, "goalRadiusMeters": 4.0, "goalkeeperZoneMin": 0.5}
segment = "clip:segment001"
# Clusters 0 and 1 are the outfield teams and cluster 2 the side B goalkeeper; teamDistance is the
# cosine distance of a crop to its team's appearance.
unprojected = [np.nan, np.nan]


def rules(**overrides):
    return {**baseConfig, "trackRules": {"splitMinVotes": 3, "offCourtMarginMeters": 2.0, "maxOutfieldPerTeam": 4,
                                         "minOverflowFrames": 2, **overrides}}


def row(frame, track, clean=True):
    return {"recordId": f"clip:{frame:07d}", "segmentId": segment, "trackId": track, "confidence": 0.9,
            "clean": clean}


def outfield(team, distance=0.1):
    return {"role": "outfield", "team": team, "teamVote": team, "source": "largestCluster", "cluster": team,
            "teamDistance": distance}


def outlier():
    """An atypical crop inside the team 1 cluster, such as a referee."""
    return {"role": "unassigned", "teamVote": 1, "source": "appearanceOutlier", "cluster": 1, "teamDistance": 0.5}


def keeper(side="B"):
    return {"role": "goalkeeper", "side": side, "teamVote": 1, "source": "goalZone", "cluster": 2,
            "teamDistance": 0.3}


def clusters(labels, clean=True):
    return [row(frame, 1, clean) for frame in range(len(labels))], [outfield(label) for label in labels]


def parts(labels, clean=True, minVotes=3):
    rows, votes = clusters(labels, clean)
    return splitTrack(list(range(len(rows))), votes, rows, minVotes)


def testLongRunOfAnotherClusterOpensAPart():
    assert parts([0, 0, 0, 1, 1, 1, 0, 0, 0]) == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]


def testShortRunsStayInTheLongRunAroundThem():
    assert parts([0, 0, 0, 1, 1, 0, 0, 0]) == [list(range(8))]
    assert parts([1, 0, 0, 0, 1, 1, 1]) == [[0, 1, 2, 3], [4, 5, 6]]


def testUncleanCropsDoNotSplitATrack():
    rows, votes = clusters([0, 0, 0, 1, 1, 1, 0, 0, 0])
    for index in (3, 4, 5):
        rows[index]["clean"] = False
    assert splitTrack(list(range(9)), votes, rows, 3) == [list(range(9))]


def goalkeeperSwitch():
    """Track 10 follows the side B goalkeeper, then an outfield player of cluster 0 after an ID switch;
    the goalkeeper is detected again as track 35 while track 10 still exists."""
    rows = [row(frame, 10) for frame in range(10)] + [row(frame, 35) for frame in range(7, 10)]
    votes = [keeper()] * 6 + [outfield(0)] * 4 + [keeper()] * 3
    positions = [[38.5, 10]] * 6 + [[30, 8]] * 4 + [[39, 10]] * 3
    return rows, votes, np.array(positions, dtype=float)


def testWithoutRulesAnIdSwitchKeepsTheWholeTrackAndDemotesTheGoalkeeper():
    rows, votes, positions = goalkeeperSwitch()
    _, classes, decision = assignTracks(rows, votes, positions, court, [0, 1], baseConfig)

    assert classes[:10] == ["goalkeeperTeamB"] * 10
    assert classes[10:] == ["outfieldPlayerTeamB"] * 3
    assert decision["splitTracks"] == 0 and decision["demotedGoalkeeperTracks"] == 1


def testSplitTrackFreesTheGoalkeeperSlotOfTheSwitchedPlayer():
    rows, votes, positions = goalkeeperSwitch()
    assigned, classes, decision = assignTracks(rows, votes, positions, court, [0, 1], rules())

    assert classes == ["goalkeeperTeamB"] * 6 + ["outfieldPlayerTeamA"] * 4 + ["goalkeeperTeamB"] * 3
    assert [item["trackPart"] for item in assigned] == [0] * 6 + [1] * 4 + [0] * 3
    assert decision["splitTracks"] == 1 and decision["trackParts"] == 3 and decision["tracks"] == 2
    assert decision["demotedGoalkeeperTracks"] == 0


def refereeScene():
    """Track 6 is a referee; track 3 follows the other referee, then a team 1 player after an ID switch."""
    rows = [row(frame, track) for track in (1, 6, 3) for frame in range(8)]
    votes = [outfield(0)] * 8 + [outlier()] * 8 + [outlier()] * 4 + [outfield(1)] * 4
    return rows, votes, np.array([unprojected] * 24, dtype=float)


def testAtypicalAppearancePartsStayWithoutATeam():
    rows, votes, positions = refereeScene()
    assigned, classes, decision = assignTracks(rows, votes, positions, court, [0, 1], rules())

    assert classes == ["outfieldPlayerTeamA"] * 8 + [None] * 12 + ["outfieldPlayerTeamB"] * 4
    assert {assigned[index]["source"] for index in range(8, 20)} == {"appearanceOutlier"}
    assert decision["unassignedParts"] == {"appearanceOutlier": 2} and decision["splitTracks"] == 1


def testOccasionalAtypicalCropTakesTheTeamOfItsPart():
    rows = [row(frame, 1) for frame in range(6)]
    votes = [outfield(1)] * 2 + [outlier()] + [outfield(1)] * 3
    _, classes, decision = assignTracks(rows, votes, np.array([unprojected] * 6, dtype=float), court, [0, 1],
                                        rules())

    assert classes == ["outfieldPlayerTeamB"] * 6 and decision["unassignedParts"] == {}


def testTrackParkedBeyondTheCourtMarginStaysWithoutATeam():
    rows = [row(frame, track) for track in (1, 2, 3) for frame in range(3)]
    positions = [[20, -4]] * 3 + [[20, -1]] * 3 + [[20, -4], unprojected, unprojected]
    assigned, classes, decision = assignTracks(rows, [outfield(0)] * 9, np.array(positions, dtype=float),
                                               court, [0, 1], rules())

    assert classes == [None] * 3 + ["outfieldPlayerTeamA"] * 6
    assert assigned[0]["source"] == "offCourt" and decision["unassignedParts"] == {"offCourt": 1}


def crowdedTeam():
    """Five team 1 parts share frames 0-1: track 4 has the fewest detections, track 5 the least typical
    appearance (a referee inside the team cluster with too few atypical crops to be flagged)."""
    rows = [row(frame, track) for track in (1, 2, 3) for frame in range(3)] + [row(0, 4), row(1, 4)]
    rows += [row(frame, track) for track in (5, 9) for frame in range(3)]
    votes = [outfield(1)] * 11 + [outfield(1, distance=0.4)] * 3 + [outfield(0)] * 3
    return rows, votes, np.array([unprojected] * len(rows), dtype=float)


def testLeastTypicalOfFiveOutfieldPartsInAFrameStaysWithoutATeam():
    rows, votes, positions = crowdedTeam()
    assigned, classes, decision = assignTracks(rows, votes, positions, court, [0, 1], rules())

    assert classes[:11] == ["outfieldPlayerTeamB"] * 11 and classes[11:14] == [None] * 3
    assert classes[14:] == ["outfieldPlayerTeamA"] * 3 and assigned[11]["source"] == "teamLimitExcess"
    assert decision["teamLimits"] == {"overflowFrames": 2, "excess": 1, "remainingOverflowFrames": 0}


def testBriefExcessOfOneTeamIsTolerated():
    rows, votes, positions = crowdedTeam()
    _, classes, decision = assignTracks(rows, votes, positions, court, [0, 1], rules(minOverflowFrames=3))

    assert classes[:14] == ["outfieldPlayerTeamB"] * 14
    assert decision["teamLimits"] == {"overflowFrames": 2, "excess": 0, "remainingOverflowFrames": 2}


def labelRow(frame, part, className):
    return {"recordId": f"clip:{frame:07d}", "segmentId": segment, "trackId": 10, "trackPart": part,
            "className": className, "role": "outfield"}


def testTrackLabelsAllowOneClassPerTrackPart():
    labels = trackLabels([labelRow(0, 0, "goalkeeperTeamB"), labelRow(1, 1, "outfieldPlayerTeamA")])

    assert labels[("clip:0000001", segment, 10)]["teamClass"] == "outfieldPlayerTeamA"
    with pytest.raises(ValueError, match="more than one class to track part"):
        trackLabels([labelRow(0, 1, "goalkeeperTeamB"), labelRow(1, 1, "outfieldPlayerTeamA")])
