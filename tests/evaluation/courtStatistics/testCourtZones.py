from futsal.evaluation.courtZones import courtZones, familyShares, teamZones

court = {"length": 40.0, "width": 20.0}
markings = {"goalWidth": 3.0, "penaltyDistance": 6.0}


def testCourtZonesNameThirdsCorridorsAndPenaltyAreas():
    assert courtZones((5, 5), court, markings) == {"courtThird": "sideA", "corridor": "upper",
                                                   "grid": "sideA-upper", "penaltyArea": "outside"}
    assert courtZones((20, 10), court, markings)["grid"] == "middle-central"
    assert courtZones((35, 10), court, markings)["penaltyArea"] == "sideB"


def testPenaltyAreaIsTheDistanceToTheGoalBetweenItsPosts():
    assert courtZones((6, 10), court, markings)["penaltyArea"] == "sideA"
    assert courtZones((6.01, 10), court, markings)["penaltyArea"] == "outside"
    assert courtZones((0.5, 11.5 + 5.9), court, markings)["penaltyArea"] == "sideA"
    assert courtZones((0.5, 11.5 + 6.1), court, markings)["penaltyArea"] == "outside"


def testMarginPositionsCountInTheEdgeZone():
    assert courtZones((-1, 25), court, markings) == {"courtThird": "sideA", "corridor": "lower",
                                                     "grid": "sideA-lower", "penaltyArea": "outside"}
    assert courtZones((41, 10), court, markings)["penaltyArea"] == "sideB"


def testTeamZonesFollowTheDefendedSide():
    zones = courtZones((35, 10), court, markings)
    assert teamZones(zones, "A") == {"teamThird": "attacking", "teamPenaltyArea": "opponent"}
    assert teamZones(zones, "B") == {"teamThird": "defensive", "teamPenaltyArea": "own"}
    assert teamZones(courtZones((20, 10), court, markings), "A") == {"teamThird": "middle",
                                                                     "teamPenaltyArea": "outside"}


def testFamilySharesCountEveryZone():
    assert familyShares(["sideA", "sideA", "sideB"], "courtThird") == ([2, 0, 1], [2 / 3, 0, 1 / 3])
    assert familyShares([], "corridor") == ([0, 0, 0], None)
