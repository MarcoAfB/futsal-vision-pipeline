import math

from futsal.evaluation.courtHeatmaps import thirdNames

corridorNames = ("upper", "central", "lower")
zoneFamilies = {"courtThird": thirdNames, "corridor": corridorNames,
                "grid": tuple(f"{third}-{corridor}" for third in thirdNames for corridor in corridorNames),
                "penaltyArea": ("sideA", "sideB", "outside"),
                "teamThird": ("defensive", "middle", "attacking"),
                "teamPenaltyArea": ("own", "opponent", "outside")}
teamFamilies = ("teamThird", "teamPenaltyArea")


def band(value, extent):
    return min(int(3 * value / extent), 2)


def penaltyArea(x, y, court, markings):
    """The area within penaltyDistance of the goal between its posts, as courtModel draws it."""
    middle, half = court["width"] / 2, markings["goalWidth"] / 2
    offset = y - min(max(y, middle - half), middle + half)
    for name, depth in (("sideA", x), ("sideB", court["length"] - x)):
        if math.hypot(depth, offset) <= markings["penaltyDistance"]:
            return name
    return "outside"


def courtZones(point, court, markings):
    """Court-fixed zones of a position; positions in the margin count in the edge zone."""
    x = min(max(point[0], 0.0), court["length"])
    y = min(max(point[1], 0.0), court["width"])
    third, corridor = thirdNames[band(x, court["length"])], corridorNames[band(y, court["width"])]
    return {"courtThird": third, "corridor": corridor, "grid": f"{third}-{corridor}",
            "penaltyArea": penaltyArea(x, y, court, markings)}


def teamZones(zones, team):
    """Zones relative to team A or B under the convention that team A defends Side A in the clip."""
    own, third, area = f"side{team}", zones["courtThird"], zones["penaltyArea"]
    return {"teamThird": "middle" if third == "middle" else "defensive" if third == own else "attacking",
            "teamPenaltyArea": "outside" if area == "outside" else "own" if area == own else "opponent"}


def familyShares(names, family):
    counts = [names.count(zone) for zone in zoneFamilies[family]]
    total = sum(counts)
    return counts, [count / total for count in counts] if total else None
