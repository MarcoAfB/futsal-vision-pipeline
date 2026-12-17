from pathlib import Path

import numpy as np

from futsal.inventory.catalog import readYaml
from futsal.teams.clusterRoles import assignMatch
from futsal.teams.teamClustering import atypicality

court = {"length": 40.0, "width": 20.0}
frozen = {**readYaml(Path("configs/evaluation/teamAssignment.yaml"))[0], "reduction": "none"}


def group(base, count):
    """Crops around one direction; alternating offset sizes give the group a non-zero MAD."""
    rows = []
    for index in range(count):
        radius, angle = (0.02 if index % 2 else 0.04), index * 0.7
        rows.append([*base, radius * np.cos(angle), radius * np.sin(angle)])
    return rows


def scene():
    """Teams A and B, the side A goalkeeper and a referee whose own small cluster is merged into team B."""
    features = group([1, 0, 0], 40) + group([0, 1, 0], 40) + group([0, 0, 1], 10) + [[0, 1, 0, 0.8, 0]] * 5
    positions = [(15.0, 5.0)] * 40 + [(25.0, 15.0)] * 40 + [(1.5, 10.0)] * 10 + [(20.0, 10.0)] * 5
    return np.array(features, dtype=float), np.array(positions, dtype=float)


def assign(config):
    features, positions = scene()
    _, assigned, classNames, decision, _ = assignMatch(features, np.ones(len(features), dtype=bool), positions,
                                                       [None] * len(features),
                                                       [f"frame{index}" for index in range(len(features))],
                                                       court, config)
    return assigned, classNames, decision


def testRefereeInsideATeamGetsNoTeamWhileTheGoalkeeperKeepsItsRole():
    assigned, classNames, decision = assign({**frozen, "appearanceOutliers": {"modifiedZ": 3.5}})

    assert classNames[:80] == ["outfieldPlayerTeamA"] * 40 + ["outfieldPlayerTeamB"] * 40
    assert classNames[80:90] == ["goalkeeperTeamA"] * 10
    assert classNames[90:] == [None] * 5
    assert {item["source"] for item in assigned[90:]} == {"appearanceOutlier"}
    assert all(item["teamVote"] == assigned[40]["team"] for item in assigned[90:])
    assert decision["appearanceOutliers"] == 5


def testWithoutTheSettingTheRefereeJoinsItsNearestTeam():
    assigned, classNames, decision = assign(frozen)

    assert classNames[90:] == ["outfieldPlayerTeamB"] * 5 and decision["appearanceOutliers"] is None
    assert all(item["teamDistance"] > assigned[40]["teamDistance"] for item in assigned[90:])


def testAtypicalityIgnoresCropsOutsideTheReferenceAndAZeroMad():
    features = np.array(group([1, 0, 0], 20) + [[0.2, 0, 1, 0, 0]] + [[0, 1, 0, 0, 0]] * 4, dtype=float)
    teamOf = np.array([0] * 21 + [1] * 4)
    reference = np.array([True] * 20 + [False] + [True] * 4)
    distance, score = atypicality(features, teamOf, reference)

    assert score[20] > 3.5 and np.abs(score[:20]).max() < 1.5
    assert np.allclose(distance[21:], 0) and np.all(score[21:] == 0)
