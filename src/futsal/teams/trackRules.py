from collections import Counter, defaultdict
from itertools import groupby

import numpy as np


def splitTrack(members, votes, rows, minVotes):
    """Split one track where its clean crops change appearance cluster for at least minVotes crops.

    members follow the crop row order, which is frame order within a segment. A shorter run of
    another cluster stays in the part before it (in the first long run at the start of the track),
    and crops without a clean vote stay in the part they follow.
    """
    clean = [(position, votes[index]["cluster"]) for position, index in enumerate(members)
             if votes[index] and rows[index]["clean"]]
    starts, current = [], None
    for cluster, run in groupby(clean, key=lambda item: item[1]):
        run = list(run)
        if len(run) >= minVotes and cluster != current:
            starts.append(run[0][0])
            current = cluster
    bounds = [0, *starts[1:], len(members)]
    return [members[first:last] for first, last in zip(bounds[:-1], bounds[1:], strict=True)]


def partVotes(members, votes, rows):
    """Votes of the clean crops of a track part, or all its votes when none is clean."""
    embedded = [index for index in members if votes[index]]
    return [votes[index] for index in ([index for index in embedded if rows[index]["clean"]] or embedded)]


def offCourt(members, positions, court, config):
    projected = positions[members][np.isfinite(positions[members]).all(1)]
    if len(projected) < config["minEvidence"]:
        return False
    x, y = np.median(projected, axis=0)
    margin = config["trackRules"]["offCourtMarginMeters"]
    return not (-margin <= x <= court["length"] + margin and -margin <= y <= court["width"] + margin)


def unassignedParts(tracks, votes, rows, positions, court, config):
    """Track parts left without a team, with the reason.

    foreignCluster: most clean votes come from a cluster that is neither team nor goalkeeper and was
    merged into the nearest team, typically a referee. offCourt: the median projected position lies
    outside the court by more than the margin, such as the bench.
    """
    rules, reasons = config["trackRules"], {}
    for key, members in tracks.items():
        merged = [vote["source"] == "mergedNearestTeam" for vote in partVotes(members, votes, rows)]
        if rules["foreignClusterUnassigned"] and 2 * sum(merged) > len(merged):
            reasons[key] = "foreignCluster"
        elif offCourt(members, positions, court, config):
            reasons[key] = "offCourt"
    return reasons


def mostCommon(values):
    counts = Counter(values)
    return min(counts, key=lambda value: (-counts[value], value))


def overflowGroups(roles, frames, maxOutfield):
    """Outfield parts of each (frame, team) that holds more than maxOutfield of them."""
    groups = defaultdict(list)
    for key, role in roles.items():
        if role["role"] == "outfield":
            for recordId in frames[key]:
                groups[recordId, role["team"]].append(key)
    return [keys for keys in groups.values() if len(keys) > maxOutfield]


def enforceTeamLimits(tracks, roles, votes, rows, names, maxOutfield):
    """Keep at most maxOutfield outfield parts per team in any frame, removing the weakest part first.

    Weakest means the fewest votes for its team, then the fewest detections. The removed part becomes
    the goalkeeper of its team when its main cluster is a goalkeeper cluster of the side named like the
    team and that goalkeeper is free in all its frames; otherwise it stays without a team. roles is
    updated in place.
    """
    frames = {key: {rows[index]["recordId"] for index in members} for key, members in tracks.items()}
    keeperFrames = defaultdict(set)
    for key, role in roles.items():
        if role["role"] == "goalkeeper":
            keeperFrames[role["side"]] |= frames[key]
    keeperClusters = {vote["cluster"]: vote["side"] for vote in votes if vote and vote["role"] == "goalkeeper"}

    def strength(key):
        teamVotes = sum(vote["teamVote"] == roles[key]["team"] for vote in partVotes(tracks[key], votes, rows))
        return teamVotes, len(tracks[key]), key

    overflowing = overflowGroups(roles, frames, maxOutfield)
    outcome = {"overflowFrames": len(overflowing), "goalkeepers": 0, "excess": 0}
    while overflowing:
        key = min({key for keys in overflowing for key in keys}, key=strength)
        side = names[roles[key]["team"]]
        cluster = mostCommon(vote["cluster"] for vote in partVotes(tracks[key], votes, rows))
        if keeperClusters.get(cluster) == side and not frames[key] & keeperFrames[side]:
            roles[key] = {"role": "goalkeeper", "side": side, "source": "teamLimitGoalkeeper"}
            keeperFrames[side] |= frames[key]
            outcome["goalkeepers"] += 1
        else:
            roles[key] = {"role": "unassigned", "source": "teamLimitExcess"}
            outcome["excess"] += 1
        overflowing = overflowGroups(roles, frames, maxOutfield)
    return outcome
