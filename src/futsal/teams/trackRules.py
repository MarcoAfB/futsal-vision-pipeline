from collections import Counter, defaultdict
from itertools import groupby

import numpy as np


def appearanceGroup(vote):
    return "outlier" if vote["source"] == "appearanceOutlier" else vote["cluster"]


def splitTrack(members, votes, rows, minVotes):
    """Split one track where its clean crops change appearance group for at least minVotes crops.

    The group is the cluster, with atypical outfield crops (appearanceOutlier) as a group of their own.
    members follow the crop row order, which is frame order within a segment. A shorter run of
    another group stays in the part before it (in the first long run at the start of the track),
    and crops without a clean vote stay in the part they follow.
    """
    clean = [(position, appearanceGroup(votes[index])) for position, index in enumerate(members)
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

    appearanceOutlier: most clean votes are outfield detections whose appearance is atypical for their
    team, such as a referee inside a team cluster. offCourt: the median projected position lies outside
    the court by more than the margin, such as the bench.
    """
    reasons = {}
    for key, members in tracks.items():
        outliers = [vote["source"] == "appearanceOutlier" for vote in partVotes(members, votes, rows)]
        if 2 * sum(outliers) > len(outliers):
            reasons[key] = "appearanceOutlier"
        elif offCourt(members, positions, court, config):
            reasons[key] = "offCourt"
    return reasons


def overflowGroups(roles, frames, maxOutfield):
    """Outfield parts of each (frame, team) that holds more than maxOutfield of them."""
    groups = defaultdict(list)
    for key, role in roles.items():
        if role["role"] == "outfield":
            for recordId in frames[key]:
                groups[recordId, role["team"]].append(key)
    return [keys for keys in groups.values() if len(keys) > maxOutfield]


def enforceTeamLimits(tracks, roles, votes, rows, maxOutfield, minOverflowFrames):
    """Remove the team of parts that keep a team above maxOutfield outfield parts; roles is updated in place.

    Only a part in at least minOverflowFrames over-limit frames of its team can lose it, so brief excesses
    (a substitution, two tracks on one athlete around an ID switch) stay. Among those parts the least
    typical goes first: the largest mean distance of its votes to their team's appearance, then the
    fewest detections.
    """
    frames = {key: {rows[index]["recordId"] for index in members} for key, members in tracks.items()}

    def priority(key):
        distances = [vote["teamDistance"] for vote in partVotes(tracks[key], votes, rows)]
        return -float(np.mean(distances)), len(tracks[key]), key

    overflowing = overflowGroups(roles, frames, maxOutfield)
    outcome = {"overflowFrames": len(overflowing), "excess": 0}
    while True:
        counts = Counter(key for keys in overflowing for key in keys)
        eligible = [key for key, count in counts.items() if count >= minOverflowFrames]
        if not eligible:
            break
        roles[min(eligible, key=priority)] = {"role": "unassigned", "source": "teamLimitExcess"}
        outcome["excess"] += 1
        overflowing = overflowGroups(roles, frames, maxOutfield)
    outcome["remainingOverflowFrames"] = len(overflowing)
    return outcome
