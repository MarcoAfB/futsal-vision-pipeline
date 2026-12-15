from futsal.evaluation.teamRun import assignCrops
from futsal.evaluation.trackTeamLabels import trackLabels
from futsal.teams.sideEvidence import frameEvidence


def clipTeams(crops, features, geometryRows, geometry, config, progress):
    """Team and goalkeeper class per player track of the clip, from the validated per-match rules.

    The clip is one match: its clean crops fit the clusters and each track takes the aggregated
    decision of its detections. Too few clean crops leave every track unlabelled.
    """
    clean = sum(row["clean"] and row["featureIndex"] is not None for row in crops)
    required = max(config["minCleanCrops"], config["clusterCount"])
    if clean < required:
        return {"status": "unavailable", "reason": f"{clean} clean torso crops, {required} required",
                "labels": {}, "trackAssignments": [], "decision": None}
    frames = {row["recordId"]: frameEvidence(row, config["homographyStatuses"]) for row in geometryRows}
    _, _, _, trackAssignments, trackDecisions = assignCrops(crops, features, frames, geometry, config, progress,
                                                            tracked=True)
    (decision,) = trackDecisions.values()
    return {"status": "assigned", "reason": None, "labels": trackLabels(trackAssignments),
            "trackAssignments": trackAssignments, "decision": decision}
