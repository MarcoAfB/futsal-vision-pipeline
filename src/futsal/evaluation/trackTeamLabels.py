from futsal.datasets.datasetFiles import readJson
from futsal.evaluation.evaluationData import readJsonLines
from futsal.evaluation.homographyRun import sealedStage
from futsal.evaluation.teamMetrics import athleteClassNames
from futsal.evaluation.teamRun import sealedKind


def trackLabels(rows):
    """Team class per (recordId, segmentId, trackId); one class per track part is a contract of the input.

    Archives written before tracks could be split hold a single part 0 per trajectory.
    """
    labels, classes = {}, {}
    for row in rows:
        key = (row["recordId"], row["segmentId"], row["trackId"])
        part = (row["segmentId"], row["trackId"], row.get("trackPart", 0))
        if key in labels:
            raise ValueError(f"Team evaluation repeats track {part[:2]} in {row['recordId']}.")
        if classes.setdefault(part, row["className"]) != row["className"]:
            raise ValueError(f"Team evaluation assigns more than one class to track part {part}.")
        labels[key] = {"teamClass": row["className"], "role": row["role"],
                       "unassignedReason": row.get("unassignedReason")}
    return labels


def teamInputs(tracking, condition, featuresDir, teamEvaluationDir):
    """Verified track-level team labels of one tracker condition and the per-match naming source."""
    _, featureState, features = sealedKind(featuresDir, "teamFeatures", "Team features")
    teamRoot, teamState, team = sealedKind(teamEvaluationDir, "teamEvaluation", "Team evaluation")
    source = featureState["inputs"].get("tracking", {})
    if (source.get("contractId"), source.get("conditionId")) != (tracking["contractId"], condition):
        raise ValueError("Team features were not extracted from this tracking condition.")
    if teamState["inputs"]["features"]["contractId"] != features["contractId"]:
        raise ValueError("The team evaluation does not use these team features.")
    if "track" not in teamState["aggregations"]:
        raise ValueError("The team evaluation has no track-level assignment.")
    labels = trackLabels(readJsonLines(teamRoot / "evidence" / "trackAssignments.jsonl"))
    naming = {matchId: decision["outfieldNaming"]["source"]
              for matchId, decision in readJson(teamRoot / "evidence" / "trackMatches.json").items()}
    return features, team, teamState, labels, naming


def detailedReferences(referenceEvaluationDir, teamState):
    """The detailed athlete references the team evaluation was scored against, by record ID."""
    if referenceEvaluationDir is None:
        return None, None
    identity, references, _ = sealedStage(referenceEvaluationDir, lambda classes: set(athleteClassNames) <= set(classes),
                                          "Detailed reference evaluation")
    if identity["contractId"] != teamState["inputs"]["references"]["contractId"]:
        raise ValueError("The team evaluation was scored against different detailed references.")
    return identity, {reference["recordId"]: reference for reference in references}
