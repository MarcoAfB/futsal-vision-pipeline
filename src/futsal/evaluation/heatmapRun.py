import math
from collections import Counter, defaultdict
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.courtHeatmaps import (
    centroid,
    dispersion,
    inMargin,
    loadHeatmapConfig,
    shares,
    thirdNames,
    thirdShares,
    totalVariation,
    zoneCounts,
)
from futsal.evaluation.evaluationData import readJsonLines, validateResearchOutput
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.homographyMetrics import athleteClasses
from futsal.evaluation.homographyRun import sealedStage
from futsal.evaluation.teamMetrics import athleteClassNames, athleteRecord
from futsal.evaluation.teamRun import sealedKind
from futsal.evaluation.trackDistance import (
    alignedHomographies,
    bottomBorderTolerancePixels,
    measureTrajectories,
    projectPositions,
)
from futsal.evaluation.trackingRun import sealedTrackingEvidence
from futsal.reporting.researchReport import writeCsv
from futsal.training.trainingRun import snapshotCode, utcNow

groupNames = ("all", "teamA", "teamB", *athleteClassNames, "unassigned")
positionFields = ("matchId", "sourceId", "segmentId", "trackId", "recordId", "frameIndex", "className",
                  "confidence", "positionStatus", "courtXMeters", "courtYMeters", "teamClass", "role",
                  "commonGeometry")
referenceFields = ("matchId", "sourceId", "recordId", "frameIndex", "annotationIndex", "className",
                   "positionStatus", "courtXMeters", "courtYMeters", "commonGeometry")
zoneFields = ("source", "cohort", "matchId", "group", "zoneX", "zoneY", "count", "share")
trackFields = ("matchId", "segmentId", "trackId", "teamClass", "observations", "validPositions",
               "centroidXMeters", "centroidYMeters", "dispersionMeters", "inMargin")
comparisonFields = ("cohort", "matchId", "group", "predictedPositions", "referencePositions",
                    "zoneTotalVariation", "centroidDistanceMeters", "thirdsMeanAbsoluteError",
                    *(f"{source}{name[0].upper()}{name[1:]}" for source in ("predicted", "reference")
                      for name in thirdNames))


def matchCourt(geometry, matchId):
    measured = geometry["matchDimensions"].get(matchId)
    dimensions = measured or geometry["defaultDimensions"]
    return {"length": dimensions["length"], "width": dimensions["width"],
            "dimensionSource": "matchConfig" if measured else geometry["defaultSource"]}


def groupsOf(teamClass):
    return ("all", "unassigned") if teamClass is None else ("all", f"team{teamClass[-1]}", teamClass)


def trackLabels(rows):
    """Team class per (recordId, segmentId, trackId); one class per trajectory is a contract of the input."""
    labels, classes = {}, {}
    for row in rows:
        key = (row["recordId"], row["segmentId"], row["trackId"])
        track = (row["segmentId"], row["trackId"])
        if key in labels:
            raise ValueError(f"Team evaluation repeats track {track} in {row['recordId']}.")
        if classes.setdefault(track, row["className"]) != row["className"]:
            raise ValueError(f"Team evaluation assigns more than one class to track {track}.")
        labels[key] = {"teamClass": row["className"], "role": row["role"]}
    return labels


def frameStatuses(references, aligned, detailed):
    frames = {}
    for reference, row in zip(references, aligned, strict=True):
        predicted = "missing" if row is None else row["prediction"]["status"]
        annotated = "missing" if row is None else row["reference"]["status"]
        frames[reference["recordId"]] = {
            "matchId": reference["matchId"], "predicted": predicted, "reference": annotated,
            "commonGeometry": detailed is not None and reference["recordId"] in detailed
            and predicted == annotated == "verified"}
    return frames


def referencePositions(references, aligned, detailed, geometry, margin):
    rows = []
    for reference, row in zip(references, aligned, strict=True):
        record = detailed.get(reference["recordId"])
        if record is None:
            continue
        if record["imageSha256"] != reference["imageSha256"] or record["dimensions"] != reference["dimensions"]:
            raise ValueError(f"Tracking and detailed references disagree for {reference['recordId']}.")
        targets = athleteRecord(record, "targets")["targets"]
        positions = projectPositions([target["box"] for target in targets], None if row is None else row["reference"],
                                     reference["dimensions"][1], matchCourt(geometry, reference["matchId"]), margin)
        for target, (status, point) in zip(targets, positions, strict=True):
            x, y = point if point is not None else (None, None)
            rows.append({**{key: reference[key] for key in ("matchId", "sourceId", "recordId", "frameIndex")},
                         "annotationIndex": target["annotationIndex"], "className": target["className"],
                         "positionStatus": status, "courtXMeters": x, "courtYMeters": y})
    return rows


def groupedPoints(rows, classKey, cohort):
    grouped = defaultdict(list)
    for row in rows:
        if row["positionStatus"] == "valid" and (cohort == "available" or row["commonGeometry"]):
            for group in groupsOf(row[classKey]):
                grouped[row["matchId"], group].append((row["courtXMeters"], row["courtYMeters"]))
    return grouped


def zoneRows(source, cohort, grouped, courts, cell):
    rows = []
    for (matchId, group), points in sorted(grouped.items(), key=lambda item: (item[0][0], groupNames.index(item[0][1]))):
        counts = zoneCounts(points, courts[matchId], cell)
        fractions = shares(counts)
        rows += [{"source": source, "cohort": cohort, "matchId": matchId, "group": group, "zoneX": x, "zoneY": y,
                  "count": int(counts[x, y]), "share": float(fractions[x, y])}
                 for x in range(counts.shape[0]) for y in range(counts.shape[1])]
    return rows


def comparisonRow(cohort, matchId, group, predicted, reference, court, cell):
    predictedThirds, referenceThirds = thirdShares(predicted, court), thirdShares(reference, court)
    predictedCentre, referenceCentre = centroid(predicted), centroid(reference)
    row = {"cohort": cohort, "matchId": matchId, "group": group, "predictedPositions": len(predicted),
           "referencePositions": len(reference),
           "zoneTotalVariation": totalVariation(shares(zoneCounts(predicted, court, cell)) if predicted else None,
                                                shares(zoneCounts(reference, court, cell)) if reference else None),
           "centroidDistanceMeters": math.dist(predictedCentre, referenceCentre)
           if predictedCentre and referenceCentre else None,
           "thirdsMeanAbsoluteError": sum(abs(predictedThirds[name] - referenceThirds[name]) for name in thirdNames)
           / len(thirdNames) if predictedThirds and referenceThirds else None}
    for source, thirds in (("predicted", predictedThirds), ("reference", referenceThirds)):
        for name in thirdNames:
            row[f"{source}{name[0].upper()}{name[1:]}"] = thirds[name] if thirds else None
    return row


def trackRows(observations, courts):
    tracks = defaultdict(list)
    for row in observations:
        tracks[row["matchId"], row["segmentId"], row["trackId"]].append(row)
    rows = []
    for (matchId, segmentId, trackId), items in sorted(tracks.items()):
        points = [(row["courtXMeters"], row["courtYMeters"]) for row in items if row["positionStatus"] == "valid"]
        centre = centroid(points)
        rows.append({"matchId": matchId, "segmentId": segmentId, "trackId": trackId,
                     "teamClass": next((row["teamClass"] for row in items if row["teamClass"]), None),
                     "observations": len(items), "validPositions": len(points),
                     "centroidXMeters": centre[0] if centre else None,
                     "centroidYMeters": centre[1] if centre else None,
                     "dispersionMeters": dispersion(points), "inMargin": inMargin(points, courts[matchId])})
    return rows


def matchSummary(matchId, frames, observations, references, court, naming):
    def validPoints(rows):
        return [(row["courtXMeters"], row["courtYMeters"]) for row in rows if row["positionStatus"] == "valid"]

    matchFrames = [frame for frame in frames.values() if frame["matchId"] == matchId]
    predicted = [row for row in observations if row["matchId"] == matchId]
    annotated = [row for row in references if row["matchId"] == matchId]
    return {"court": court, "teamNamingSource": naming,
            "frames": {"tracking": len(matchFrames),
                       "predictedHomography": dict(Counter(frame["predicted"] for frame in matchFrames)),
                       "referenceHomography": dict(Counter(frame["reference"] for frame in matchFrames)),
                       "commonGeometry": sum(frame["commonGeometry"] for frame in matchFrames)},
            "predicted": {"positionStatuses": dict(Counter(row["positionStatus"] for row in predicted)),
                          "unassignedValidPositions": sum(row["positionStatus"] == "valid" and row["teamClass"] is None
                                                          for row in predicted),
                          "inMargin": inMargin(validPoints(predicted), court)},
            "reference": {"positionStatuses": dict(Counter(row["positionStatus"] for row in annotated)),
                          "inMargin": inMargin(validPoints(annotated), court)} if references is not None else None}


def teamInputs(tracking, condition, homography, featuresDir, teamEvaluationDir):
    _, featureState, features = sealedKind(featuresDir, "teamFeatures", "Team features")
    teamRoot, teamState, team = sealedKind(teamEvaluationDir, "teamEvaluation", "Team evaluation")
    source = featureState["inputs"].get("tracking", {})
    if (source.get("contractId"), source.get("conditionId")) != (tracking["contractId"], condition):
        raise ValueError("Team features were not extracted from this tracking condition.")
    if teamState["inputs"]["features"]["contractId"] != features["contractId"]:
        raise ValueError("The team evaluation does not use these team features.")
    if teamState["inputs"]["homography"]["contractId"] != homography["contractId"]:
        raise ValueError("The team evaluation uses a different homography evaluation.")
    if "track" not in teamState["aggregations"]:
        raise ValueError("The team evaluation has no track-level assignment.")
    labels = trackLabels(readJsonLines(teamRoot / "evidence" / "trackAssignments.jsonl"))
    naming = {matchId: decision["outfieldNaming"]["source"]
              for matchId, decision in readJson(teamRoot / "evidence" / "trackMatches.json").items()}
    return features, team, teamState, labels, naming


def detailedInputs(referenceEvaluationDir, teamState):
    if referenceEvaluationDir is None:
        return None, None
    identity, references, _ = sealedStage(referenceEvaluationDir, lambda classes: set(athleteClassNames) <= set(classes),
                                          "Detailed reference evaluation")
    if identity["contractId"] != teamState["inputs"]["references"]["contractId"]:
        raise ValueError("The team evaluation was scored against different detailed references.")
    return identity, {reference["recordId"]: reference for reference in references}


def buildHeatmaps(trackingDir, condition, homographyEvaluationDir, teamFeaturesDir, teamEvaluationDir, outputDir,
                  configPath, *, referenceEvaluationDir=None):
    startedAt = utcNow()
    inputDirs = [Path(path).resolve() for path in (trackingDir, homographyEvaluationDir, teamFeaturesDir,
                                                   teamEvaluationDir, referenceEvaluationDir) if path is not None]
    outputDir = validateResearchOutput(outputDir, inputDirs, [Path(configPath)])
    config, configEvidence = loadHeatmapConfig(configPath)
    tracking, selected, predictions, protocol = sealedTrackingEvidence(trackingDir, condition)
    if not tracking["tracked"] or not athleteClasses.intersection(tracking["classes"]):
        raise ValueError("Heatmaps require a tracker condition with track IDs and athlete classes.")
    homographyRoot, homographyState, homography = sealedKind(
        homographyEvaluationDir, "homographyEvaluation", "Homography evaluation")
    features, team, teamState, labels, naming = teamInputs(tracking, condition, homography, teamFeaturesDir,
                                                           teamEvaluationDir)
    referenceIdentity, detailed = detailedInputs(referenceEvaluationDir, teamState)

    references = selected["references"]
    aligned = alignedHomographies(references, readJsonLines(homographyRoot / "evidence" / "frames.jsonl"))
    geometry = homographyState["courtGeometry"]
    margin = homographyState["configuration"]["courtMarginMeters"]
    frames = frameStatuses(references, aligned, detailed)
    observations, _, _ = measureTrajectories(selected, predictions, aligned, geometry, margin,
                                             protocol["operationalConfidence"])
    for row in observations:
        row.update(labels.get((row["recordId"], row["segmentId"], row["trackId"]), {"teamClass": None, "role": None}),
                   commonGeometry=frames[row["recordId"]]["commonGeometry"])
    annotated = None if detailed is None else referencePositions(references, aligned, detailed, geometry, margin)
    for row in annotated or []:
        row["commonGeometry"] = frames[row["recordId"]]["commonGeometry"]

    matches = sorted({row["matchId"] for row in references})
    courts = {matchId: matchCourt(geometry, matchId) for matchId in matches}
    cell = config["zoneCellMeters"]
    cohorts = ("available",) if annotated is None else ("available", "commonGeometry")
    zones, comparison = [], []
    for cohort in cohorts:
        predictedPoints = groupedPoints(observations, "teamClass", cohort)
        zones += zoneRows("predicted", cohort, predictedPoints, courts, cell)
        if annotated is None:
            continue
        referencePoints = groupedPoints(annotated, "className", cohort)
        zones += zoneRows("reference", cohort, referencePoints, courts, cell)
        comparison += [comparisonRow(cohort, matchId, group, predictedPoints.get((matchId, group), []),
                                     referencePoints.get((matchId, group), []), courts[matchId], cell)
                       for matchId in matches for group in groupNames if group != "unassigned"]
    summary = {"byMatch": {matchId: matchSummary(matchId, frames, observations, annotated, courts[matchId],
                                                 naming.get(matchId)) for matchId in matches},
               "comparison": comparison}

    state = {"schemaVersion": 1, "kind": "courtHeatmaps", "status": "completed", "startedAt": startedAt,
             "purpose": "courtOccupancyHeatmaps", "selection": "sealedValidation", "testEvaluated": False,
             "inputs": {"tracking": tracking, "homography": homography, "teamFeatures": features,
                        "teamEvaluation": team, **({"references": referenceIdentity} if referenceIdentity else {})},
             "configuration": config, "configurationEvidence": configEvidence,
             "method": {"operationalConfidence": protocol["operationalConfidence"], "homographyStatus": "verified",
                        "courtMarginMeters": margin, "bottomBorderTolerancePixels": bottomBorderTolerancePixels,
                        "positionUnit": "athleteFrameObservation", "cohorts": list(cohorts),
                        "markings": geometry["markings"]}}
    with stagedDirectory(outputDir, inputDirs[0], inputDirs[1:]) as stage:
        evidence = stage / "evidence"
        evidence.mkdir()
        state["code"] = snapshotCode(evidence)
        writeCsv(evidence / "positions.csv", observations, positionFields)
        if annotated is not None:
            writeCsv(evidence / "referencePositions.csv", annotated, referenceFields)
            writeCsv(evidence / "comparison.csv", comparison, comparisonFields)
        writeCsv(evidence / "zones.csv", zones, zoneFields)
        writeCsv(evidence / "tracks.csv", trackRows(observations, courts), trackFields)
        writeJson(evidence / "summary.json", summary)
        sealEvaluation(stage, state)
    return state
