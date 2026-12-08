from collections import defaultdict
from pathlib import Path

from futsal.datasets.datasetFiles import stagedDirectory, writeJson
from futsal.evaluation.courtHeatmaps import totalVariation
from futsal.evaluation.courtPositions import cohortRows, heatmapInputs, sealedCourtPositions
from futsal.evaluation.courtZones import (
    courtZones,
    familyShares,
    teamFamilies,
    teamZones,
    zoneFamilies,
)
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.heatmapRun import groupNames, groupsOf
from futsal.reporting.researchReport import writeCsv
from futsal.training.trainingRun import snapshotCode, utcNow

occupancyFields = ("source", "cohort", "matchId", "group", "family", "zone", "count", "share")
comparisonFields = ("cohort", "matchId", "group", "family", "predictedPositions", "referencePositions",
                    "totalVariation", "maxAbsoluteShareError")


def groupZones(rows, courts, markings):
    """Zone names per (match, group, family) for one source and cohort."""
    grouped = defaultdict(list)
    for row in rows:
        zones = courtZones(row["point"], courts[row["matchId"]], markings)
        for group in groupsOf(row["teamClass"]):
            named = zones if group in ("all", "unassigned") else {**zones, **teamZones(zones, row["teamClass"][-1])}
            for family, zone in named.items():
                grouped[row["matchId"], group, family].append(zone)
    return grouped


def occupancyRows(source, cohort, grouped):
    rows = []
    for (matchId, group, family), names in sorted(
            grouped.items(), key=lambda item: (item[0][0], groupNames.index(item[0][1]), list(zoneFamilies).index(item[0][2]))):
        counts, fractions = familyShares(names, family)
        rows += [{"source": source, "cohort": cohort, "matchId": matchId, "group": group, "family": family,
                  "zone": zone, "count": count, "share": fraction}
                 for zone, count, fraction in zip(zoneFamilies[family], counts, fractions, strict=True)]
    return rows


def comparisonRows(cohort, predicted, reference, matches):
    rows = []
    for matchId in matches:
        for group in groupNames[:-1]:
            for family in zoneFamilies:
                if group == "all" and family in teamFamilies:
                    continue
                first, second = predicted.get((matchId, group, family), []), reference.get((matchId, group, family), [])
                firstShares, secondShares = familyShares(first, family)[1], familyShares(second, family)[1]
                both = firstShares is not None and secondShares is not None
                rows.append({"cohort": cohort, "matchId": matchId, "group": group, "family": family,
                             "predictedPositions": len(first), "referencePositions": len(second),
                             "totalVariation": totalVariation(firstShares, secondShares),
                             "maxAbsoluteShareError": max(abs(a - b) for a, b in zip(firstShares, secondShares,
                                                                                     strict=True)) if both else None})
    return rows


def measureCourtZones(heatmapEvaluationDir, outputDir):
    startedAt = utcNow()
    inputDir = Path(heatmapEvaluationDir).resolve()
    outputDir = validateResearchOutput(outputDir, [inputDir])
    root, heatmapState, heatmaps, heatmapSummary, predicted, references = sealedCourtPositions(inputDir)
    markings, cohorts = heatmapState["method"]["markings"], heatmapState["method"]["cohorts"]
    courts = {matchId: match["court"] for matchId, match in heatmapSummary["byMatch"].items()}
    matches = sorted(courts)

    occupancy, comparison, positions = [], [], defaultdict(dict)
    for cohort in cohorts:
        sources = {"predicted": cohortRows(predicted, cohort)}
        if references is not None:
            sources["reference"] = cohortRows(references, cohort)
        grouped = {}
        for source, rows in sources.items():
            grouped[source] = groupZones(rows, courts, markings)
            occupancy += occupancyRows(source, cohort, grouped[source])
            for matchId in matches:
                positions[matchId].setdefault(source, {})[cohort] = sum(row["matchId"] == matchId for row in rows)
        if references is not None:
            comparison += comparisonRows(cohort, grouped["predicted"], grouped["reference"], matches)
    summary = {"byMatch": {matchId: {"court": courts[matchId],
                                     "teamNamingSource": heatmapSummary["byMatch"][matchId]["teamNamingSource"],
                                     "validPositions": positions[matchId]} for matchId in matches},
               "comparison": comparison}

    state = {"schemaVersion": 1, "kind": "courtZones", "status": "completed", "startedAt": startedAt,
             "purpose": "courtZoneOccupancy", "selection": "sealedValidation", "testEvaluated": False,
             "inputs": {"heatmaps": heatmaps},
             "method": {"heatmapInputs": heatmapInputs(heatmapState), "markings": markings, "cohorts": cohorts,
                        "sources": ["predicted"] if references is None else ["predicted", "reference"],
                        "positionUnit": "athleteFrameObservation", "zoneFamilies": zoneFamilies,
                        "teamConvention": "teamADefendsSideA", "penaltyArea": "penaltyDistanceFromGoalBetweenPosts"}}
    with stagedDirectory(outputDir, root) as stage:
        evidence = stage / "evidence"
        evidence.mkdir()
        state["code"] = snapshotCode(evidence)
        writeCsv(evidence / "occupancy.csv", occupancy, occupancyFields)
        if references is not None:
            writeCsv(evidence / "comparison.csv", comparison, comparisonFields)
        writeJson(evidence / "summary.json", summary)
        sealEvaluation(stage, state)
    return state
