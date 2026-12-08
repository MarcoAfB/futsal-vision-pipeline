import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from futsal.datasets.datasetFiles import stagedDirectory, writeJson
from futsal.evaluation.courtPositions import (
    cohortRows,
    heatmapInputs,
    readCsv,
    sealedCourtPositions,
)
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.teamShape import distribution, frameShape, loadShapeConfig, shapeMetrics
from futsal.reporting.researchReport import writeCsv
from futsal.training.trainingRun import snapshotCode, utcNow

frameFields = ("source", "cohort", "matchId", "sourceId", "recordId", "frameIndex", "seconds", "team", "players",
               "status", *shapeMetrics)
pairFields = ("cohort", "matchId", "recordId", "frameIndex", "team", "predictedPlayers", "referencePlayers",
              "centroidErrorMeters", "widthErrorMeters", "depthErrorMeters")
meanPositionFields = ("matchId", "segmentId", "trackId", "teamClass", "validPositions", "centroidXMeters",
                      "centroidYMeters", "dispersionMeters")
teams = ("A", "B")


def shapeRows(source, cohort, rows, courts, config):
    frames = defaultdict(list)
    for row in rows:
        teamClass = row["teamClass"]
        if teamClass and (config["includeGoalkeepers"] or not teamClass.startswith("goalkeeper")):
            frames[row["matchId"], row["recordId"], teamClass[-1]].append(row)
    result = []
    for (matchId, recordId, team), items in sorted(frames.items(), key=lambda item: (
            item[0][0], item[1][0]["sourceId"], item[1][0]["frameIndex"], item[0][2])):
        enough = len(items) >= config["minPlayers"]
        shape = frameShape([row["point"] for row in items], team, courts[matchId]["length"]) if enough else {}
        result.append({"source": source, "cohort": cohort, "matchId": matchId, "sourceId": items[0]["sourceId"],
                       "recordId": recordId, "frameIndex": items[0]["frameIndex"],
                       "seconds": items[0]["frameIndex"] / config["framesPerSecond"], "team": team,
                       "players": len(items), "status": "shape" if enough else "insufficientPlayers",
                       **{metric: shape.get(metric) for metric in shapeMetrics}})
    return result


def framePairs(cohort, predicted, reference):
    keyed = {(row["recordId"], row["team"]): row for row in reference if row["status"] == "shape"}
    pairs = []
    for row in predicted:
        other = keyed.get((row["recordId"], row["team"]))
        if row["status"] != "shape" or other is None:
            continue
        pairs.append({"cohort": cohort, "matchId": row["matchId"], "recordId": row["recordId"],
                      "frameIndex": row["frameIndex"], "team": row["team"], "predictedPlayers": row["players"],
                      "referencePlayers": other["players"],
                      "centroidErrorMeters": math.dist((row["centroidXMeters"], row["centroidYMeters"]),
                                                       (other["centroidXMeters"], other["centroidYMeters"])),
                      "widthErrorMeters": row["widthMeters"] - other["widthMeters"],
                      "depthErrorMeters": row["depthMeters"] - other["depthMeters"]})
    return pairs


def sourceSummary(rows):
    shapes = [row for row in rows if row["status"] == "shape"]
    return {"framesWithPlayers": len(rows), "shapeFrames": len(shapes),
            "playersPerFrame": dict(sorted(Counter(row["players"] for row in rows).items())),
            **{metric: distribution([row[metric] for row in shapes]) for metric in shapeMetrics}}


def meanOf(values):
    return float(np.mean(values)) if values else None


def shapeFrames(rows):
    return {row["recordId"] for row in rows if row["status"] == "shape"}


def pairSummary(pairs, predicted, reference):
    paired = {row["recordId"] for row in pairs}
    widths, depths = [row["widthErrorMeters"] for row in pairs], [row["depthErrorMeters"] for row in pairs]
    return {"pairedFrames": len(pairs), "referenceOnlyFrames": len(shapeFrames(reference) - paired),
            "predictedOnlyFrames": len(shapeFrames(predicted) - paired),
            "centroidErrorMeters": distribution([row["centroidErrorMeters"] for row in pairs]),
            "widthMeanAbsoluteErrorMeters": meanOf([abs(value) for value in widths]),
            "widthMeanErrorMeters": meanOf(widths),
            "depthMeanAbsoluteErrorMeters": meanOf([abs(value) for value in depths]),
            "depthMeanErrorMeters": meanOf(depths)}


def matchSummary(matchId, frames, pairs, cohorts, sources):
    def select(rows, cohort, team, source=None):
        return [row for row in rows if row["matchId"] == matchId and row["cohort"] == cohort
                and row["team"] == team and (source is None or row["source"] == source)]

    summary = {"sources": {source: {cohort: {team: sourceSummary(select(frames, cohort, team, source))
                                             for team in teams} for cohort in cohorts} for source in sources}}
    if "reference" in sources:
        summary["comparison"] = {cohort: {team: pairSummary(select(pairs, cohort, team),
                                                            select(frames, cohort, team, "predicted"),
                                                            select(frames, cohort, team, "reference"))
                                          for team in teams} for cohort in cohorts}
    return summary


def meanPositions(root, minimum):
    return [row for row in readCsv(root / "evidence" / "tracks.csv")
            if int(row["validPositions"]) >= minimum and row["centroidXMeters"]]


def measureTeamShape(heatmapEvaluationDir, outputDir, configPath):
    startedAt = utcNow()
    inputDir = Path(heatmapEvaluationDir).resolve()
    outputDir = validateResearchOutput(outputDir, [inputDir], [Path(configPath)])
    config, configEvidence = loadShapeConfig(configPath)
    root, heatmapState, heatmaps, heatmapSummary, predicted, references = sealedCourtPositions(inputDir)
    cohorts = heatmapState["method"]["cohorts"]
    courts = {matchId: match["court"] for matchId, match in heatmapSummary["byMatch"].items()}
    sources = ["predicted"] if references is None else ["predicted", "reference"]

    frames, pairs = [], []
    for cohort in cohorts:
        predictedRows = shapeRows("predicted", cohort, cohortRows(predicted, cohort), courts, config)
        frames += predictedRows
        if references is not None:
            referenceRows = shapeRows("reference", cohort, cohortRows(references, cohort), courts, config)
            frames += referenceRows
            pairs += framePairs(cohort, predictedRows, referenceRows)
    minimum = heatmapState["configuration"]["minTrackPositions"]
    tracks = meanPositions(root, minimum)
    summary = {"byMatch": {matchId: {"court": courts[matchId],
                                     "teamNamingSource": heatmapSummary["byMatch"][matchId]["teamNamingSource"],
                                     "meanPositionTracks": sum(row["matchId"] == matchId for row in tracks),
                                     **matchSummary(matchId, frames, pairs, cohorts, sources)}
                           for matchId in sorted(courts)}}

    state = {"schemaVersion": 1, "kind": "teamShape", "status": "completed", "startedAt": startedAt,
             "purpose": "teamShape", "selection": "sealedValidation", "testEvaluated": False,
             "inputs": {"heatmaps": heatmaps}, "configuration": config, "configurationEvidence": configEvidence,
             "method": {"heatmapInputs": heatmapInputs(heatmapState), "markings": heatmapState["method"]["markings"],
                        "cohorts": cohorts, "sources": sources, "minTrackPositions": minimum,
                        "teamConvention": "teamADefendsSideA", "players": "visibleTeamPositions"}}
    with stagedDirectory(outputDir, root) as stage:
        evidence = stage / "evidence"
        evidence.mkdir()
        state["code"] = snapshotCode(evidence)
        writeCsv(evidence / "frames.csv", frames, frameFields)
        if references is not None:
            writeCsv(evidence / "comparison.csv", pairs, pairFields)
        writeCsv(evidence / "meanPositions.csv", tracks, meanPositionFields)
        writeJson(evidence / "summary.json", summary)
        sealEvaluation(stage, state)
    return state
