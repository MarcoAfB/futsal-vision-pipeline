import os
import shutil
from importlib.metadata import version
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.courtPositions import readCsv
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.reporting.courtFigures import drawCourt
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchFigures import plotting, saveFigure
from futsal.reporting.researchReport import markdownTable, verifyEvaluation
from futsal.training.trainingRun import fileEvidence, utcNow

cohortTitles = {"commonGeometry": "Frames with verified predicted and reference homographies",
                "available": "Every frame each side can project"}
teamColours = {"A": "#0072B2", "B": "#D55E00"}
timelineMetrics = {"widthMeters": "Width (m)", "depthMeters": "Depth (m)", "centroidXMeters": "Centroid x (m)"}


def metres(value):
    return "N/A" if value is None else f"{value:.2f}"


def spread(values):
    return "N/A" if values is None else f"{values['median']:.2f} ({values['p25']:.2f}-{values['p75']:.2f})"


def timelineCohort(state):
    return "commonGeometry" if "reference" in state["method"]["sources"] else "available"


def timelineFigure(root, frames, state, matchId):
    cohort, sources = timelineCohort(state), state["method"]["sources"]
    rows = [row for row in frames if row["matchId"] == matchId and row["cohort"] == cohort and row["status"] == "shape"]
    plt = plotting()
    figure, axes = plt.subplots(len(timelineMetrics), 1, figsize=(9, 6.5), sharex=True, layout="constrained")
    for axis, (metric, label) in zip(axes, timelineMetrics.items(), strict=True):
        for team, colour in teamColours.items():
            for source in sources:
                points = [(float(row["seconds"]), float(row[metric])) for row in rows
                          if row["team"] == team and row["source"] == source]
                if points:
                    axis.scatter(*zip(*points, strict=True), s=10, label=f"{source.capitalize()} team {team}",
                                 facecolors=colour if source == "predicted" else "none", edgecolors=colour)
        axis.set_ylabel(label)
    axes[-1].set_xlabel("Video time (s)")
    axes[0].set_title(f"{matchId}: visible team shape per frame ({cohort})", fontsize=9)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside upper right", ncols=2, fontsize=8)
    return saveFigure(figure, root / "figures", f"{matchId}Shape")


def meanPositionFigure(root, tracks, summary, state, matchId):
    court = summary["byMatch"][matchId]["court"]
    plt = plotting()
    figure, axis = plt.subplots(figsize=(8, 4.4), layout="constrained")
    drawCourt(axis, court, state["method"]["markings"])
    for row in tracks:
        team = row["teamClass"][-1] if row["teamClass"] else None
        x, y = float(row["centroidXMeters"]), float(row["centroidYMeters"])
        axis.scatter(x, y, s=8 + int(row["validPositions"]) / 2, color=teamColours.get(team, "#999999"), alpha=0.7,
                     marker="s" if row["teamClass"] and row["teamClass"].startswith("goalkeeper") else "o")
        axis.annotate(row["trackId"], (x, y), fontsize=6, ha="center", va="center", color="white")
    for team, colour in teamColours.items():
        centroid = summary["byMatch"][matchId]["sources"]["predicted"]["available"][team]
        if centroid["centroidXMeters"] is not None:
            axis.scatter(centroid["centroidXMeters"]["mean"], centroid["centroidYMeters"]["mean"], s=140, marker="X",
                         color=colour, edgecolors="black", label=f"Team {team} mean frame centroid")
    axis.set_title(f"{matchId}: mean position of each trajectory (not a verified player identity)", fontsize=9)
    if axis.get_legend_handles_labels()[0]:
        axis.legend(loc="upper right", fontsize=7)
    return saveFigure(figure, root / "figures", f"{matchId}MeanPositions")


def shapeTable(summary, sources, cohort):
    rows = []
    for matchId, match in summary["byMatch"].items():
        for team in ("A", "B"):
            for source in sources:
                values = match["sources"][source][cohort][team]
                rows.append([matchId, team, source, values["framesWithPlayers"], values["shapeFrames"],
                             spread(values["centroidXMeters"]), spread(values["centroidYMeters"]),
                             spread(values["ownGoalDistanceMeters"]), spread(values["widthMeters"]),
                             spread(values["depthMeters"])])
    return markdownTable(["Match", "Team", "Source", "Frames with players", "Shape frames", "Centroid x",
                          "Centroid y", "Own goal distance", "Width", "Depth"], rows)


def comparisonTable(summary, cohort):
    rows = []
    for matchId, match in summary["byMatch"].items():
        for team in ("A", "B"):
            values = match["comparison"][cohort][team]
            centroid = values["centroidErrorMeters"]
            rows.append([matchId, team, values["pairedFrames"], values["referenceOnlyFrames"],
                         values["predictedOnlyFrames"], "N/A" if centroid is None else metres(centroid["median"]),
                         f"{metres(values['widthMeanAbsoluteErrorMeters'])} / {metres(values['widthMeanErrorMeters'])}",
                         f"{metres(values['depthMeanAbsoluteErrorMeters'])} / {metres(values['depthMeanErrorMeters'])}"])
    return markdownTable(["Match", "Team", "Paired frames", "Reference only", "Predicted only",
                          "Median centroid error (m)", "Width MAE / bias (m)", "Depth MAE / bias (m)"], rows)


def shapeMarkdown(state, summary, figures):
    method, configuration, sources = state["method"], state["configuration"], state["method"]["sources"]
    goalkeepers = "including" if configuration["includeGoalkeepers"] else "excluding"
    lines = ["# Team shape", "",
             f"Own validation. Court heatmap contract `{state['inputs']['heatmaps']['contractId']}`; tracking "
             f"contract `{method['heatmapInputs']['tracking']}`, team evaluation contract "
             f"`{method['heatmapInputs']['teamEvaluation']}`.", "",
             f"Per frame and team, the visible court positions {goalkeepers} goalkeepers give the centroid, the width "
             "across the court and the depth along it (maximum minus minimum). A frame needs "
             f"{configuration['minPlayers']} positions; others are `insufficientPlayers`. The camera shows part of "
             "the court, so this is the shape of the visible players, not of the whole team. The own goal distance "
             "assumes that team A defends Side A in the clip; with team naming `none` it is arbitrary. Values are "
             f"median (p25-p75) over shape frames; seconds assume {configuration['framesPerSecond']:g} frames per "
             "second.", "",
             "## Coverage", "",
             *markdownTable(["Match", "Team naming", "Trajectories with a mean position"],
                            [[matchId, match["teamNamingSource"] or "N/A", match["meanPositionTracks"]]
                             for matchId, match in summary["byMatch"].items()])]
    for cohort in method["cohorts"]:
        lines += [f"## {cohortTitles[cohort]} (`{cohort}`)", "", *shapeTable(summary, sources, cohort)]
        if "reference" in sources:
            lines += ["### Predicted versus reference", "",
                      "Paired frames have a shape in both sources for the same team. Bias is predicted minus "
                      "reference.", "", *comparisonTable(summary, cohort)]
    for matchId, items in figures.items():
        lines += [f"## {matchId} figures", ""]
        for name in items:
            lines += [f"![{matchId}](figures/{name})", ""]
    lines += ["## Evidence", "", "- [Frames](evidence/frames.csv)", "- [Mean positions](evidence/meanPositions.csv)",
              "- [Summary](evidence/summary.json)",
              *(["- [Comparison](evidence/comparison.csv)"] if "reference" in sources else []),
              "- [Evaluation metadata](evaluation.json)", "- [Evidence contract](evaluationContract.json)", "",
              f"Mean positions are trajectory centroids with at least {method['minTrackPositions']} valid positions. "
              "A trajectory is local to a segment and can switch identity. These validation clips are short and "
              "their camera cuts are pending review.", ""]
    return "\n".join(lines)


def writeShapeReport(root, state, contract, cache):
    if (root / "report.md").exists() or (root / "reportState.json").exists():
        raise ValueError("Report output must be new; regenerate into a separate directory.")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    (root / "figures").mkdir()
    summary = readJson(root / "evidence/summary.json")
    frames, tracks = readCsv(root / "evidence/frames.csv"), readCsv(root / "evidence/meanPositions.csv")
    figures = {}
    for matchId in summary["byMatch"]:
        names = []
        if any(row["matchId"] == matchId and row["cohort"] == timelineCohort(state) and row["status"] == "shape"
               for row in frames):
            names.append(timelineFigure(root, frames, state, matchId))
        matchTracks = [row for row in tracks if row["matchId"] == matchId]
        if matchTracks:
            names.append(meanPositionFigure(root, matchTracks, summary, state, matchId))
        figures[matchId] = names
    atomicWrite(root / "report.md", shapeMarkdown(state, summary, figures))
    artifacts = [root / "report.md", *sorted((root / "figures").iterdir())]
    writeJson(root / "reportState.json", {"schemaVersion": 1, "status": "completed", "endedAt": utcNow(),
              "purpose": state["purpose"], "selection": state["selection"], "evaluationStatus": state["status"],
              "evaluationContractId": contract["contractId"], "renderingEnvironment": {"matplotlib": version("matplotlib")},
              "artifacts": [fileEvidence(path, root) for path in artifacts]})


def renderTeamShapeReport(source, state, contract, outputDir=None):
    if outputDir is None:
        writeShapeReport(source, state, contract, source.parent / f".{source.name}PlotCache")
        return source / "report.md"
    inputDirs = [Path(item["directory"]) for item in state["inputs"].values()]
    output = validateResearchOutput(outputDir, [source, *inputDirs])
    with stagedDirectory(output, source, inputDirs) as stage:
        shutil.copytree(source / "evidence", stage / "evidence")
        for name in ("evaluation.json", "evaluationContract.json"):
            shutil.copyfile(source / name, stage / name)
        verifyEvaluation(stage)
        writeShapeReport(stage, state, contract, output.parent / f".{output.name}PlotCache")
    return output / "report.md"
