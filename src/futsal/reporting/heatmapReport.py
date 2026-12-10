import csv
import math
import os
import shutil
from importlib.metadata import version
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.courtHeatmaps import densityGrid
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.geometry.courtModel import courtPolylines
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchFigures import plotting, saveFigure
from futsal.reporting.researchReport import markdownTable, verifyEvaluation
from futsal.reporting.trackDistanceReport import fillStatuses, homographyText
from futsal.training.trainingRun import fileEvidence, utcNow

figureGroups = ("teamA", "teamB", "all")
cohortTitles = {"commonGeometry": "Frames with verified predicted and reference homographies",
                "available": "Every frame each side can project"}


def readRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return "N/A" if value in (None, "") else f"{100 * float(value):.1f}%"


def metres(value):
    return "N/A" if value in (None, "") else f"{float(value):.2f}"


def validPoints(rows, matchId, cohort, group=None, classKey="teamClass", trackKey=None):
    points = []
    for row in rows:
        if row["matchId"] != matchId or row["positionStatus"] != "valid":
            continue
        if cohort == "commonGeometry" and row["commonGeometry"] != "True":
            continue
        teamClass = row[classKey]
        if group == "teamA" or group == "teamB":
            if not teamClass or f"team{teamClass[-1]}" != group:
                continue
        if trackKey is not None and (row["segmentId"], row["trackId"]) != trackKey:
            continue
        points.append((float(row["courtXMeters"]), float(row["courtYMeters"])))
    return points


def drawHeatmap(axes, points, court, markings, configuration, vmax, title):
    grid = densityGrid(points, court, configuration["displayCellMeters"], configuration["smoothingSigmaMeters"]) \
        if points else None
    axes.set_facecolor("#f2f2f2")
    image = None
    if grid is not None:
        cell = configuration["displayCellMeters"]
        image = axes.imshow(grid, extent=(0, grid.shape[1] * cell, grid.shape[0] * cell, 0), cmap="viridis",
                            vmin=0, vmax=vmax, interpolation="nearest")
    else:
        axes.text(court["length"] / 2, court["width"] / 2, "No valid positions", ha="center", va="center")
    for line in courtPolylines(court, markings):
        axes.plot(line[:, 0], line[:, 1], color="#ffffff" if grid is not None else "#555555", linewidth=0.8)
    axes.set_xlim(0, court["length"])
    axes.set_ylim(court["width"], 0)
    axes.set_aspect("equal")
    axes.set_xticks([0, court["length"] / 2, court["length"]], ["Side A", "Halfway", "Side B"])
    axes.set_yticks([])
    axes.set_title(f"{title} (n={len(points)})", fontsize=9)
    return image


def gridMaximum(panels, configuration, court):
    grids = [densityGrid(points, court, configuration["displayCellMeters"], configuration["smoothingSigmaMeters"])
             for points in panels if points]
    return max((float(grid.max()) for grid in grids), default=1.0)


def drawPanels(directory, name, panels, court, markings, configuration, columns):
    plt = plotting()
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(4.2 * columns, 2.6 * rows), squeeze=False,
                                layout="constrained")
    vmax = gridMaximum([points for _, points in panels], configuration, court)
    image = None
    for target, (title, points) in zip(axes.flat, panels, strict=False):
        drawn = drawHeatmap(target, points, court, markings, configuration, vmax, title)
        image = drawn if drawn is not None else image
    for target in list(axes.flat)[len(panels):]:
        target.set_axis_off()
    if image is not None:
        figure.colorbar(image, ax=axes, shrink=0.8, label=f"Share of positions per "
                        f"{configuration['displayCellMeters']:g} m cell")
    return saveFigure(figure, directory, name)


def matchFigures(root, state, summary, matchId):
    configuration, markings = state["configuration"], state["method"]["markings"]
    court = summary["byMatch"][matchId]["court"]
    positions = readRows(root / "evidence/positions.csv")
    hasReference = "references" in state["inputs"]
    references = readRows(root / "evidence/referencePositions.csv") if hasReference else []
    figures = {}
    for cohort in state["method"]["cohorts"]:
        panels = []
        for group in figureGroups:
            panels.append((f"Predicted {group}", validPoints(positions, matchId, cohort, group)))
            if hasReference:
                panels.append((f"Reference {group}", validPoints(references, matchId, cohort, group, "className")))
        if any(points for _, points in panels):
            figures[cohort] = drawPanels(root / "figures", f"{matchId}{cohort[0].upper()}{cohort[1:]}", panels, court,
                                         markings, configuration, 2 if hasReference else 1)
    tracks = [row for row in readRows(root / "evidence/tracks.csv")
              if row["matchId"] == matchId and int(row["validPositions"]) >= configuration["minTrackPositions"]]
    if tracks:
        panels = [(f"Track {row['trackId']} {row['teamClass'] or 'unassigned'}",
                   validPoints(positions, matchId, "available", trackKey=(row["segmentId"], row["trackId"])))
                  for row in tracks]
        figures["tracks"] = drawPanels(root / "figures", f"{matchId}Tracks", panels, court, markings,
                                       configuration, 4)
    return figures


def coverageTable(summary, fills=()):
    rows = []
    for matchId, match in summary["byMatch"].items():
        frames, predicted, reference = match["frames"], match["predicted"], match["reference"]
        court = match["court"]
        rows.append([matchId, frames["tracking"], frames["predictedHomography"].get("verified", 0),
                     "N/A" if reference is None else frames["referenceHomography"].get("verified", 0),
                     "N/A" if reference is None else frames["commonGeometry"],
                     predicted["positionStatuses"].get("valid", 0), predicted["unassignedValidPositions"],
                     "N/A" if reference is None else reference["positionStatuses"].get("valid", 0),
                     match["teamNamingSource"] or "N/A",
                     f"{court['length']:g} x {court['width']:g} ({court['dimensionSource']})",
                     *(frames["predictedHomography"].get(status, 0) for status in fills)])
    return markdownTable(["Match", "Tracking frames", "Verified predicted homographies",
                          "Verified reference homographies", "Common-geometry frames", "Predicted valid positions",
                          "Without team label", "Reference valid positions", "Team naming", "Court (m)",
                          *(f"Used {status}" for status in fills)], rows)


def comparisonTable(rows, cohort):
    return markdownTable(
        ["Match", "Group", "Predicted n", "Reference n", "Zone TVD", "Centroid distance (m)",
         "Predicted thirds A / middle / B", "Reference thirds A / middle / B", "Thirds mean abs. error"],
        [[row["matchId"], row["group"], row["predictedPositions"], row["referencePositions"],
          percent(row["zoneTotalVariation"]), metres(row["centroidDistanceMeters"]),
          " / ".join(percent(row[f"predicted{name}"]) for name in ("SideA", "Middle", "SideB")),
          " / ".join(percent(row[f"reference{name}"]) for name in ("SideA", "Middle", "SideB")),
          percent(row["thirdsMeanAbsoluteError"])]
         for row in rows if row["cohort"] == cohort])


def heatmapMarkdown(root, state, figures):
    summary = readJson(root / "evidence/summary.json")
    tracking, method, configuration = state["inputs"]["tracking"], state["method"], state["configuration"]
    lines = ["# Court heatmaps", "",
             f"Own validation. Tracker condition `{tracking['conditionId']}`; tracking contract "
             f"`{tracking['contractId']}`, homography contract `{state['inputs']['homography']['contractId']}`, team "
             f"evaluation contract `{state['inputs']['teamEvaluation']['contractId']}`.", "",
             f"Each athlete-frame observation at confidence {method['operationalConfidence']} or more counts once. "
             f"Positions use the bottom centre of the box and {homographyText(method)}; clipped feet and "
             f"positions beyond a {method['courtMarginMeters']} m margin are excluded. Shares are of observations, "
             "not of time. Team A/B names are per match and are not court Side A/B.", "",
             f"Zone metrics use {configuration['zoneCellMeters']:g} m zones. Figures use "
             f"{configuration['displayCellMeters']:g} m cells smoothed with a "
             f"{configuration['smoothingSigmaMeters']:g} m Gaussian and do not enter the metrics.", "",
             "## Coverage by match", "", *coverageTable(summary, fillStatuses(method))]
    if "references" in state["inputs"]:
        lines += ["## Predicted versus reference occupancy", "",
                  "The reference projects the feet of annotated detailed athletes with the reference homography. "
                  "Zone TVD is the total variation distance between zone shares, from 0 (identical) to 100%. "
                  "Small samples inflate it; read it with the counts.", ""]
        for cohort in method["cohorts"]:
            lines += [f"### {cohortTitles[cohort]} (`{cohort}`)", "", *comparisonTable(summary["comparison"], cohort)]
    for matchId, items in figures.items():
        lines += [f"## {matchId}", ""]
        if not items:
            lines += ["No valid positions in this match; no heatmap is drawn.", ""]
        for key, name in items.items():
            title = "Tracker trajectories (not verified identities)" if key == "tracks" else cohortTitles[key]
            lines += [f"![{matchId} {title}](figures/{name})", "", title, ""]
    lines += ["## Evidence", "", "- [Positions](evidence/positions.csv)", "- [Zones](evidence/zones.csv)",
              "- [Tracks](evidence/tracks.csv)", "- [Summary](evidence/summary.json)",
              *(["- [Reference positions](evidence/referencePositions.csv)",
                 "- [Comparison](evidence/comparison.csv)"] if "references" in state["inputs"] else []),
              "- [Evaluation metadata](evaluation.json)", "- [Evidence contract](evaluationContract.json)", "",
              "Tracker trajectories are local to a segment and can switch identity. Segments with pending cut review "
              "may contain unmarked camera cuts. These validation clips are short; the heatmaps describe them, not "
              "complete matches.", ""]
    return "\n".join(lines)


def writeHeatmapReport(root, state, contract, cache):
    if (root / "report.md").exists() or (root / "reportState.json").exists():
        raise ValueError("Report output must be new; regenerate into a separate directory.")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    (root / "figures").mkdir()
    summary = readJson(root / "evidence/summary.json")
    figures = {matchId: matchFigures(root, state, summary, matchId) for matchId in summary["byMatch"]}
    atomicWrite(root / "report.md", heatmapMarkdown(root, state, figures))
    artifacts = [root / "report.md", *sorted((root / "figures").iterdir())]
    writeJson(root / "reportState.json", {"schemaVersion": 1, "status": "completed", "endedAt": utcNow(),
              "purpose": state["purpose"], "selection": state["selection"], "evaluationStatus": state["status"],
              "evaluationContractId": contract["contractId"], "renderingEnvironment": {"matplotlib": version("matplotlib")},
              "artifacts": [fileEvidence(path, root) for path in artifacts]})


def renderHeatmapReport(source, state, contract, outputDir=None):
    if outputDir is None:
        writeHeatmapReport(source, state, contract, source.parent / f".{source.name}PlotCache")
        return source / "report.md"
    inputDirs = [Path(item["directory"]) for item in state["inputs"].values()]
    output = validateResearchOutput(outputDir, [source, *inputDirs])
    with stagedDirectory(output, source, inputDirs) as stage:
        shutil.copytree(source / "evidence", stage / "evidence")
        for name in ("evaluation.json", "evaluationContract.json"):
            shutil.copyfile(source / name, stage / name)
        verifyEvaluation(stage)
        writeHeatmapReport(stage, state, contract, output.parent / f".{output.name}PlotCache")
    return output / "report.md"
