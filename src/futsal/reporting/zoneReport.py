import os
import shutil
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.courtHeatmaps import thirdNames
from futsal.evaluation.courtPositions import readCsv
from futsal.evaluation.courtZones import corridorNames, zoneFamilies
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.reporting.courtFigures import drawCourt
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchFigures import plotting, saveFigure
from futsal.reporting.researchReport import markdownTable, verifyEvaluation
from futsal.training.trainingRun import fileEvidence, utcNow

cohortTitles = {"commonGeometry": "Frames with verified predicted and reference homographies",
                "available": "Every frame each side can project"}
tableGroups = ("teamA", "teamB", "all")


def percent(value):
    return "N/A" if value in (None, "") else f"{100 * float(value):.1f}%"


def occupancyShares(root):
    shares = defaultdict(dict)
    for row in readCsv(root / "evidence/occupancy.csv"):
        key = (row["source"], row["cohort"], row["matchId"], row["group"], row["family"])
        shares[key][row["zone"]] = (int(row["count"]), float(row["share"]))
    return shares


def familyCells(shares, key, zones):
    values = shares.get(key)
    if values is None:
        return ["N/A"] * len(zones), 0
    return [percent(values[zone][1]) for zone in zones], sum(count for count, _ in values.values())


def drawGrid(axes, shares, key, court, markings, title):
    values = shares.get(key)
    if values is None:
        axes.text(court["length"] / 2, court["width"] / 2, "No valid positions", ha="center", va="center")
    else:
        grid = np.array([[values[f"{third}-{corridor}"][1] for third in thirdNames] for corridor in corridorNames])
        axes.imshow(grid, extent=(0, court["length"], court["width"], 0), cmap="Blues", vmin=0, vmax=0.5,
                    interpolation="nearest")
        for row, corridor in enumerate(corridorNames):
            for column, third in enumerate(thirdNames):
                share = values[f"{third}-{corridor}"][1]
                axes.text((column + 0.5) * court["length"] / 3, (row + 0.5) * court["width"] / 3, f"{share:.0%}",
                          ha="center", va="center", fontsize=8, color="white" if share > 0.3 else "black")
    drawCourt(axes, court, markings, "#888888")
    count = 0 if values is None else sum(item[0] for item in values.values())
    axes.set_title(f"{title} (n={count})", fontsize=9)


def gridFigure(root, shares, state, matchId, court, cohort):
    sources = state["method"]["sources"]
    plt = plotting()
    figure, axes = plt.subplots(2, len(sources), figsize=(4.2 * len(sources), 5.2), squeeze=False,
                                layout="constrained")
    for row, group in enumerate(("teamA", "teamB")):
        for column, source in enumerate(sources):
            drawGrid(axes[row][column], shares, (source, cohort, matchId, group, "grid"), court,
                     state["method"]["markings"], f"{source.capitalize()} {group}")
    return saveFigure(figure, root / "figures", f"{matchId}{cohort[0].upper()}{cohort[1:]}Zones")


def coverageTable(summary, sources, cohorts):
    headers = ["Match", "Team naming", *(f"{source.capitalize()} {cohort}" for source in sources for cohort in cohorts)]
    return markdownTable(headers, [[matchId, match["teamNamingSource"] or "N/A",
                                    *(match["validPositions"].get(source, {}).get(cohort, 0)
                                      for source in sources for cohort in cohorts)]
                                   for matchId, match in summary["byMatch"].items()])


def teamTable(shares, summary, sources, cohort):
    rows = []
    for matchId in summary["byMatch"]:
        for group in ("teamA", "teamB"):
            for source in sources:
                thirds, count = familyCells(shares, (source, cohort, matchId, group, "teamThird"),
                                            zoneFamilies["teamThird"])
                areas, _ = familyCells(shares, (source, cohort, matchId, group, "teamPenaltyArea"), ("own", "opponent"))
                rows.append([matchId, group, source, count, *thirds, *areas])
    return markdownTable(["Match", "Team", "Source", "Positions", "Defensive third", "Middle third", "Attacking third",
                          "Own penalty area", "Opponent penalty area"], rows)


def corridorTable(shares, summary, sources, cohort):
    rows = []
    for matchId in summary["byMatch"]:
        for group in tableGroups:
            for source in sources:
                cells, count = familyCells(shares, (source, cohort, matchId, group, "corridor"), corridorNames)
                rows.append([matchId, group, source, count, *cells])
    return markdownTable(["Match", "Group", "Source", "Positions", "Upper", "Central", "Lower"], rows)


def comparisonTable(summary, cohort):
    return markdownTable(["Match", "Group", "Family", "Predicted n", "Reference n", "TVD", "Max zone error"], [
        [row["matchId"], row["group"], row["family"], row["predictedPositions"], row["referencePositions"],
         percent(row["totalVariation"]), percent(row["maxAbsoluteShareError"])]
        for row in summary["comparison"] if row["cohort"] == cohort and row["group"] in tableGroups])


def zoneMarkdown(state, summary, shares, figures):
    method, sources = state["method"], state["method"]["sources"]
    lines = ["# Court zone occupancy", "",
             f"Own validation. Court heatmap contract `{state['inputs']['heatmaps']['contractId']}`; tracking "
             f"contract `{method['heatmapInputs']['tracking']}`, team evaluation contract "
             f"`{method['heatmapInputs']['teamEvaluation']}`.", "",
             "Each athlete-frame position of the heatmap archive counts once, so shares describe observations, not "
             "time, and favour the part of the court the camera shows. Thirds split the court length and corridors "
             "its width into equal parts; the upper corridor is the touchline far from the camera. A penalty area "
             f"holds positions within {method['markings']['penaltyDistance']:g} m of the goal between its posts. "
             "Positions in the margin count in the edge zone.", "",
             "Team-relative zones assume that team A defends Side A in the clip, the convention of the team "
             "assignment. Where the team naming is `none`, predicted team names, and therefore their defensive and "
             "attacking zones, are arbitrary.", "",
             "## Coverage", "", *coverageTable(summary, sources, method["cohorts"])]
    for cohort in method["cohorts"]:
        lines += [f"## {cohortTitles[cohort]} (`{cohort}`)", "", "### Thirds and penalty areas by team", "",
                  *teamTable(shares, summary, sources, cohort), "### Corridors", "",
                  *corridorTable(shares, summary, sources, cohort)]
        if "reference" in sources:
            lines += ["### Predicted versus reference", "",
                      "TVD is the total variation distance between the zone shares of a family, from 0 (identical) to "
                      "100%. Small samples inflate it; read it with the counts.", "",
                      *comparisonTable(summary, cohort)]
        for matchId, name in figures.get(cohort, {}).items():
            lines += [f"![{matchId} zones, {cohort}](figures/{name})", "",
                      f"{matchId}: share of team positions in each third and corridor.", ""]
    lines += ["## Evidence", "", "- [Occupancy](evidence/occupancy.csv)", "- [Summary](evidence/summary.json)",
              *(["- [Comparison](evidence/comparison.csv)"] if "reference" in sources else []),
              "- [Evaluation metadata](evaluation.json)", "- [Evidence contract](evaluationContract.json)", "",
              "These validation clips are short and their camera cuts are pending review. Goalkeeper groups inherit "
              "the low goalkeeper recall of the team assignment, and court dimensions are nominal unless measured.", ""]
    return "\n".join(lines)


def writeZoneReport(root, state, contract, cache):
    if (root / "report.md").exists() or (root / "reportState.json").exists():
        raise ValueError("Report output must be new; regenerate into a separate directory.")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    (root / "figures").mkdir()
    summary, shares = readJson(root / "evidence/summary.json"), occupancyShares(root)
    figures = {cohort: {matchId: gridFigure(root, shares, state, matchId, match["court"], cohort)
                        for matchId, match in summary["byMatch"].items()
                        if any(match["validPositions"].get(source, {}).get(cohort)
                               for source in state["method"]["sources"])}
               for cohort in state["method"]["cohorts"]}
    atomicWrite(root / "report.md", zoneMarkdown(state, summary, shares, figures))
    artifacts = [root / "report.md", *sorted((root / "figures").iterdir())]
    writeJson(root / "reportState.json", {"schemaVersion": 1, "status": "completed", "endedAt": utcNow(),
              "purpose": state["purpose"], "selection": state["selection"], "evaluationStatus": state["status"],
              "evaluationContractId": contract["contractId"], "renderingEnvironment": {"matplotlib": version("matplotlib")},
              "artifacts": [fileEvidence(path, root) for path in artifacts]})


def renderZoneReport(source, state, contract, outputDir=None):
    if outputDir is None:
        writeZoneReport(source, state, contract, source.parent / f".{source.name}PlotCache")
        return source / "report.md"
    inputDirs = [Path(item["directory"]) for item in state["inputs"].values()]
    output = validateResearchOutput(outputDir, [source, *inputDirs])
    with stagedDirectory(output, source, inputDirs) as stage:
        shutil.copytree(source / "evidence", stage / "evidence")
        for name in ("evaluation.json", "evaluationContract.json"):
            shutil.copyfile(source / name, stage / name)
        verifyEvaluation(stage)
        writeZoneReport(stage, state, contract, output.parent / f".{output.name}PlotCache")
    return output / "report.md"
