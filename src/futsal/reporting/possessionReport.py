import csv
import os
import shutil
from importlib.metadata import version
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchFigures import plotting, saveFigure
from futsal.reporting.researchReport import markdownTable, verifyEvaluation
from futsal.training.trainingRun import fileEvidence, utcNow

sourceTitles = {"predicted": "Predicted", "reference": "Reference",
                "predictedBallReferenceAthletes": "Predicted ball, reference athletes",
                "referenceBallPredictedAthletes": "Reference ball, predicted athletes"}
teamColours = {"teamA": "#0072B2", "teamB": "#D55E00"}


def readRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return "N/A" if value is None else f"{100 * value:.1f}%"


def shareAxis(axis, match, sources):
    for row, source in enumerate(sources):
        share = match["sources"][source]["smoothed"]["teamAShare"]
        if share is None:
            axis.text(0.5, row, "No team possession", ha="center", va="center", fontsize=8)
            continue
        axis.barh(row, share, color=teamColours["teamA"])
        axis.barh(row, 1 - share, left=share, color=teamColours["teamB"])
        axis.text(0.01, row, f"A {share:.0%}", va="center", color="white", fontsize=8)
    axis.set_yticks(range(len(sources)), [sourceTitles[source] for source in sources])
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.set_xlabel("Team A share of smoothed team possession frames")


def timelineAxis(axis, frames, spells, block, lanes):
    rows = [row for row in frames if row["blockIndex"] == block]
    start, end = float(rows[0]["seconds"]), float(rows[-1]["seconds"])
    for lane, source in enumerate(lanes):
        for team, colour in teamColours.items():
            bars = [(float(spell["startSeconds"]), float(spell["seconds"])) for spell in spells
                    if spell["blockIndex"] == block and spell["source"] == source and spell["team"] == team]
            axis.broken_barh(bars, (lane - 0.4, 0.8), facecolors=colour)
    axis.set_yticks(range(len(lanes)), [sourceTitles[source] for source in lanes])
    axis.invert_yaxis()
    axis.set_xlim(start, max(end, start + 1 / 30))
    axis.set_xlabel("Video time (s)")
    axis.set_title(f"{rows[0]['segmentId']}, frames {rows[0]['frameIndex']}-{rows[-1]['frameIndex']}", fontsize=9)


def possessionFigure(root, matchId, match, sources):
    from matplotlib.patches import Patch

    frames = [row for row in readRows(root / "evidence/frames.csv") if row["matchId"] == matchId]
    spells = [row for row in readRows(root / "evidence/spells.csv") if row["matchId"] == matchId]
    blocks = list(dict.fromkeys(row["blockIndex"] for row in frames))
    lanes = [source for source in ("predicted", "reference") if source in sources]
    plt = plotting()
    figure, axes = plt.subplots(1 + len(blocks), 1, figsize=(9, 1 + 0.45 * len(sources) + 1.3 * len(blocks)),
                                squeeze=False, layout="constrained")
    shareAxis(axes[0][0], match, sources)
    for axis, block in zip(axes[1:, 0], blocks, strict=True):
        timelineAxis(axis, frames, spells, block, lanes)
    figure.legend(handles=[Patch(color=colour, label=f"Team {team[-1]}") for team, colour in teamColours.items()],
                  loc="outside upper right", ncols=2, fontsize=8)
    return saveFigure(figure, root / "figures", f"{matchId}Possession")


def ballSource(ball):
    if ball.get("conditionId"):
        return f"tracking condition `{ball['conditionId']}` (contract `{ball['contractId']}`)"
    return f"detections of `{ball['trainingRunId']}` stage `{ball['taskId']}` (contract `{ball['contractId']}`)"


def stateText(states):
    return ", ".join(f"{name} {count}" for name, count in sorted(states.items()))


def possessionMarkdown(state, summary, figures):
    configuration, method = state["configuration"], state["method"]
    sources = method["sources"]
    lines = ["# Team ball possession", "",
             f"Own validation. Player tracker condition `{state['inputs']['tracking']['conditionId']}`, ball "
             f"source {ballSource(state['inputs']['ball'])}, team evaluation contract "
             f"`{state['inputs']['teamEvaluation']['contractId']}`.", "",
             "Possession is decided in the image. The nearest athlete whose foot lies within "
             f"{configuration['maxRelativeDistance']:g} box heights of the ball centre controls the ball; a rival "
             f"within {configuration['contestedRatio']:g} times that distance makes the frame contested. Players "
             f"use confidence {method['playerConfidence']} and the ball {method['ballConfidence']}.", "",
             f"The timeline needs {configuration['switchFrames']} consecutive frames to start or change possession "
             f"and keeps the current team through up to {configuration['holdFrames']} frames without a team state. "
             f"Seconds assume {configuration['framesPerSecond']:g} frames per second. Shares count frames; team A/B "
             "names are per match and are not court Side A/B.", "",
             "## Frames", ""]
    lines += markdownTable(["Match", "Frames", "Team naming"], [
        [matchId, match["frames"], match["teamNamingSource"] or "N/A"] for matchId, match in summary["byMatch"].items()])
    if summary["excludedFrames"]:
        lines += [f"Excluded frames: {stateText(summary['excludedFrames'])}.", ""]
    lines += ["## Team A share", ""]
    lines += markdownTable(["Match", "Source", "Raw", "Smoothed", "Spells", "Switches", "Raw frame states"], [
        [matchId, sourceTitles[source], percent(values["raw"]["teamAShare"]), percent(values["smoothed"]["teamAShare"]),
         values["spells"], values["switches"], stateText(values["rawStates"])]
        for matchId, match in summary["byMatch"].items() for source, values in match["sources"].items()])
    if "reference" in sources:
        lines += ["## Comparison with the annotated reference", "",
                  "The reference applies the same rule to the annotated ball and athletes, so it measures how model "
                  "errors propagate, not whether the rule matches human judgement. Hybrid sources replace either the "
                  "ball or the athletes by their annotations. The swapped error exchanges A and B as a naming "
                  "diagnostic only.", ""]
        lines += markdownTable(["Match", "Source", "Team A share error", "Swapped (diagnostic)",
                                "Smoothed agreement", "Switches / reference"], [
            [matchId, sourceTitles[source], percent(values["teamAShareError"]),
             percent(values["swappedTeamAShareError"]), percent(values["smoothedAgreement"]),
             f"{values['switches']} / {values['referenceSwitches']}"]
            for matchId, match in summary["byMatch"].items() for source, values in match["comparison"].items()])
        for matchId, match in summary["byMatch"].items():
            confusion = match["comparison"]["predicted"]["rawConfusion"]
            lines += [f"### {matchId}: raw predicted states (rows) against reference states (columns)", ""]
            lines += markdownTable(["Predicted", *confusion["labels"]],
                                   [[label, *row] for label, row in zip(confusion["labels"], confusion["matrix"],
                                                                        strict=True)])
    for matchId, name in figures.items():
        lines += [f"## {matchId} timeline", "", f"![{matchId} possession](figures/{name})", ""]
    lines += ["## Evidence", "", "- [Frames](evidence/frames.csv)", "- [Spells](evidence/spells.csv)",
              "- [Summary](evidence/summary.json)", "- [Evaluation metadata](evaluation.json)",
              "- [Evidence contract](evaluationContract.json)", "",
              "These validation clips are short and their camera cuts are pending review. Team naming can be "
              "arbitrary in a match without verified geometry, and goalkeepers inherit the team assignment's low "
              "goalkeeper recall.", ""]
    return "\n".join(lines)


def writePossessionReport(root, state, contract, cache):
    if (root / "report.md").exists() or (root / "reportState.json").exists():
        raise ValueError("Report output must be new; regenerate into a separate directory.")
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache)
    (root / "figures").mkdir()
    summary = readJson(root / "evidence/summary.json")
    figures = {matchId: possessionFigure(root, matchId, match, state["method"]["sources"])
               for matchId, match in summary["byMatch"].items()}
    atomicWrite(root / "report.md", possessionMarkdown(state, summary, figures))
    artifacts = [root / "report.md", *sorted((root / "figures").iterdir())]
    writeJson(root / "reportState.json", {"schemaVersion": 1, "status": "completed", "endedAt": utcNow(),
              "purpose": state["purpose"], "selection": state["selection"], "evaluationStatus": state["status"],
              "evaluationContractId": contract["contractId"], "renderingEnvironment": {"matplotlib": version("matplotlib")},
              "artifacts": [fileEvidence(path, root) for path in artifacts]})


def renderPossessionReport(source, state, contract, outputDir=None):
    if outputDir is None:
        writePossessionReport(source, state, contract, source.parent / f".{source.name}PlotCache")
        return source / "report.md"
    inputDirs = list(dict.fromkeys(Path(item["directory"]) for item in state["inputs"].values()))
    output = validateResearchOutput(outputDir, [source, *inputDirs])
    with stagedDirectory(output, source, inputDirs) as stage:
        shutil.copytree(source / "evidence", stage / "evidence")
        for name in ("evaluation.json", "evaluationContract.json"):
            shutil.copyfile(source / name, stage / name)
        verifyEvaluation(stage)
        writePossessionReport(stage, state, contract, output.parent / f".{output.name}PlotCache")
    return output / "report.md"
