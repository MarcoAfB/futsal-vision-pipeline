import shutil
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchReport import markdownTable, verifyEvaluation
from futsal.training.trainingRun import fileEvidence, utcNow

coverageHeaders = ["Tracking frames", "Verified homographies", "Minimal", "Rejected", "Missing",
                   "Frames with a position", "Positions / observations", "Measured tracks / total",
                   "Measured steps"]


def fillStatuses(method):
    return [status for status in method.get("homographyStatuses", ["verified"]) if status != "verified"]


def homographyText(method):
    statuses = fillStatuses(method)
    if not statuses:
        return "the frame's verified predicted homography"
    sources = [name for prefix, name in (("ptz", "PTZ camera estimate"), ("interpolated", "temporal fill"))
               if any(status.startswith(prefix) for status in statuses)]
    return (f"the frame's verified predicted homography or, when it has none, its {', else its '.join(sources)} "
            f"with status {' or '.join(statuses)} (policy `{method['homographyPolicy']}`)")


def coverageValues(row, fills=()):
    counts = row["counts"]
    measured = counts.get("measuredTracks", 0)
    tracks = counts.get("tracks", 0)
    return [counts.get(key, 0) for key in ("trackingFrames", "verifiedFrames", "minimalFrames",
                                            "rejectedFrames", "missingHomographyFrames", "framesWithPosition")] + [
        f"{counts.get('validPositions', 0)} / {counts.get('observations', 0)}",
        f"{measured} / {tracks}" if measured else f"Unavailable (0 / {tracks})", counts.get("measuredSteps", 0),
    ] + [counts.get(f"{status}Frames", 0) for status in fills]


def percent(value):
    return "N/A" if value is None else f"{100 * value:.1f}%"


def metres(value):
    return "N/A" if value is None else f"{value:.2f}"


def accuracyValues(group):
    raw, smoothed = group["raw"], group["smoothed"]
    return [group["pairs"], metres(raw["median"]), metres(smoothed["median"]), metres(raw["p90"]),
            metres(smoothed["p90"]), percent(raw["withinOneMeterShare"]), percent(smoothed["withinOneMeterShare"]),
            group["gatedRaw"]["count"], metres(group["gatedRaw"]["median"])]


def smoothingMarkdown(summary, state):
    config, smoothing = state["configuration"], state["method"]["smoothing"]
    lines = ["## Trajectory smoothing", "",
             f"Each run of consecutive valid positions of a track is gated, then smoothed with a Savitzky-Golay "
             f"filter of order {config['polynomialOrder']} over {config['windowFrames']} frames at "
             f"{config['framesPerSecond']:g} fps. A position farther than {smoothing['gateRadiusMeters']:g} m "
             f"({config['maxSpeedMetersPerSecond']:g} m/s over half a window) from the median of its window is an "
             f"`implausiblePosition` and splits its run. Runs shorter than {config['minWindowFrames']} frames stay "
             "raw. Distances above use the smoothed positions.", ""]
    lines += markdownTable(["Match", "Smoothed positions", "Short-run positions", "Implausible positions"], [
        [matchId, row["counts"].get("smoothedPositions", 0), row["counts"].get("shortFragmentPositions", 0),
         row["positionExclusions"].get("implausiblePosition", 0)] for matchId, row in summary["byMatch"].items()
    ])
    headers = ["Pairs", "Raw median (m)", "Smoothed median (m)", "Raw p90 (m)", "Smoothed p90 (m)",
               "Raw within 1 m", "Smoothed within 1 m", "Gated pairs", "Gated raw median (m)"]
    accuracy = summary["accuracy"]
    lines += ["### Position accuracy", "",
              "Annotated athletes in frames with a verified reference homography are matched to tracked detections "
              f"at IoU {smoothing['accuracyIou']:g}. The truth is the annotated foot projected through the reference "
              "homography. Raw and smoothed errors are paired on the same detections; gated pairs keep only their "
              "raw error.", ""]
    lines += markdownTable(["Match", "Homography", *headers], [
        ["All", "all", *accuracyValues(accuracy["all"])],
        *[[matchId, status, *accuracyValues(group)] for matchId, match in accuracy["byMatch"].items()
          for status, group in (("all", match["all"]), *match["byHomographyStatus"].items())],
    ])
    return lines


def distanceMarkdown(summary, state):
    tracking, homography = (state["inputs"][key] for key in ("tracking", "homography"))
    method = state["method"]
    fills = fillStatuses(method)
    headers = [*coverageHeaders, *(f"Used {status}" for status in fills)]
    lines = ["# Observed athlete track distance", "",
             f"Own validation. Tracker condition `{tracking['conditionId']}`.", "",
             f"Tracking contract `{tracking['contractId']}`. Homography contract `{homography['contractId']}`.", "",
             f"The confidence threshold is {method['operationalConfidence']}. The bottom centre of each athlete box "
             f"uses {homographyText(method)}. Positions outside the court plus a "
             f"{method['courtMarginMeters']} m margin are excluded. Distances sum steps between valid positions "
             "in consecutive frames of the same segment and track.", "",
             "These exploratory distances describe local tracker trajectories. Box and projection jitter can inflate "
             "the summed distance. Segments with pending cut review may contain unmarked camera cuts.", "",
             "## Coverage by match", ""]
    lines += markdownTable(["Match", "Cut review", "Court dimensions (m)", "Dimensions source", *headers], [
        [matchId, ", ".join(row["cutStatuses"]),
         f"{row['courtDimensions']['length']:g} x {row['courtDimensions']['width']:g}", row["dimensionSource"],
         *coverageValues(row, fills)] for matchId, row in summary["byMatch"].items()
    ])
    lines += ["## Coverage by segment", ""]
    lines += markdownTable(["Match", "Segment", "Cut review", *headers], [
        [row["matchId"], row["segmentId"], row["internalCutsStatus"], *coverageValues(row, fills)]
        for row in summary["bySegment"]
    ])
    lines += ["## Excluded athlete positions", ""]
    lines += markdownTable(["Match", "Segment", "Reason", "Observations"], [
        [row["matchId"], row["segmentId"], reason, count]
        for row in summary["bySegment"] for reason, count in row["positionExclusions"].items()
    ])
    if "smoothing" in method:
        lines += smoothingMarkdown(summary, state)
    lines += ["## Evidence", "", "- [Track distances](evidence/trackDistances.csv)",
              "- [Positions and steps](evidence/positions.csv)", "- [Coverage summary](evidence/summary.json)",
              *(["- [Position accuracy](evidence/positionAccuracy.csv)"] if "smoothing" in method else []),
              "- [Evaluation metadata](evaluation.json)", "- [Evidence contract](evaluationContract.json)", "",
              "A blank distance means no step could be measured. Zero represents a measured trajectory with no "
              "displacement. Track position coverage divides valid positions by the inclusive span from the first "
              "to the last qualifying detection.", ""]
    return "\n".join(lines)


def writeTrackDistanceReport(root, text, state, contract):
    path = root / "report.md"
    if path.exists() or (root / "reportState.json").exists():
        raise ValueError("Report output must be new; regenerate into a separate directory.")
    atomicWrite(path, text)
    writeJson(root / "reportState.json", {"schemaVersion": 1, "status": "completed", "endedAt": utcNow(),
              "purpose": state["purpose"], "selection": state["selection"], "evaluationStatus": state["status"],
              "evaluationContractId": contract["contractId"], "artifacts": [fileEvidence(path, root)]})


def renderTrackDistanceReport(source, state, contract, outputDir=None):
    text = distanceMarkdown(readJson(source / "evidence/summary.json"), state)
    if outputDir is None:
        writeTrackDistanceReport(source, text, state, contract)
        return source / "report.md"

    inputDirs = [Path(item["directory"]) for item in state["inputs"].values()]
    output = validateResearchOutput(outputDir, [source, *inputDirs])
    with stagedDirectory(output, source, inputDirs) as stage:
        shutil.copytree(source / "evidence", stage / "evidence")
        for name in ("evaluation.json", "evaluationContract.json"):
            shutil.copyfile(source / name, stage / name)
        verifyEvaluation(stage)
        writeTrackDistanceReport(stage, text, state, contract)
    return output / "report.md"
