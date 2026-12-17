import csv
import os
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, validateNewOutput
from futsal.reporting.heatmapReport import drawPanels
from futsal.reporting.possessionReport import shareAxis, teamColours, timelineAxis
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchFigures import plotting, saveFigure
from futsal.reporting.researchReport import markdownTable


def readRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value):
    return "N/A" if value is None else f"{100 * value:.1f}%"


def teamPoints(positions, group):
    return [(float(row["courtXMeters"]), float(row["courtYMeters"])) for row in positions
            if row["positionStatus"] == "valid" and (group == "all" or (row["teamClass"] and
                                                                         f"team{row['teamClass'][-1]}" == group))]


def heatmapFigure(evidence, state, summary, directory):
    positions = readRows(evidence / "positions.csv")
    panels = [(title, teamPoints(positions, group)) for title, group in
              (("Team A", "teamA"), ("Team B", "teamB"), ("All athletes", "all"))]
    configuration = state["configuration"]
    return drawPanels(directory, "heatmaps", panels, summary["court"], configuration["geometry"]["markings"],
                      configuration["heatmaps"], 3)


def possessionFigure(evidence, summary, directory):
    from matplotlib.patches import Patch

    frames, spells = readRows(evidence / "possessionFrames.csv"), readRows(evidence / "possessionSpells.csv")
    blocks = list(dict.fromkeys(row["blockIndex"] for row in frames))
    plt = plotting()
    figure, axes = plt.subplots(1 + len(blocks), 1, figsize=(9, 1.5 + 1.3 * len(blocks)), squeeze=False,
                                layout="constrained")
    shareAxis(axes[0][0], {"sources": {"predicted": summary["possession"]}}, ["predicted"])
    for axis, block in zip(axes[1:, 0], blocks, strict=True):
        timelineAxis(axis, frames, spells, block, ["predicted"])
    figure.legend(handles=[Patch(color=colour, label=f"Team {team[-1]}") for team, colour in teamColours.items()],
                  loc="outside upper right", ncols=2, fontsize=8)
    return saveFigure(figure, directory, "possession")


def overviewLines(state, summary):
    video, frames, geometry = state["video"], summary["frames"], summary["geometry"]
    timing = state["timing"]
    models = state["runtime"]["models"]
    lines = ["# Futsal clip analysis", "",
             "Application output of the configuration 4 pipeline on one clip. These figures are not validated "
             "on this clip and are not research results; see docs/videoAnalysis.md for the method and limits.", "",
             f"- Video: `{video['name']}` (SHA-256 `{video['sha256'][:16]}…`), {video['dimensions'][0]}x"
             f"{video['dimensions'][1]} at {video['framesPerSecond']:.3f} fps",
             f"- Frames analysed: {frames['frames']} ({frames['first']}-{frames['last']}), "
             f"{frames['crops']} player crops",
             f"- Court: {summary['court']['length']:g} x {summary['court']['width']:g} m "
             f"({summary['court']['dimensionSource']})",
             f"- Frame-count parameters at {timing['framesPerSecond']:.3f} fps: {timing['clip']}"]
    if isinstance(models, dict):
        lines += [f"- {role} model: `{item['sourceRun']}` (`{item['sha256'][:12]}…`)" for role, item in models.items()]
    lines += ["", "## Court geometry", "",
              f"Position policy `{geometry['policy']}`; positions use the first available of "
              f"{', '.join(geometry['statuses'])}.", "",
              *markdownTable(["Own homography status", "Frames"], sorted(geometry["ownStatuses"].items())),
              *markdownTable(["Position source", "Frames"], sorted(geometry["positionSources"].items()))]
    camera = geometry["camera"]
    if camera is not None:
        lines += [f"PTZ camera available: {camera['available']} (anchors {camera['anchors']}, reasons "
                  f"{', '.join(camera['reasons']) or 'none'}).", ""]
    return lines


def teamLines(evidence, summary):
    teams = readJson(evidence / "teams.json")
    lines = ["## Teams and goalkeepers", ""]
    if teams["status"] != "assigned":
        return [*lines, f"Teams were not assigned: {teams['reason']}. Possession and team groups are empty.", ""]
    decision = teams["decision"]
    lines += [f"Tracks: {decision['tracks']}; outfield naming source `{decision['outfieldNaming']['source']}` "
              "(team A is the team with the lower mean court x, that is defending Side A; `none` means arbitrary "
              "names); goalkeeper tracks: "
              f"{len(decision['goalkeeperTracks'])}.", "",
              *markdownTable(["Team class", "Tracks"], sorted(summary["tracks"]["byTeamClass"].items()))]
    limits = decision.get("teamLimits")
    if limits is not None:
        unassigned = {**decision["unassignedParts"], "teamLimitExcess": limits["excess"]}
        lines += [f"Track rules: {decision['splitTracks']} tracks split, {decision['trackParts']} track parts. "
                  f"{limits['overflowFrames']} frame-team pairs held more outfield players than the limit; "
                  f"{limits['excess']} parts lost their team and {limits['remainingOverflowFrames']} pairs stayed "
                  "over it as brief excesses. Players without a team are drawn as `?A` "
                  "(appearance atypical for their team, such as a referee), `?O` (off the court) or `?L` (over "
                  "the team limit).", "",
                  *markdownTable(["Reason without a team", "Track parts"], sorted(unassigned.items()))]
    return lines


def possessionLines(summary, figure):
    possession = summary["possession"]
    smoothed, raw = possession["smoothed"], possession["raw"]
    return ["## Ball possession", "",
            f"Team A share of smoothed team possession: {percent(smoothed['teamAShare'])} "
            f"({smoothed['teamAFrames']} A / {smoothed['teamBFrames']} B frames); raw "
            f"{percent(raw['teamAShare'])}. Spells {possession['spells']}, switches {possession['switches']}.", "",
            *markdownTable(["Raw frame state", "Frames"], sorted(possession["rawStates"].items())),
            f"![Possession]({figure})", ""]


def trackLines(evidence):
    tracks = [row for row in readRows(evidence / "tracks.csv") if row["observedDistanceMeters"]]
    tracks.sort(key=lambda row: -float(row["observedDistanceMeters"]))
    rows = [[row["trackId"], row["teamClass"] or "unlabelled", row["spanFrames"], row["validPositions"],
             f"{float(row['positionCoverage']):.0%}", f"{float(row['observedDistanceMeters']):.1f}"]
            for row in tracks[:20]]
    return ["## Observed track distance (exploratory)", "",
            "Track IDs are local tracker output, not verified identities; gaps split a track into fragments "
            "and only consecutive projected frames add distance.", "",
            *markdownTable(["Track", "Team class", "Span (frames)", "Valid positions", "Coverage", "Distance (m)"],
                           rows)]


def shapeAndZoneLines(evidence, summary, figure):
    shapeRows = []
    for team, values in summary["teamShape"].items():
        width, depth = values["widthMeters"], values["depthMeters"]
        shapeRows.append([team, values["shapeFrames"], "N/A" if width is None else f"{width['median']:.1f}",
                          "N/A" if depth is None else f"{depth['median']:.1f}"])
    zones = [row for row in readRows(evidence / "zones.csv") if row["family"] == "teamThird"]
    zoneRows = [[row["group"], row["zone"], row["count"], f"{float(row['share']):.0%}"] for row in zones]
    return ["## Positions, zones and team shape", "", f"![Heatmaps]({figure})", "",
            *markdownTable(["Team", "Frames with shape", "Median width (m)", "Median depth (m)"], shapeRows),
            *markdownTable(["Group", "Team third", "Positions", "Share"], zoneRows)]


def writeVideoReport(analysisDir, outputDir=None):
    """Markdown report and figures of a sealed video analysis into a new directory."""
    from futsal.video.videoAnalysis import analysisSummary

    root = Path(analysisDir).resolve()
    state, summary = analysisSummary(root)
    output = validateNewOutput(Path(outputDir) if outputDir else root / "report", root / "evidence")
    (output / "figures").mkdir(parents=True)
    os.environ.setdefault("MPLCONFIGDIR", str(root / "runtime" / "matplotlib"))
    evidence = root / "evidence"
    heatmap = heatmapFigure(evidence, state, summary, output / "figures")
    possession = possessionFigure(evidence, summary, output / "figures")
    lines = [*overviewLines(state, summary), *teamLines(evidence, summary),
             *possessionLines(summary, f"figures/{possession}"), *trackLines(evidence),
             *shapeAndZoneLines(evidence, summary, f"figures/{heatmap}")]
    atomicWrite(output / "report.md", "\n".join(lines) + "\n")
    return output / "report.md"
