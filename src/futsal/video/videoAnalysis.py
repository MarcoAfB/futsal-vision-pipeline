import traceback
from pathlib import Path

import numpy as np

from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, validateResearchOutput, writeJsonLines
from futsal.evaluation.evaluationRun import saveEvaluation, sealEvaluation
from futsal.evaluation.heatmapRun import positionFields, zoneFields
from futsal.evaluation.heatmapRun import trackFields as heatmapTrackFields
from futsal.evaluation.possessionRun import frameFields as possessionFrameFields
from futsal.evaluation.possessionRun import spellFields
from futsal.evaluation.teamShapeRun import frameFields as shapeFrameFields
from futsal.evaluation.trackDistance import distanceFields
from futsal.evaluation.zoneOccupancyRun import occupancyFields
from futsal.geometry.courtModel import matchCourt
from futsal.reporting.researchReport import verifyEvaluation, writeCsv
from futsal.training.trainingRun import snapshotCode, utcNow
from futsal.video.frameInference import (
    appearanceEmbedder,
    inferClip,
    loadDetectors,
    verifyCheckpoints,
)
from futsal.video.videoConfig import clipTiming, loadVideoConfig
from futsal.video.videoGeometry import clipGeometry
from futsal.video.videoRendering import defaultLayers, frameOverlays, renderClip
from futsal.video.videoSource import checkRange, checkReservedVideo, probeVideo, readFrames
from futsal.video.videoStatistics import clipStatistics
from futsal.video.videoTeams import clipTeams

clipId = "clip"
trackTableFields = (*heatmapTrackFields, *(field for field in distanceFields if field not in heatmapTrackFields))


def loadModels(checkpoints, settings, device, outputDir, evidenceDir):
    """Native detectors and the appearance embedder; the player tracker YAML is archived as evidence."""
    from futsal.tracking.trackingBackend import preflightTracking

    identities = verifyCheckpoints(checkpoints, settings["video"]["models"])
    tracking = settings["tracking"]
    environment, trackerConfigs = preflightTracking(tracking, device, outputDir / "runtime")
    tracker = settings["video"]["playerTracker"]
    trackerPath = evidenceDir / f"{tracker}.yaml"
    trackerPath.write_text(trackerConfigs[tracker], encoding="utf-8")
    detectors = loadDetectors(identities, settings, device, trackerPath)
    embed, appearance = appearanceEmbedder(settings, device)
    return detectors, embed, {"models": identities, "environment": environment, "appearance": appearance}


def writeTables(evidenceDir, geometryRows, teams, tables, overlays):
    writeJsonLines(evidenceDir / "geometry.jsonl", geometryRows)
    writeJsonLines(evidenceDir / "trackAssignments.jsonl", teams["trackAssignments"])
    writeJson(evidenceDir / "teams.json", {key: teams[key] for key in ("status", "reason", "decision")})
    writeJsonLines(evidenceDir / "overlays.jsonl", overlays)
    for name, fields in (("positions", positionFields), ("tracks", trackTableFields), ("heatmapZones", zoneFields),
                         ("zones", occupancyFields), ("teamShape", shapeFrameFields),
                         ("possessionFrames", possessionFrameFields), ("possessionSpells", spellFields)):
        writeCsv(evidenceDir / f"{name}.csv", tables[name], fields)


def analyseClip(video, frameRange, settings, timing, detectors, embed, evidenceDir, progress):
    first, last = frameRange
    clip = {"clipId": clipId, "segmentId": f"{clipId}:segment001", "framesPerSecond": video["framesPerSecond"],
            "dimensions": video["dimensions"]}
    court = matchCourt(settings["geometry"], clipId)
    counts = inferClip(readFrames(video["path"], first, last), detectors, embed, settings, court, clip,
                       evidenceDir, progress)
    frames = readJsonLines(evidenceDir / "frames.jsonl")
    crops = readJsonLines(evidenceDir / "crops.jsonl")
    features = np.load(evidenceDir / "embeddings.npz")["features"]
    progress("Court geometry: temporal fill and PTZ camera...")
    geometryRows, geometry = clipGeometry(frames, court, settings, timing)
    progress("Teams and goalkeepers per track...")
    teams = clipTeams(crops, features, geometryRows, settings["geometry"], settings["teamAssignment"], progress)
    progress("Statistics...")
    tables, summary = clipStatistics(frames, geometryRows, settings, timing, teams["labels"])
    overlays = frameOverlays(frames, geometryRows, teams["labels"], tables["possessionFrames"], tables["positions"],
                             settings["tracking"]["operationalConfidence"],
                             settings["research"]["operationalConfidence"])
    writeTables(evidenceDir, geometryRows, teams, tables, overlays)
    summary = {"frames": {**counts, "first": frames[0]["frameIndex"], "last": frames[-1]["frameIndex"]},
               "geometry": geometry, "teams": {key: teams[key] for key in ("status", "reason")}, **summary}
    writeJson(evidenceDir / "summary.json", summary)
    return summary


def analyzeVideo(videoPath, outputDir, *, configPath="configs/video/videoAnalysis.yaml", checkpoints=None,
                 device="0", startFrame=0, endFrame=None, courtLength=None, courtWidth=None, layers=defaultLayers,
                 outputScale=1.0, progress=print, detectors=None, embed=None):
    """Analyse a short single-camera clip end to end; detectors and embed may be injected for tests."""
    checkRange(startFrame, endFrame)
    settings = loadVideoConfig(configPath, courtLength, courtWidth)
    video = probeVideo(videoPath)
    reserved = checkReservedVideo(video, startFrame, endFrame, settings["video"]["reservedVideos"])
    protected = [Path(videoPath), *(Path(path) for path in (checkpoints or {}).values())]
    outputDir = validateResearchOutput(outputDir, [], protected)
    evidenceDir = outputDir / "evidence"
    evidenceDir.mkdir(parents=True)
    timing = clipTiming(settings, video["framesPerSecond"])
    state = {"schemaVersion": 1, "kind": "videoAnalysis", "status": "running", "startedAt": utcNow(),
             "purpose": "videoApplication", "testEvaluated": False, "video": video,
             "requestedFrames": {"startFrame": startFrame, "endFrame": endFrame}, "registeredSource": reserved,
             "clipId": clipId, "device": str(device), "timing": {key: timing[key] for key in
                                                                  ("framesPerSecond", "referenceFramesPerSecond",
                                                                   "reference", "clip")},
             "configuration": {key: value for key, value in settings.items() if key != "evidence"},
             "configurationEvidence": settings["evidence"]}
    saveEvaluation(outputDir, state)
    try:
        state["code"] = snapshotCode(evidenceDir)
        if detectors is None:
            detectors, embed, state["runtime"] = loadModels(checkpoints, settings, device, outputDir, evidenceDir)
        else:
            state["runtime"] = {"models": "injected"}
        summary = analyseClip(video, (startFrame, endFrame), settings, timing, detectors, embed, evidenceDir,
                              progress)
        if state["runtime"]["models"] != "injected":
            verifyCheckpoints(checkpoints, settings["video"]["models"])
        state.update(status="completed", frames=summary["frames"])
    except (Exception, KeyboardInterrupt) as error:
        (outputDir / "pipelineFailure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error={"type": type(error).__name__, "message": str(error)})
        sealEvaluation(outputDir, state)
        raise
    sealEvaluation(outputDir, state)
    if layers:
        renderAnalysis(outputDir, videoPath, outputDir / "annotated.mp4", layers, outputScale=outputScale,
                       progress=progress)
    return state


def loadAnalysis(analysisDir):
    root = Path(analysisDir).resolve()
    state, contract = verifyEvaluation(root)
    if state.get("kind") != "videoAnalysis" or state["status"] != "completed":
        raise ValueError("A completed, sealed video analysis is required.")
    return root, state, contract


def renderAnalysis(analysisDir, videoPath, outputPath, layers, *, outputScale=1.0, progress=print):
    """Render a sealed analysis onto its own video again, with any layers, without inference."""
    root, state, _ = loadAnalysis(analysisDir)
    video = probeVideo(videoPath)
    if video["sha256"] != state["video"]["sha256"]:
        raise ValueError("The video is not the one this analysis was computed from.")
    overlays = readJsonLines(root / "evidence" / "overlays.jsonl")
    geometry = state["configuration"]["geometry"]
    court = matchCourt(geometry, state["clipId"])
    result = renderClip(video["path"], overlays, outputPath, layers, court, geometry["markings"],
                        video["framesPerSecond"], outputScale=outputScale, progress=progress)
    progress(f"Annotated video: {result['path']}")
    return result


def analysisSummary(analysisDir):
    root, state, _ = loadAnalysis(analysisDir)
    return state, readJson(root / "evidence" / "summary.json")
