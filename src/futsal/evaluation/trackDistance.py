import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from futsal.datasets.datasetFiles import stagedDirectory, writeJson
from futsal.evaluation.evaluationData import readJsonLines, validateResearchOutput
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.homographyMetrics import (
    athleteClasses,
    positionHomography,
    positionPolicies,
    positionStatuses,
)
from futsal.evaluation.positionAccuracy import accuracyFields, accuracyRows, accuracySummary
from futsal.evaluation.trackingRun import sealedTrackingEvidence
from futsal.geometry.courtProjection import groundPoints, imageToCourt, insideCourt
from futsal.geometry.trajectorySmoothing import gateRadiusMeters, loadSmoothingConfig, smoothTrack
from futsal.reporting.researchReport import verifyEvaluation, writeCsv
from futsal.training.trainingRun import snapshotCode, utcNow

frameIdentity = ("imageSha256", "matchId", "sourceId", "frameIndex", "dimensions")
bottomBorderTolerancePixels = 0.5
trackFields = ("matchId", "sourceId", "segmentId", "internalCutsStatus", "trackId")
positionFields = (*trackFields, "recordId",
                  "frameIndex", "className", "confidence", "positionStatus", "courtXMeters",
                  "courtYMeters", "fragmentIndex", "stepDistanceMeters")
smoothedPositionFields = (*positionFields, "rawCourtXMeters", "rawCourtYMeters", "smoothing")
distanceFields = (*trackFields, "startFrame",
                  "endFrame", "spanFrames", "observations", "validPositions", "fragmentCount",
                  "measuredSteps", "positionCoverage", "observedDistanceMeters")


def alignedHomographies(references, rows):
    byRecord = {row["recordId"]: row for row in rows}
    if len(byRecord) != len(rows) or len({row["recordId"] for row in references}) != len(references):
        raise ValueError("Tracking and homography records must each have unique record IDs.")
    aligned = [byRecord.get(row["recordId"]) for row in references]
    if not any(row is not None for row in aligned):
        raise ValueError("Tracking and homography have no common validation frames.")
    for reference, row in zip(references, aligned, strict=True):
        if row is not None and any(row[key] != reference[key] for key in frameIdentity):
            raise ValueError(f"Tracking and homography frames disagree for {reference['recordId']}.")
    return aligned


def checkPolicy(policy, homographyState):
    if policy not in positionPolicies:
        raise ValueError(f"Unknown homography policy {policy!r}; expected one of {sorted(positionPolicies)}.")
    statuses = positionPolicies[policy]
    if any(status.startswith("interpolated") for status in statuses) and "temporalFill" not in homographyState:
        raise ValueError("Interpolated homography policies require a temporally filled homography evaluation.")
    if any(status.startswith("ptz") for status in statuses) and "ptzCamera" not in homographyState:
        raise ValueError("PTZ homography policies require a PTZ camera homography evaluation.")


def projectPositions(boxes, prediction, height, court, margin):
    if not boxes:
        return []
    if prediction is None:
        return [("missingHomography", None)] * len(boxes)
    # Callers select the estimate with positionHomography; minimal and rejected ones never give positions.
    if prediction["status"] not in positionStatuses:
        return [(f"{prediction['status']}Homography", None)] * len(boxes)

    try:
        matrix = np.asarray(prediction["courtToImage"], dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            return [("invalidProjection", None)] * len(boxes)
        points, scales = imageToCourt(matrix, groundPoints(boxes))
    except (TypeError, ValueError, np.linalg.LinAlgError):
        return [("invalidProjection", None)] * len(boxes)
    inside = insideCourt(points, court, margin)
    positions = []
    for box, point, scale, inBounds in zip(boxes, points, scales, inside, strict=True):
        if box[3] >= height - bottomBorderTolerancePixels:
            positions.append(("footClipped", None))
        elif not math.isfinite(scale) or scale <= 0 or not np.isfinite(point).all():
            positions.append(("invalidProjection", None))
        elif not inBounds:
            positions.append(("outsideCourt", None))
        else:
            positions.append(("valid", point.tolist()))
    return positions


def measureTrajectory(observations):
    observations.sort(key=lambda row: row["frameIndex"])
    start, end = observations[0], observations[-1]
    span = end["frameIndex"] - start["frameIndex"] + 1
    steps, previous, fragments, validPositions = [], None, 0, 0
    for row in observations:
        row.update(fragmentIndex=None, stepDistanceMeters=None)
        if row["positionStatus"] != "valid":
            previous = None
            continue
        validPositions += 1
        position = (row["courtXMeters"], row["courtYMeters"])
        if previous is not None and previous[0] + 1 == row["frameIndex"]:
            step = math.dist(previous[1], position)
            steps.append(step)
            row["stepDistanceMeters"] = step
        else:
            fragments += 1
        row["fragmentIndex"] = fragments
        previous = (row["frameIndex"], position)

    return {**{key: start[key] for key in trackFields}, "startFrame": start["frameIndex"],
            "endFrame": end["frameIndex"], "spanFrames": span, "observations": len(observations),
            "validPositions": validPositions, "fragmentCount": fragments, "measuredSteps": len(steps),
            "positionCoverage": validPositions / span,
            "observedDistanceMeters": math.fsum(steps) if steps else None}


def framesWithValidPositions(tracks):
    frames = defaultdict(set)
    for (segmentId, _), track in tracks.items():
        frames[segmentId].update(row["recordId"] for row in track if row["positionStatus"] == "valid")
    return frames


def applySmoothing(tracks, segments, config):
    """Smooth every track and move gated positions from the valid counts to the exclusions."""
    before = framesWithValidPositions(tracks)
    for (segmentId, _), track in tracks.items():
        segment = segments[segmentId]
        gated = smoothTrack(track, config)
        if gated:
            segment["counts"]["validPositions"] -= gated
            segment["positionExclusions"]["implausiblePosition"] += gated
        for name in ("smoothed", "shortFragment"):
            segment["counts"][f"{name}Positions"] += sum(row["smoothing"] == name for row in track)
    after = framesWithValidPositions(tracks)
    for segmentId, records in before.items():
        segments[segmentId]["counts"]["framesWithPosition"] -= len(records - after[segmentId])


def measureTrajectories(selection, predictions, homographies, geometry, margin, confidence, policy="verified",
                        smoothing=None):
    segments = {row["segmentId"]: {**row, "counts": Counter(), "positionExclusions": Counter()}
                for row in selection["segments"]}
    tracks = defaultdict(list)
    for ref, tracked, homography in zip(selection["references"], predictions, homographies, strict=True):
        segment = segments[ref["segmentId"]]
        counts = segment["counts"]
        own = None if homography is None else homography["prediction"]
        prediction = None if homography is None else positionHomography(homography, policy)
        counts["trackingFrames"] += 1
        counts["missingHomographyFrames" if own is None else f"{own['status']}Frames"] += 1
        if prediction is not own:
            counts[f"{prediction['status']}Frames"] += 1
        detections = [item for item in tracked["detections"]
                      if item["className"] in athleteClasses and item["confidence"] >= confidence]
        court = geometry["matchDimensions"].get(ref["matchId"], geometry["defaultDimensions"])
        positions = projectPositions([item["box"] for item in detections], prediction, ref["dimensions"][1],
                                     court, margin)
        counts["observations"] += len(detections)
        counts["framesWithPosition"] += any(status == "valid" for status, _ in positions)
        for detection, (status, point) in zip(detections, positions, strict=True):
            x, y = point if point is not None else (None, None)
            if status == "valid":
                counts["validPositions"] += 1
            else:
                segment["positionExclusions"][status] += 1
            tracks[(ref["segmentId"], detection["trackId"])].append({
                **{key: ref[key] for key in ("recordId", "matchId", "sourceId", "segmentId", "frameIndex")},
                **{key: detection[key] for key in ("trackId", "className", "confidence")},
                "internalCutsStatus": segment["internalCutsStatus"], "positionStatus": status,
                "courtXMeters": x, "courtYMeters": y,
            })

    if smoothing is not None:
        applySmoothing(tracks, segments, smoothing)
    observations, distances = [], []
    for (segmentId, _), track in sorted(tracks.items()):
        distance = measureTrajectory(track)
        observations.extend(track)
        distances.append(distance)
        counts = segments[segmentId]["counts"]
        counts["tracks"] += 1
        counts["measuredTracks"] += distance["observedDistanceMeters"] is not None
        counts["measuredSteps"] += distance["measuredSteps"]
    return observations, distances, coverageSummary(segments, geometry)


def coverageSummary(segments, geometry):
    matches = {}
    for segment in segments.values():
        matchId = segment["matchId"]
        if matchId not in matches:
            dimensions = geometry["matchDimensions"].get(matchId)
            matches[matchId] = {"counts": Counter(), "positionExclusions": Counter(),
                                "cutStatuses": set(), "courtDimensions": dimensions or geometry["defaultDimensions"],
                                "dimensionSource": "matchConfig" if dimensions else geometry["defaultSource"]}
        match = matches[matchId]
        match["counts"].update(segment["counts"])
        match["positionExclusions"].update(segment["positionExclusions"])
        match["cutStatuses"].add(segment["internalCutsStatus"])
    for match in matches.values():
        match["cutStatuses"] = sorted(match["cutStatuses"])
    return {"byMatch": matches, "bySegment": list(segments.values())}


def measureTrackDistance(trackingDir, condition, homographyEvaluationDir, outputDir, homographyPolicy="verified",
                         smoothingConfigPath=None):
    startedAt = utcNow()
    trackingDir, homographyDir = Path(trackingDir).resolve(), Path(homographyEvaluationDir).resolve()
    protected = [] if smoothingConfigPath is None else [Path(smoothingConfigPath)]
    outputDir = validateResearchOutput(outputDir, [trackingDir, homographyDir], protected)
    smoothing, smoothingEvidence = (None, None) if smoothingConfigPath is None else loadSmoothingConfig(
        smoothingConfigPath)
    tracking, selected, predictions, protocol = sealedTrackingEvidence(trackingDir, condition)
    if not tracking["tracked"] or not athleteClasses.intersection(tracking["classes"]):
        raise ValueError("Track distance requires a tracker condition with track IDs and athlete classes.")
    homography, seal = verifyEvaluation(homographyDir)
    if (homography.get("kind") != "homographyEvaluation" or homography["status"] != "completed"
            or homography.get("testEvaluated") is not False):
        raise ValueError("Track distance requires a completed validation-only homography evaluation.")
    checkPolicy(homographyPolicy, homography)
    aligned = alignedHomographies(selected["references"], readJsonLines(homographyDir / "evidence/frames.jsonl"))
    geometry = homography["courtGeometry"]
    margin = homography["configuration"]["courtMarginMeters"]
    confidence = protocol["operationalConfidence"]
    positions, distances, summary = measureTrajectories(selected, predictions, aligned, geometry, margin, confidence,
                                                        homographyPolicy, smoothing)
    state = {"schemaVersion": 1, "kind": "trackDistance", "status": "completed", "startedAt": startedAt,
             "purpose": "observedTrackDistance", "selection": "sealedValidation", "testEvaluated": False,
             "inputs": {"tracking": tracking, "homography": {"directory": str(homographyDir),
                         "contractId": seal["contractId"], "evaluationSha256": seal["evaluationSha256"]}},
             "method": {"operationalConfidence": confidence, "homographyPolicy": homographyPolicy,
                        "homographyStatuses": list(positionPolicies[homographyPolicy]),
                        "courtMarginMeters": margin, "bottomBorderTolerancePixels": bottomBorderTolerancePixels,
                        "frameStep": 1}}
    accuracy = None
    if smoothing is not None:
        accuracy = accuracyRows(selected["references"], predictions, aligned, positions, confidence,
                                protocol["operationalIou"], homographyPolicy)
        summary["accuracy"] = accuracySummary(accuracy)
        state.update(configuration=smoothing, configurationEvidence=smoothingEvidence)
        state["method"]["smoothing"] = {"gateRadiusMeters": gateRadiusMeters(smoothing),
                                        "accuracyIou": protocol["operationalIou"],
                                        "accuracyTruth": "annotatedFootThroughVerifiedReferenceHomography"}
    with stagedDirectory(outputDir, trackingDir, [homographyDir]) as stage:
        evidence = stage / "evidence"
        evidence.mkdir()
        state["code"] = snapshotCode(evidence)
        writeCsv(evidence / "positions.csv", positions, positionFields if smoothing is None else smoothedPositionFields)
        writeCsv(evidence / "trackDistances.csv", distances, distanceFields)
        if accuracy is not None:
            writeCsv(evidence / "positionAccuracy.csv", accuracy, accuracyFields)
        writeJson(evidence / "summary.json", summary)
        sealEvaluation(stage, state)
    return state
