import math
from collections import defaultdict

import numpy as np

from futsal.evaluation.evaluationMetrics import matchBoxes
from futsal.evaluation.homographyMetrics import athleteClasses, distribution, positionHomography
from futsal.geometry.courtProjection import groundPoints, imageToCourt

accuracyFields = ("matchId", "segmentId", "recordId", "frameIndex", "trackId", "annotationIndex",
                  "homographyStatus", "positionStatus", "smoothing", "rawErrorMeters", "smoothedErrorMeters")


def frameTruths(reference, homography):
    """Annotated athlete boxes and their feet projected through the verified reference homography."""
    if homography is None or homography["reference"]["status"] != "verified":
        return [], []
    targets = [target for target in reference["targets"] if target["className"] in athleteClasses]
    if not targets:
        return [], []
    matrix = np.asarray(homography["reference"]["courtToImage"], dtype=float)
    points, scales = imageToCourt(matrix, groundPoints([target["box"] for target in targets]))
    return targets, [point if scale > 0 and np.isfinite(point).all() else None
                     for point, scale in zip(points, scales, strict=True)]


def errorMeters(row, xKey, yKey, truth):
    return None if row[xKey] is None else math.dist((row[xKey], row[yKey]), truth)


def accuracyRows(references, predictions, aligned, observations, confidence, iou, policy):
    """Pairs each annotated athlete with its matched tracked detection and measures both positions."""
    byDetection = {(row["recordId"], row["trackId"]): row for row in observations}
    rows = []
    for reference, prediction, homography in zip(references, predictions, aligned, strict=True):
        targets, truths = frameTruths(reference, homography)
        detections = [item for item in prediction["detections"]
                      if item["className"] in athleteClasses and item["confidence"] >= confidence]
        status = positionHomography(homography, policy)["status"] if targets else None
        for targetIndex, detectionIndex, _ in matchBoxes(targets, detections, iou):
            observation = byDetection[reference["recordId"], detections[detectionIndex]["trackId"]]
            truth = truths[targetIndex]
            if truth is None or observation["rawCourtXMeters"] is None:
                continue
            rows.append({**{key: reference[key] for key in ("matchId", "segmentId", "recordId", "frameIndex")},
                         "trackId": observation["trackId"], "annotationIndex": targets[targetIndex]["annotationIndex"],
                         "homographyStatus": status, "positionStatus": observation["positionStatus"],
                         "smoothing": observation["smoothing"],
                         "rawErrorMeters": errorMeters(observation, "rawCourtXMeters", "rawCourtYMeters", truth),
                         "smoothedErrorMeters": errorMeters(observation, "courtXMeters", "courtYMeters", truth)})
    return rows


def errorSummary(values):
    summary = distribution(values)
    for name, limit in (("withinHalfMeterShare", 0.5), ("withinOneMeterShare", 1.0)):
        summary[name] = sum(value <= limit for value in values) / len(values) if values else None
    return summary


def groupSummary(rows):
    paired = [row for row in rows if row["smoothedErrorMeters"] is not None]
    gated = [row["rawErrorMeters"] for row in rows if row["positionStatus"] == "implausiblePosition"]
    return {"pairs": len(paired),
            "shortFragmentPairs": sum(row["smoothing"] == "shortFragment" for row in paired),
            "raw": errorSummary([row["rawErrorMeters"] for row in paired]),
            "smoothed": errorSummary([row["smoothedErrorMeters"] for row in paired]),
            "gatedRaw": errorSummary(gated)}


def accuracySummary(rows):
    byMatch = defaultdict(list)
    for row in rows:
        byMatch[row["matchId"]].append(row)
    matches = {}
    for matchId, items in sorted(byMatch.items()):
        statuses = defaultdict(list)
        for row in items:
            statuses[row["homographyStatus"]].append(row)
        matches[matchId] = {"all": groupSummary(items),
                            "byHomographyStatus": {status: groupSummary(group)
                                                   for status, group in sorted(statuses.items())}}
    return {"all": groupSummary(rows), "byMatch": matches}
