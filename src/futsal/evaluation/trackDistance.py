import math

import numpy as np

from futsal.geometry.courtProjection import groundPoints, imageToCourt, insideCourt

bottomBorderTolerancePixels = 0.5
trackFields = ("matchId", "sourceId", "segmentId", "internalCutsStatus", "trackId")


def projectPositions(boxes, prediction, height, court, margin):
    if not boxes:
        return []
    if prediction is None:
        return [("missingHomography", None)] * len(boxes)
    if prediction["status"] != "verified":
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
