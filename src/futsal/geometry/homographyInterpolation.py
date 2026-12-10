import math
from collections import defaultdict
from itertools import pairwise

import numpy as np

from futsal.geometry.courtProjection import projectPoints
from futsal.geometry.homographyEstimation import (
    orientationReasons,
    orientedHomography,
    reprojectionErrors,
)


def courtGrid(court, step):
    xs = np.arange(0.0, court["length"] + step / 2, step)
    ys = np.arange(0.0, court["width"] + step / 2, step)
    return np.array([(x, y) for y in ys for x in xs])


def insideImage(points, dimensions):
    return (np.isfinite(points).all(1) & (points[:, 0] >= 0) & (points[:, 1] >= 0) &
            (points[:, 0] < dimensions[0]) & (points[:, 1] < dimensions[1]))


def interpolateHomography(first, second, t, court, dimensions, gridStep):
    """Court-to-image matrix at fraction t between two court-to-image matrices.

    Court grid points in front of both cameras and inside the image for at least
    one of them move linearly in the image; the matrix is refitted to their
    interpolated positions. Returns (matrix or None, reasons).
    """
    grid = courtGrid(court, gridStep)
    firstImage, firstScale = projectPoints(first, grid)
    secondImage, secondScale = projectPoints(second, grid)
    keep = ((firstScale > 0) & (secondScale > 0) & np.isfinite(firstImage).all(1) & np.isfinite(secondImage).all(1)
            & (insideImage(firstImage, dimensions) | insideImage(secondImage, dimensions)))
    if keep.sum() < 4:
        return None, ["insufficientSharedCourt"]
    image = (1 - t) * firstImage[keep] + t * secondImage[keep]
    matrix = orientedHomography(grid[keep], image)
    if matrix is None:
        return None, ["estimationFailed"]
    return matrix, orientationReasons(matrix, grid[keep])


def checkCandidates(matrix, candidates, dimensions, toleranceDiagonal, minAgreement):
    """Compare an interpolated matrix with the frame's own detected landmarks."""
    if not candidates:
        return {"status": "interpolatedUnchecked", "candidates": 0, "agreeing": 0, "residualsPixels": []}
    errors = reprojectionErrors(matrix, [item["court"] for item in candidates], [item["image"] for item in candidates])
    agreeing = int((errors <= toleranceDiagonal * math.hypot(*dimensions)).sum())
    return {"status": "interpolatedChecked" if agreeing >= minAgreement * len(candidates) else "fillRejected",
            "candidates": len(candidates), "agreeing": agreeing,
            "residualsPixels": [float(value) if math.isfinite(value) else None for value in errors]}


def fillBrackets(frames, maxGap):
    """Map each fillable frame position to the positions of its verified neighbours.

    frames holds (sequenceKey, frameIndex, verified) per position. A frame is
    fillable when it is not verified and lies strictly between consecutive
    verified frames of the same sequence with at most maxGap frame indices
    between them; clip edges are never extrapolated.
    """
    sequences = defaultdict(list)
    for position, (key, frameIndex, verified) in enumerate(frames):
        sequences[key].append((frameIndex, position, verified))
    brackets = {}
    for items in sequences.values():
        items.sort()
        if len({frameIndex for frameIndex, _, _ in items}) != len(items):
            raise ValueError("A sequence repeats a frame index.")
        anchors = [(frameIndex, position) for frameIndex, position, verified in items if verified]
        for (startFrame, start), (endFrame, end) in pairwise(anchors):
            if endFrame - startFrame - 1 > maxGap:
                continue
            for frameIndex, position, _ in items:
                if startFrame < frameIndex < endFrame:
                    brackets[position] = (start, end)
    return brackets
