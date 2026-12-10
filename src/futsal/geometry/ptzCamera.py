"""Pan-tilt-zoom camera with a fixed centre, for court-to-image homographies.

World coordinates put the court on z = 0 with x toward Side B, y toward the camera
and z pointing down, so a camera above the court has a negative z. The camera has
square pixels, no skew and its principal point at the image centre.
"""
import math
from itertools import combinations

import numpy as np

from futsal.geometry.homographyEstimation import orientationReasons

goldenSteps = 40


def intrinsics(focal, dimensions):
    return np.array([[focal, 0.0, dimensions[0] / 2], [0.0, focal, dimensions[1] / 2], [0.0, 0.0, 1.0]])


def decomposeHomography(matrix, dimensions):
    """Focal length, world-to-camera rotation and centre of an oriented court-to-image matrix, or None."""
    centred = np.linalg.inv(intrinsics(1.0, dimensions)) @ np.asarray(matrix, dtype=float)
    h1, h2, h3 = centred.T
    # The rotation columns r1 and r2 are orthogonal and of equal length: two linear equations in 1/f^2.
    a = np.array([h1[0] * h2[0] + h1[1] * h2[1], h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2])
    b = np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    inverseSquare = -(a @ b) / (a @ a) if a @ a > 0 else math.nan
    if not math.isfinite(inverseSquare) or inverseSquare <= 0:
        return None
    focal = 1 / math.sqrt(inverseSquare)
    g1, g2, g3 = (np.diag([1 / focal, 1 / focal, 1.0]) @ centred).T
    scale = (np.linalg.norm(g1) + np.linalg.norm(g2)) / 2
    r1, r2, translation = g1 / scale, g2 / scale, g3 / scale
    u, _, vt = np.linalg.svd(np.column_stack([r1, r2, np.cross(r1, r2)]))
    rotation = u @ vt
    return {"focal": focal, "rotation": rotation, "centre": -rotation.T @ translation}


def ptzHomography(centre, rotation, focal, dimensions):
    rotation = np.asarray(rotation, dtype=float)
    matrix = intrinsics(focal, dimensions) @ np.column_stack(
        [rotation[:, 0], rotation[:, 1], -rotation @ np.asarray(centre, dtype=float)])
    return matrix / np.linalg.norm(matrix)


def directions(centre, court):
    court = np.asarray(court, dtype=float).reshape(-1, 2)
    vectors = np.column_stack([court, np.zeros(len(court))]) - np.asarray(centre, dtype=float)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def rays(image, focal, dimensions):
    image = np.asarray(image, dtype=float).reshape(-1, 2)
    vectors = np.column_stack([image[:, 0] - dimensions[0] / 2, image[:, 1] - dimensions[1] / 2,
                               np.full(len(image), focal)])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def alignRotation(worldDirections, cameraRays):
    # Kabsch: the proper rotation that best maps world directions onto camera rays.
    u, _, vt = np.linalg.svd(cameraRays.T @ worldDirections)
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def reprojection(centre, rotation, focal, court, image, dimensions):
    court = np.asarray(court, dtype=float).reshape(-1, 2)
    camera = (np.column_stack([court, np.zeros(len(court))]) - np.asarray(centre, dtype=float)) @ rotation.T
    with np.errstate(divide="ignore", invalid="ignore"):
        projected = focal * camera[:, :2] / camera[:, 2:] + np.asarray(dimensions, dtype=float) / 2
        errors = np.linalg.norm(projected - np.asarray(image, dtype=float).reshape(-1, 2), axis=1)
    errors[(camera[:, 2] <= 0) | ~np.isfinite(errors)] = np.inf
    return errors


def fitPose(centre, court, image, dimensions, focal):
    rotation = alignRotation(directions(centre, court), rays(image, focal, dimensions))
    return rotation, reprojection(centre, rotation, focal, court, image, dimensions)


def pairFocals(centre, court, image, dimensions):
    """Focal lengths at which two image rays enclose the angle of their two court directions."""
    cosine = float(np.dot(*directions(centre, court)))
    offsets = np.asarray(image, dtype=float) - np.asarray(dimensions, dtype=float) / 2
    first, second = (float(offset @ offset) for offset in offsets)
    product = float(offsets[0] @ offsets[1])
    # cos = (product + F) / sqrt((first + F)(second + F)) with F = f^2, squared into a quadratic in F.
    roots = np.roots([1 - cosine ** 2, 2 * product - cosine ** 2 * (first + second),
                      product ** 2 - cosine ** 2 * first * second])
    return sorted(math.sqrt(root.real) for root in roots
                  if abs(root.imag) < 1e-9 * max(1.0, abs(root.real)) and root.real > 0
                  and (product + root.real) * cosine >= 0)


def rmse(errors):
    return float(np.sqrt(np.mean(errors ** 2))) if np.isfinite(errors).all() else math.inf


def refineFocal(centre, court, image, dimensions, focalRange, steps):
    """Focal length in focalRange that minimizes the reprojection RMSE: log grid, then golden section."""
    grid = np.geomspace(*focalRange, steps)
    costs = [rmse(fitPose(centre, court, image, dimensions, focal)[1]) for focal in grid]
    best = int(np.argmin(costs))
    low, high = math.log(grid[max(best - 1, 0)]), math.log(grid[min(best + 1, steps - 1)])
    ratio = (math.sqrt(5) - 1) / 2
    for _ in range(goldenSteps):
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        if rmse(fitPose(centre, court, image, dimensions, math.exp(left))[1]) <= \
                rmse(fitPose(centre, court, image, dimensions, math.exp(right))[1]):
            high = right
        else:
            low = left
    return math.exp((low + high) / 2)


def searchPair(centre, court, image, dimensions, focalRange, threshold):
    # At most twenty landmarks give 190 pairs, each solved in closed form, so the search is exhaustive.
    best, bestKey = None, None
    for pair in combinations(range(len(court)), 2):
        indices = list(pair)
        for focal in pairFocals(centre, court[indices], image[indices], dimensions):
            if not focalRange[0] <= focal <= focalRange[1]:
                continue
            rotation, errors = fitPose(centre, court[indices], image[indices], dimensions, focal)
            # A pair can also be fitted by an upside-down or mirrored pose; it is not a camera model.
            if not np.all(errors <= threshold) or orientationReasons(
                    ptzHomography(centre, rotation, focal, dimensions), court[indices]):
                continue
            errors = reprojection(centre, rotation, focal, court, image, dimensions)
            inliers = errors <= threshold
            key = (int(inliers.sum()), -float((np.minimum(errors, threshold) ** 2).sum()))
            if bestKey is None or key > bestKey:
                best, bestKey = (inliers, focal), key
    return best


def estimatePtz(centre, candidates, dimensions, focalRange, config):
    """Rotation and focal length of a camera at a known centre from detected landmarks.

    ptzVerified needs at least three inliers and every gate; ptzMinimal has exactly
    two inliers, an exact fit with no evidence of its own; ptzRejected lists reasons.
    """
    court = np.asarray([item["court"] for item in candidates], dtype=float).reshape(-1, 2)
    image = np.asarray([item["image"] for item in candidates], dtype=float).reshape(-1, 2)
    result = {"status": "ptzRejected", "reasons": [], "pointCount": len(court), "inliers": [False] * len(court),
              "inlierCount": 0, "residualsPixels": [None] * len(court), "inlierRmsePixels": None, "focal": None,
              "rotation": None, "courtToImage": None}
    if len(court) < 2:
        return {**result, "reasons": ["insufficientPoints"]}
    diagonal = math.hypot(*dimensions)
    found = searchPair(centre, court, image, dimensions, focalRange, config["candidateToleranceDiagonal"] * diagonal)
    if found is None:
        return {**result, "reasons": ["noConsistentPair"]}
    inliers, focal = found
    if inliers.sum() >= 3:
        focal = refineFocal(centre, court[inliers], image[inliers], dimensions, focalRange, config["focalGridSteps"])
    rotation, _ = fitPose(centre, court[inliers], image[inliers], dimensions, focal)
    errors = reprojection(centre, rotation, focal, court, image, dimensions)
    matrix = ptzHomography(centre, rotation, focal, dimensions)
    inlierRmse = rmse(errors[inliers])
    reasons = orientationReasons(matrix, court[inliers])
    if not math.isfinite(inlierRmse) or inlierRmse > config["maxInlierRmseDiagonal"] * diagonal:
        reasons.insert(0, "inlierRmseHigh")
    count = int(inliers.sum())
    return {**result, "status": "ptzRejected" if reasons else "ptzVerified" if count >= 3 else "ptzMinimal",
            "reasons": reasons, "inliers": inliers.tolist(), "inlierCount": count,
            "residualsPixels": [float(value) if math.isfinite(value) else None for value in errors],
            "inlierRmsePixels": inlierRmse if math.isfinite(inlierRmse) else None, "focal": focal,
            "rotation": rotation.tolist(), "courtToImage": matrix.tolist()}


def sequenceCamera(anchors, dimensions, config):
    """Fixed camera centre of one sequence from its own verified court-to-image matrices.

    anchors holds {"courtToImage", "candidates"} per verified frame, with each
    candidate's homography inlier flag. An anchor agrees when its refit with the
    shared centre is ptzVerified and keeps at least as many inliers as its own
    homography; the sequence is available when enough anchors exist and agree.
    """
    decompositions = [item for item in (decomposeHomography(anchor["courtToImage"], dimensions)
                                        for anchor in anchors) if item is not None]
    camera = {"anchors": len(anchors), "decomposed": len(decompositions), "available": False, "reasons": [],
              "centre": None, "centreMad": None, "focalRange": None, "anchorAgreement": None, "refits": [],
              "agrees": []}
    if len(decompositions) < config["minAnchorFrames"]:
        return {**camera, "reasons": ["tooFewAnchors"]}
    centres = np.array([item["centre"] for item in decompositions])
    focals = [item["focal"] for item in decompositions]
    centre = np.median(centres, axis=0)
    focalRange = (min(focals) / config["focalMarginFactor"], max(focals) * config["focalMarginFactor"])
    refits = [estimatePtz(centre, anchor["candidates"], dimensions, focalRange, config) for anchor in anchors]
    agrees = [refit["status"] == "ptzVerified" and refit["inlierCount"] >= sum(
        bool(item.get("inlier")) for item in anchor["candidates"]) for anchor, refit in zip(anchors, refits, strict=True)]
    agreement = sum(agrees) / len(agrees)
    available = agreement >= config["minAnchorAgreement"]
    return {**camera, "available": available, "reasons": [] if available else ["inconsistentCentre"],
            "centre": centre.tolist(), "centreMad": np.median(np.abs(centres - centre), axis=0).tolist(),
            "focalRange": list(focalRange), "anchorAgreement": agreement, "refits": refits, "agrees": agrees}
