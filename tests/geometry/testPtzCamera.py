import numpy as np
import pytest

from futsal.geometry.courtProjection import projectPoints
from futsal.geometry.ptzCamera import (
    decomposeHomography,
    estimatePtz,
    ptzHomography,
    sequenceCamera,
)

config = {"candidateToleranceDiagonal": 0.01, "maxInlierRmseDiagonal": 0.005, "focalGridSteps": 200,
          "minAnchorFrames": 3, "minAnchorAgreement": 0.8, "focalMarginFactor": 1.25}
halfway = ["upperCenterCourtPoint", "upperHalfwayLinePoint", "lowerHalfwayLinePoint", "lowerCenterCourtPoint"]


def candidates(view, names, matrix=None):
    court = [view["landmarks"][name] for name in names]
    image = projectPoints(view["matrix"] if matrix is None else matrix, court)[0]
    return [{"className": name, "court": list(point), "image": list(pixel), "inlier": True}
            for name, point, pixel in zip(names, court, image, strict=True)]


def testDecompositionRecoversTheCameraAndComposesBack(broadcastView):
    camera = decomposeHomography(broadcastView["matrix"], broadcastView["dimensions"])
    matrix = ptzHomography(camera["centre"], camera["rotation"], camera["focal"], broadcastView["dimensions"])

    assert camera["focal"] == pytest.approx(1400.0) and np.allclose(camera["centre"], [20.0, 34.0, -9.0])
    assert np.allclose(matrix, broadcastView["matrix"] / np.linalg.norm(broadcastView["matrix"]))


def testTwoPointsAreMinimalAndCollinearHalfwayPointsAreVerified(broadcastView):
    view, centre = broadcastView, [20.0, 34.0, -9.0]
    two = estimatePtz(centre, candidates(view, halfway[:2]), view["dimensions"], (700, 2800), config)
    line = estimatePtz(centre, candidates(view, halfway), view["dimensions"], (700, 2800), config)

    assert (two["status"], two["inlierCount"]) == ("ptzMinimal", 2)
    assert line["status"] == "ptzVerified" and line["focal"] == pytest.approx(1400.0, rel=1e-6)
    assert np.allclose(projectPoints(line["courtToImage"], view["court"])[0], view["image"], atol=1e-3)


def testGrossOutlierIsExcludedFromTheFit(broadcastView):
    view = broadcastView
    items = candidates(view, view["names"])
    items[1]["image"] = [items[1]["image"][0] + 150.0, items[1]["image"][1] - 90.0]
    result = estimatePtz([20.0, 34.0, -9.0], items, view["dimensions"], (700, 2800), config)

    assert result["status"] == "ptzVerified" and not result["inliers"][1]
    assert result["inlierCount"] == len(items) - 1 and result["inlierRmsePixels"] < 1e-3


def testSwappedSideLabelsKeepOnlyTheSymmetricHalfwayPointsAndTheTruePose(broadcastView):
    view = broadcastView
    items = candidates(view, view["names"])
    for item in items:
        item["court"] = [40.0 - item["court"][0], item["court"][1]]
    result = estimatePtz([20.0, 34.0, -9.0], items, view["dimensions"], (700, 2800), config)

    # The mirrored near touchline is also fitted by an upside-down pose, which the search refuses.
    assert {item["className"] for item, inlier in zip(items, result["inliers"], strict=True) if inlier} == \
        {name for name in view["names"] if view["landmarks"][name][0] == 20.0}
    assert result["status"] == "ptzVerified" and result["focal"] == pytest.approx(1400.0, rel=1e-6)


def testFocalOutsideThePlausibleRangeIsRejected(broadcastView):
    view = broadcastView
    result = estimatePtz([20.0, 34.0, -9.0], candidates(view, view["names"]), view["dimensions"], (2000, 3000),
                         config)
    assert (result["status"], result["reasons"]) == ("ptzRejected", ["noConsistentPair"])


def anchor(view, camera, position, target, focal):
    matrix = camera(position, target, focal=focal)
    return {"courtToImage": matrix.tolist(), "candidates": candidates(view, view["names"], matrix)}


def testSequenceCameraNeedsAnchorsThatShareOneCentre(broadcastView, camera):
    view, position = broadcastView, (20.0, 34.0, -9.0)
    panning = [anchor(view, camera, position, (x, 9.0, 0.0), focal) for x, focal in ((16, 1300), (20, 1400), (24, 1600))]
    moving = [anchor(view, camera, (x, 34.0, -9.0), (20.0, 9.0, 0.0), 1400) for x in (14, 20, 26)]

    shared = sequenceCamera(panning, view["dimensions"], config)
    assert shared["available"] and shared["anchorAgreement"] == 1.0
    assert np.allclose(shared["centre"], position) and shared["focalRange"] == pytest.approx([1040, 2000])
    assert sequenceCamera(panning[:2], view["dimensions"], config)["reasons"] == ["tooFewAnchors"]
    assert sequenceCamera(moving, view["dimensions"], config)["reasons"] == ["inconsistentCentre"]
