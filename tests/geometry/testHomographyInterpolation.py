import numpy as np
import pytest

from futsal.geometry.courtProjection import projectPoints
from futsal.geometry.homographyInterpolation import (
    checkCandidates,
    fillBrackets,
    interpolateHomography,
)

court = {"length": 40.0, "width": 20.0}


def translation(dx, dy):
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def projected(matrix, points):
    return projectPoints(matrix, points)[0]


def testEqualNeighboursReproduceTheirHomography(broadcastView):
    view = broadcastView
    matrix, reasons = interpolateHomography(view["matrix"], view["matrix"], 0.4, court, view["dimensions"], 1.0)

    assert reasons == []
    assert np.allclose(projected(matrix, view["court"]), view["image"], atol=1e-6)


def testHalfwayBetweenTwoImageTranslationsIsTheHalfTranslation(broadcastView):
    view = broadcastView
    shifted = translation(60.0, -24.0) @ view["matrix"]
    matrix, reasons = interpolateHomography(view["matrix"], shifted, 0.5, court, view["dimensions"], 1.0)

    assert reasons == []
    assert np.allclose(projected(matrix, view["court"]), view["image"] + [30.0, -12.0], atol=1e-6)


def testFillTowardAMirroredNeighbourIsRejected(broadcastView):
    view = broadcastView
    mirrored = view["matrix"] @ np.array([[-1.0, 0.0, 40.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    _, reasons = interpolateHomography(view["matrix"], mirrored, 0.9, court, view["dimensions"], 1.0)

    assert "orientationReversed" in reasons


def candidates(view, image):
    return [{"court": list(point), "image": list(pixel)} for point, pixel in zip(view["court"], image, strict=True)]


def testCandidateCheckSeparatesCheckedUncheckedAndDisagreeingFrames(broadcastView):
    view = broadcastView
    image = view["image"].copy()
    agreeing = checkCandidates(view["matrix"], candidates(view, image), view["dimensions"], 0.01, 0.5)
    image[: len(image) // 2 + 1] += 40.0
    disagreeing = checkCandidates(view["matrix"], candidates(view, image), view["dimensions"], 0.01, 0.5)
    empty = checkCandidates(view["matrix"], [], view["dimensions"], 0.01, 0.5)

    assert agreeing["status"] == "interpolatedChecked" and agreeing["agreeing"] == len(image)
    assert disagreeing["status"] == "fillRejected"
    assert empty == {"status": "interpolatedUnchecked", "candidates": 0, "agreeing": 0, "residualsPixels": []}


def testOnlyBoundedGapsWithinOneSequenceAreFilled():
    verifiedFrames = {0, 3, 10}
    frames = [("match01video01", index, index in verifiedFrames) for index in range(-1, 12)]
    frames += [("match01video02", 1, False), ("match12video01", 2, True)]
    position = {frameIndex: place for place, (key, frameIndex, _) in enumerate(frames) if key == "match01video01"}

    narrow = fillBrackets(frames, 5)
    wide = fillBrackets(frames, 6)

    assert narrow == {position[1]: (position[0], position[3]), position[2]: (position[0], position[3])}
    assert set(wide) == set(narrow) | {position[index] for index in range(4, 10)}


def testRepeatedFrameIndicesAreRefused():
    with pytest.raises(ValueError, match="repeats a frame index"):
        fillBrackets([("clip", 0, True), ("clip", 0, False)], 5)
