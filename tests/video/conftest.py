from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from futsal.geometry.courtModel import landmarkNames, loadCourtGeometry, matchCourt
from futsal.geometry.courtProjection import projectPoints

dimensions = (640, 360)
frameCount = 12
framesPerSecond = 25
# Court corners (Side A upper, Side B upper, Side B lower, Side A lower) seen as a trapezoid.
courtToImage = cv2.getPerspectiveTransform(np.float32([[0, 0], [40, 0], [40, 20], [0, 20]]),
                                           np.float32([[120, 60], [520, 60], [620, 330], [20, 330]]))
sparseCourtFrames = {4, 5}
# Team A (red, BGR) stands in the Side A half and team B (blue) in the Side B half.
players = {1: ((0, 0, 220), (9.0, 5.0)), 2: ((0, 0, 220), (12.0, 10.0)), 3: ((0, 0, 220), (15.0, 15.0)),
           4: ((220, 0, 0), (25.0, 5.0)), 5: ((220, 0, 0), (28.0, 10.0)), 6: ((220, 0, 0), (31.0, 15.0))}


def imagePoint(point):
    projected, _ = projectPoints(courtToImage, [point])
    return projected[0]


def playerBoxes(frameIndex):
    boxes = {}
    for trackId, (_, (x, y)) in players.items():
        foot = imagePoint((x + 0.1 * frameIndex, y))
        boxes[trackId] = [float(foot[0] - 12), float(foot[1] - 60), float(foot[0] + 12), float(foot[1])]
    return boxes


def landmarkDetections(frameIndex):
    court = matchCourt(loadCourtGeometry(Path("configs/courtGeometry.yaml")), "clip")
    names = landmarkNames[:3] if frameIndex in sparseCourtFrames else landmarkNames
    detections = []
    for classId, name in enumerate(landmarkNames):
        if name in names:
            x, y = imagePoint(court["landmarks"][name])
            detections.append({"classId": classId, "className": name, "confidence": 0.9,
                               "box": [float(x - 4), float(y - 4), float(x + 4), float(y + 4)], "trackId": None})
    return detections


def frameDetections(role, frameIndex):
    if role == "court":
        return landmarkDetections(frameIndex)
    boxes = playerBoxes(frameIndex)
    if role == "player":
        return [{"classId": 0, "className": "player", "confidence": 0.9, "box": box, "trackId": trackId}
                for trackId, box in boxes.items()]
    x0, _, x1, y1 = boxes[1]
    centre = ((x0 + x1) / 2 + 4, y1 - 4)
    return [{"classId": 0, "className": "ball", "confidence": 0.8,
             "box": [centre[0] - 4, centre[1] - 4, centre[0] + 4, centre[1] + 4], "trackId": None}]


class FakeDetector:
    """Returns the scenario detections of consecutive frames, as a native detector would."""

    def __init__(self, role, startFrame):
        self.role, self.frameIndex = role, startFrame

    def predict(self, image, segmentId):
        detections = frameDetections(self.role, self.frameIndex)
        self.frameIndex += 1
        return detections


@pytest.fixture
def fakeDetectors():
    """Factory of the three scenario detectors starting at a frame."""
    return lambda startFrame=0: {role: FakeDetector(role, startFrame) for role in ("ball", "player", "court")}


def drawFrame(frameIndex):
    image = np.full((dimensions[1], dimensions[0], 3), (40, 120, 40), dtype=np.uint8)
    for trackId, box in playerBoxes(frameIndex).items():
        cv2.rectangle(image, (round(box[0]), round(box[1])), (round(box[2]), round(box[3])), players[trackId][0], -1)
    return image


@pytest.fixture
def syntheticClip(tmp_path):
    path = tmp_path / "input" / "clip.mp4"
    path.parent.mkdir()
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), framesPerSecond, dimensions)
    assert writer.isOpened()
    for frameIndex in range(frameCount):
        writer.write(drawFrame(frameIndex))
    writer.release()
    return path


@pytest.fixture
def videoConfigPath(tmp_path):
    """The shipped video configuration with its team rules and a colour-histogram, two-cluster assignment."""
    video = yaml.safe_load(Path("configs/video/videoAnalysis.yaml").read_text(encoding="utf-8"))
    team = yaml.safe_load(Path(video["configs"]["teamAssignment"]).read_text(encoding="utf-8"))
    team.update(featureKind="colorHistogram", reduction="none", clusterCount=2)
    teamPath = tmp_path / "configs" / "teamAssignment.yaml"
    teamPath.parent.mkdir()
    teamPath.write_text(yaml.safe_dump(team), encoding="utf-8")
    video["configs"]["teamAssignment"] = str(teamPath)
    path = tmp_path / "configs" / "videoAnalysis.yaml"
    path.write_text(yaml.safe_dump(video), encoding="utf-8")
    return path
