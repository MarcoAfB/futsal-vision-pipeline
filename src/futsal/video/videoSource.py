import math
from pathlib import Path

import cv2

from futsal.inventory.catalog import hashFile


def probeVideo(path):
    """Identity and container properties of a video file; the frame count is the container's estimate."""
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"Video not found: {path}.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open video: {path.name}.")
        rate = float(capture.get(cv2.CAP_PROP_FPS))
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not math.isfinite(rate) or rate <= 0 or width <= 0 or height <= 0:
        raise ValueError(f"Video has no usable frame rate or size: {path.name}.")
    return {"path": str(path), "name": path.name, "sha256": hashFile(path), "byteSize": path.stat().st_size,
            "framesPerSecond": rate, "dimensions": [width, height], "containerFrameCount": count}


def checkRange(startFrame, endFrame):
    if startFrame < 0 or (endFrame is not None and endFrame < startFrame):
        raise ValueError("Frames must satisfy 0 <= startFrame <= endFrame.")


def checkReservedVideo(video, startFrame, endFrame, reservedVideos):
    """Refuse registered videos of reserved test matches outside a permitted reviewed interval."""
    for entry in reservedVideos:
        if entry["sha256"] != video["sha256"]:
            continue
        permitted = [interval for interval in entry["permittedIntervals"] if endFrame is not None and
                     interval["startFrame"] <= startFrame and endFrame <= interval["endFrame"]]
        if not permitted:
            raise ValueError(f"The video is registered source {entry['sourceId']}, which contains reserved test "
                             "matches; only frames inside one reviewed training or validation interval are allowed.")
        return {"sourceId": entry["sourceId"], "matchId": permitted[0]["matchId"]}
    return None


def readFrames(path, startFrame=0, endFrame=None):
    """Decode frames startFrame..endFrame (inclusive) in order; endFrame None reads to the end."""
    checkRange(startFrame, endFrame)
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise OSError(f"Cannot open video: {Path(path).name}.")
        frameIndex = 0
        while endFrame is None or frameIndex <= endFrame:
            if frameIndex < startFrame:
                grabbed = capture.grab()
                image = None
            else:
                grabbed, image = capture.read()
            if not grabbed:
                if endFrame is not None or frameIndex <= startFrame:
                    raise OSError(f"Video ended before frame {frameIndex}: {Path(path).name}.")
                return
            if image is not None:
                yield frameIndex, image
            frameIndex += 1
    except cv2.error as error:
        raise OSError(f"Video decoding failed: {Path(path).name}.") from error
    finally:
        capture.release()
