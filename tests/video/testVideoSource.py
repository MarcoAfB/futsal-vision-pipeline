import json
from pathlib import Path

import pytest
import yaml

from futsal.video.videoConfig import clipTiming, loadVideoConfig
from futsal.video.videoSource import checkReservedVideo, probeVideo, readFrames


def testProbeAndRangeReadDecodeTheRequestedFrames(syntheticClip):
    video = probeVideo(syntheticClip)
    assert video["dimensions"] == [640, 360]
    assert video["framesPerSecond"] == pytest.approx(25)
    assert [index for index, _ in readFrames(syntheticClip, 3, 6)] == [3, 4, 5, 6]
    assert len(list(readFrames(syntheticClip))) == 12
    with pytest.raises(OSError, match="ended before frame"):
        list(readFrames(syntheticClip, 10, 20))


def testReservedVideoIsRefusedOutsidePermittedIntervals(syntheticClip):
    video = probeVideo(syntheticClip)
    reserved = [{"sourceId": "videoX", "sha256": video["sha256"],
                 "permittedIntervals": [{"matchId": "match12", "startFrame": 2, "endFrame": 8}]}]
    assert checkReservedVideo(video, 2, 8, reserved) == {"sourceId": "videoX", "matchId": "match12"}
    for start, end in ((0, 8), (2, 9), (2, None)):
        with pytest.raises(ValueError, match="reserved test"):
            checkReservedVideo(video, start, end, reserved)
    assert checkReservedVideo(video, 0, None, [{**reserved[0], "sha256": "0" * 64}]) is None


def testTimingConvertsFrameCountsThroughSeconds():
    settings = loadVideoConfig(Path("configs/video/videoAnalysis.yaml"))
    assert clipTiming(settings, 30)["clip"] == {"holdFrames": 6, "switchFrames": 3, "maxGapFrames": 15,
                                                "splitMinVotes": 15, "minOverflowFrames": 15}
    assert clipTiming(settings, 25)["clip"] == {"holdFrames": 5, "switchFrames": 3, "maxGapFrames": 13,
                                                "splitMinVotes": 13, "minOverflowFrames": 13}
    timing = clipTiming(settings, 60)
    assert timing["clip"] == {"holdFrames": 12, "switchFrames": 6, "maxGapFrames": 30, "splitMinVotes": 30,
                             "minOverflowFrames": 30}
    assert timing["possession"]["framesPerSecond"] == 60 and timing["possession"]["switchFrames"] == 6
    assert timing["teamAssignment"]["trackRules"]["splitMinVotes"] == 30
    assert settings["teamAssignment"]["trackRules"]["splitMinVotes"] == 15


def testReservedVideosMatchTheRegisteredTestMatches():
    manifestPath = Path("data/raw/sourceManifest.json")
    if not manifestPath.is_file():
        pytest.skip("The local raw source manifest is not available.")
    manifest = json.loads(manifestPath.read_text(encoding="utf-8"))
    splits = yaml.safe_load(Path("configs/splits.yaml").read_text(encoding="utf-8"))["assignments"]
    hashes = {item["sourceId"]: item["sha256"] for item in manifest["artifacts"] if item["role"] == "videos"}
    expected = []
    for video in manifest["catalog"]["ownVideos"]:
        intervals = video["reviewedIntervals"]
        if any(splits[interval["matchId"]] == "test" for interval in intervals):
            expected.append({"sourceId": video["videoId"], "sha256": hashes[video["videoId"]],
                             "permittedIntervals": [{key: interval[key] for key in ("matchId", "startFrame", "endFrame")}
                                                    for interval in intervals if splits[interval["matchId"]] != "test"]})
    configured = loadVideoConfig(Path("configs/video/videoAnalysis.yaml"))["video"]["reservedVideos"]
    assert configured == expected
