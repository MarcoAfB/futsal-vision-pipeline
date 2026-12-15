import csv

import pytest

from futsal.cli import main
from futsal.datasets.datasetFiles import readJson
from futsal.evaluation.evaluationData import readJsonLines
from futsal.video.frameInference import appearanceEmbedder
from futsal.video.videoAnalysis import analyzeVideo, loadAnalysis, renderAnalysis
from futsal.video.videoConfig import loadVideoConfig
from futsal.video.videoRendering import parseLayers
from futsal.video.videoSource import readFrames

# Frames 4 and 5 of the scenario show only three court landmarks.
sparseCourtFrames = {4, 5}


@pytest.fixture
def analyse(syntheticClip, videoConfigPath, fakeDetectors):
    embed, _ = appearanceEmbedder(loadVideoConfig(videoConfigPath), "cpu")

    def run(outputDir, **options):
        return analyzeVideo(syntheticClip, outputDir, configPath=videoConfigPath,
                            detectors=fakeDetectors(options.get("startFrame", 0)), embed=embed,
                            progress=lambda message: None, **options)
    return run


def readCsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def testClipAnalysisAssignsTeamsMeasuresStatisticsAndRenders(analyse, syntheticClip, tmp_path):
    outputDir = tmp_path / "analysis"
    state = analyse(outputDir)
    assert state["status"] == "completed" and state["testEvaluated"] is False
    loadAnalysis(outputDir)
    summary = readJson(outputDir / "evidence/summary.json")
    assert summary["frames"]["frames"] == 12 and summary["frames"]["crops"] == 72
    assert summary["geometry"]["ownStatuses"] == {"verified": 10, "rejected": 2}
    geometry = readJsonLines(outputDir / "evidence/geometry.jsonl")
    assert [row["positionSource"] for row in geometry if row["frameIndex"] in sparseCourtFrames] == ["fill", "fill"]
    assert summary["teams"]["status"] == "assigned"
    tracks = {row["trackId"]: row for row in readCsv(outputDir / "evidence/tracks.csv")}
    assert {trackId: tracks[trackId]["teamClass"] for trackId in tracks} == {
        "1": "outfieldPlayerTeamA", "2": "outfieldPlayerTeamA", "3": "outfieldPlayerTeamA",
        "4": "outfieldPlayerTeamB", "5": "outfieldPlayerTeamB", "6": "outfieldPlayerTeamB"}
    # Every player moves 0.1 m per frame along the court length, projected through every frame.
    assert float(tracks["1"]["observedDistanceMeters"]) == pytest.approx(1.1, abs=1e-6)
    assert summary["possession"]["smoothed"]["teamAShare"] == 1.0
    assert summary["possession"]["rawStates"] == {"teamA": 12}
    assert summary["teamShape"]["A"]["shapeFrames"] == 12
    overlays = readJsonLines(outputDir / "evidence/overlays.jsonl")
    assert overlays[0]["possessorTrackId"] == 1 and len(overlays[0]["positions"]) == 6
    assert len(list(readFrames(outputDir / "annotated.mp4"))) == 12

    rendered = renderAnalysis(outputDir, syntheticClip, tmp_path / "all.mp4", parseLayers("all"), outputScale=0.5,
                              progress=lambda message: None)
    assert rendered["frames"] == 12 and rendered["layers"] == list(parseLayers("all"))
    first = next(readFrames(tmp_path / "all.mp4"))[1]
    assert first.shape[:2] == (180, 320)


def testFrameRangeAndRefusals(analyse, syntheticClip, tmp_path):
    state = analyse(tmp_path / "range", startFrame=3, endFrame=9, layers=())
    assert state["frames"]["first"] == 3 and state["frames"]["last"] == 9
    assert not (tmp_path / "range" / "annotated.mp4").exists()
    other = tmp_path / "other.mp4"
    other.write_bytes(syntheticClip.read_bytes() + b"\0")
    with pytest.raises(ValueError, match="not the one"):
        renderAnalysis(tmp_path / "range", other, tmp_path / "x.mp4", ("boxes",), progress=lambda message: None)
    with pytest.raises(ValueError, match="new directory"):
        analyse(tmp_path / "range")


def testReportDescribesTheClip(analyse, tmp_path):
    pytest.importorskip("matplotlib")
    from futsal.reporting.videoReport import writeVideoReport

    analyse(tmp_path / "analysis", layers=())
    report = writeVideoReport(tmp_path / "analysis").read_text(encoding="utf-8")
    assert "Team A share of smoothed team possession: 100.0%" in report
    assert (tmp_path / "analysis/report/figures/possession.png").is_file()


def testLayersAndCommandLineValidation(capsys):
    assert parseLayers("none") == () and parseLayers("ball, boxes,ball") == ("ball", "boxes")
    with pytest.raises(ValueError, match="Unknown"):
        parseLayers("boxes,shadows")
    with pytest.raises(SystemExit) as raised:
        main(["analyzeVideo", "--video", "missing.mp4", "--outputDir", "out", "--ballCheckpoint", "b.pt",
              "--playerCheckpoint", "p.pt", "--courtCheckpoint", "c.pt", "--layers", "shadows"])
    assert raised.value.code == 2 and "Unknown" in capsys.readouterr().err
