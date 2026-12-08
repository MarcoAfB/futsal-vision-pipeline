import sys

import pytest

from futsal.cli import main
from futsal.reporting.researchReport import verifyEvaluation


@pytest.mark.reportingIntegration
@pytest.mark.parametrize(("command", "figure", "text"), [
    ("measureCourtZones", "figures/match01CommonGeometryZones.svg", "Opponent penalty area"),
    ("measureTeamShape", "figures/match01Shape.svg", "Median centroid error"),
])
def testCourtStatisticsCliDrawFiguresAndReplayReports(heatmapArchive, tmp_path, monkeypatch, command, figure, text):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    output, replay = tmp_path / "output", tmp_path / "replay"
    assert main([command, "--heatmapEvaluationDir", str(heatmapArchive), "--outputDir", str(output)]) == 0
    assert text in (output / "report.md").read_text(encoding="utf-8") and (output / figure).is_file()
    assert main(["reportRun", "--evaluationDir", str(output), "--outputDir", str(replay)]) == 0
    assert (output / "report.md").read_bytes() == (replay / "report.md").read_bytes()
    assert verifyEvaluation(replay)[1] == verifyEvaluation(output)[1]
