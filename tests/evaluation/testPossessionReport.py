import sys

import pytest

from futsal.cli import main
from futsal.reporting.researchReport import verifyEvaluation


@pytest.mark.reportingIntegration
def testPossessionCliDrawsTimelinesAndReplaysReport(possessionInputs, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    roots, output, replay = possessionInputs, tmp_path / "output", tmp_path / "replay"
    assert main(["measurePossession", "--trackingDir", str(roots["tracking"]), "--condition", "player_botsort",
                 "--teamFeaturesDir", str(roots["features"]), "--teamEvaluationDir", str(roots["teams"]),
                 "--ballEvaluationDir", str(roots["ballEvaluation"]),
                 "--referenceEvaluationDir", str(roots["detailed"]), "--outputDir", str(output)]) == 0
    report = (output / "report.md").read_text(encoding="utf-8")
    assert "match01Possession.png" in report and "Team A share" in report
    assert "Reference" in (output / "figures/match01Possession.svg").read_text(encoding="utf-8")
    assert main(["reportRun", "--evaluationDir", str(output), "--outputDir", str(replay)]) == 0
    assert (output / "report.md").read_bytes() == (replay / "report.md").read_bytes()
    assert verifyEvaluation(replay)[1] == verifyEvaluation(output)[1]
