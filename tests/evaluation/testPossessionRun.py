import csv
from pathlib import Path

import pytest

from futsal.datasets.datasetFiles import readJson
from futsal.evaluation.evaluationData import readJsonLines, writeJsonLines
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.possessionRun import measurePossession
from futsal.reporting.researchReport import verifyEvaluation

config = Path("configs/evaluation/possession.yaml")


def measure(roots, output, withReferences=True, **ball):
    ball = ball or {"ballEvaluationDir": roots["ballEvaluation"]}
    return measurePossession(roots["tracking"], "player_botsort", roots["features"], roots["teams"], output, config,
                             referenceEvaluationDir=roots["detailed"] if withReferences else None, **ball)


def csvRows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def testPossessionComparesSmoothedTeamSharesWithReferences(possessionInputs, tmp_path):
    output = tmp_path / "output"
    state = measure(possessionInputs, output)
    assert verifyEvaluation(output)[0]["kind"] == "possession" and state["testEvaluated"] is False
    assert state["inputs"]["ball"]["taskId"] == "ballOnly" and state["method"]["ballConfidence"] == 0.25
    assert state["method"]["frameCount"] == 9
    frames = csvRows(output / "evidence/frames.csv")
    assert [row["predictedState"] for row in frames] == ["teamA"] * 4 + ["noBall"] + ["teamB"] * 4
    assert [row["predictedSmoothed"] for row in frames] == ["teamA"] * 5 + ["teamB"] * 4
    assert [row["referenceSmoothed"] for row in frames] == ["teamA"] * 6 + ["teamB"] * 3
    assert frames[0]["predictedTrackId"] == "1" and frames[0]["seconds"] == "0.0"
    assert frames[1]["seconds"] == str(1 / 30)

    summary = readJson(output / "evidence/summary.json")
    assert summary["excludedFrames"] == {"noBallRecord": 1}
    match = summary["byMatch"]["match01"]
    predicted = match["sources"]["predicted"]
    assert predicted["raw"]["teamAShare"] == 0.5 and predicted["smoothed"]["teamAShare"] == pytest.approx(5 / 9)
    assert (predicted["spells"], predicted["switches"]) == (2, 1)
    comparison = match["comparison"]["predicted"]
    assert comparison["teamAShareError"] == pytest.approx(1 / 9)
    assert comparison["swappedTeamAShareError"] == pytest.approx(abs(4 / 9 - 6 / 9))
    assert comparison["smoothedAgreement"] == pytest.approx(8 / 9)
    assert match["comparison"]["referenceBallPredictedAthletes"]["teamAShareError"] == 0
    spells = csvRows(output / "evidence/spells.csv")
    assert [(row["source"], row["team"], row["startFrame"], row["endFrame"]) for row in spells
            if row["source"] in ("predicted", "reference")] == [
        ("predicted", "teamA", "0", "4"), ("predicted", "teamB", "5", "8"),
        ("reference", "teamA", "0", "5"), ("reference", "teamB", "6", "8")]


def testPossessionWithoutReferencesKeepsOnlyPredictions(possessionInputs, tmp_path):
    output = tmp_path / "output"
    state = measure(possessionInputs, output, withReferences=False)
    assert state["method"]["sources"] == ["predicted"] and "references" not in state["inputs"]
    match = readJson(output / "evidence/summary.json")["byMatch"]["match01"]
    assert match["comparison"] is None and set(match["sources"]) == {"predicted"}


def testPossessionAcceptsABallTrackingConditionWithTheSameStates(possessionInputs, tmp_path):
    measure(possessionInputs, tmp_path / "fromEvaluation")
    state = measure(possessionInputs, tmp_path / "fromTracking", ballTrackingDir=possessionInputs["ball"],
                    ballCondition="ball_detector")
    assert state["inputs"]["ball"]["conditionId"] == "ball_detector"
    assert csvRows(tmp_path / "fromTracking/evidence/frames.csv") ==         csvRows(tmp_path / "fromEvaluation/evidence/frames.csv")


def testPossessionRefusesBallSourcesWithoutBallsOrBothSources(possessionInputs, tmp_path):
    with pytest.raises(ValueError, match="no ball class"):
        measure(possessionInputs, tmp_path / "output", ballTrackingDir=possessionInputs["tracking"],
                ballCondition="player_botsort")
    with pytest.raises(ValueError, match="not both"):
        measure(possessionInputs, tmp_path / "output", ballEvaluationDir=possessionInputs["ballEvaluation"],
                ballTrackingDir=possessionInputs["ball"], ballCondition="ball_detector")


def testPossessionRefusesReferencesOtherThanTheTeamEvaluation(possessionInputs, tmp_path):
    teams = possessionInputs["teams"]
    state = readJson(teams / "evaluation.json")
    state["inputs"]["references"]["contractId"] = "another"
    sealEvaluation(teams, state)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="different detailed references"):
        measure(possessionInputs, output)
    assert not output.exists()


def testPossessionRefusesMisalignedBallFrames(possessionInputs, tmp_path):
    ball = possessionInputs["ballEvaluation"]
    path = ball / "evidence/ballOnly/references.jsonl"
    rows = readJsonLines(path)
    rows[2]["imageSha256"] = "changed"
    writeJsonLines(path, rows)
    sealEvaluation(ball, readJson(ball / "evaluation.json"))
    with pytest.raises(ValueError, match="frames disagree for video:2"):
        measure(possessionInputs, tmp_path / "output")
