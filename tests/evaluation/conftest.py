from pathlib import Path

import pytest

from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.evaluationData import writeJsonLines
from futsal.evaluation.evaluationRun import sealEvaluation

detailedClasses = ["ball", "outfieldPlayerTeamA", "outfieldPlayerTeamB", "goalkeeperTeamA", "goalkeeperTeamB"]


def frameReference(frame):
    return {"recordId": f"video:{frame}", "imageSha256": f"image-{frame}", "frameIndex": frame,
            "segmentId": "segment", "sourceId": "video", "matchId": "match01", "dimensions": [1000, 1000],
            "targets": []}


def athleteBox(x):
    return [x - 10, 400, x + 10, 500]


def ballBox(x):
    return [x - 3, 492, x + 3, 498]


def sealTracking(root, label, classes, references, detections, tracker="botsort"):
    condition = f"{label}_{tracker}"
    path = Path("evidence/conditions") / condition
    (root / path).mkdir(parents=True)
    writeJsonLines(root / path / "predictions.jsonl", [{**ref, "detections": items}
                                                       for ref, items in zip(references, detections, strict=True)])
    selection = {"classes": classes, "taskId": label, "references": references,
                 "segments": [{"segmentId": "segment", "matchId": "match01", "internalCutsStatus": "pending"}]}
    writeJson(root / "evidence/selection.json", selection)
    sealEvaluation(root, {"kind": "trackingComparison", "status": "completed", "testEvaluated": False,
                          "selectionEvidence": selection, "campaignId": f"{label}Campaign",
                          "conditions": [{"conditionId": condition, "tracker": tracker, "status": "completed",
                                          "label": label, "evidenceDirectory": path.as_posix()}],
                          "models": {label: {"checkpointSha256": f"{label}Checkpoint"}},
                          "protocol": {"detectorConfidence": 0.1, "operationalConfidence": 0.25,
                                       "maxDetections": 300}})


def contractId(root):
    return readJson(root / "evaluationContract.json")["contractId"]


def sealStage(root, taskId, classes, references, targets, detections):
    """A completed validation-only runValidation archive with one stage."""
    evidence = Path("evidence") / taskId
    (root / evidence).mkdir(parents=True)
    writeJsonLines(root / evidence / "references.jsonl",
                   [{**ref, "targets": items} for ref, items in zip(references, targets, strict=True)])
    writeJsonLines(root / evidence / "predictions.jsonl",
                   [{**ref, "detections": items} for ref, items in zip(references, detections, strict=True)])
    sealEvaluation(root, {"kind": "runValidation", "status": "completed", "testEvaluated": False,
                          "trainingRunId": f"{taskId}Run", "protocol": {"operationalConfidence": 0.25},
                          "stages": [{"status": "completed", "classes": classes, "taskId": taskId,
                                      "evidenceDirectory": evidence.as_posix()}]})


@pytest.fixture
def possessionInputs(tmp_path, monkeypatch):
    """Ten frames: team A has the ball, then team B; the ball record of frame 9 is missing.

    The predicted ball of frame 4 is below the confidence threshold, and the reference keeps
    possession with team A one frame longer than the prediction.
    """
    monkeypatch.setattr("futsal.evaluation.possessionRun.snapshotCode", lambda _: {"files": []})
    roots = {name: tmp_path / name for name in ("tracking", "ball", "ballEvaluation", "detailed", "features", "teams")}
    references = [frameReference(frame) for frame in range(10)]
    players = [[{"trackId": trackId, "classId": 0, "className": "player", "confidence": 0.9, "box": athleteBox(x)}
                for trackId, x in ((1, 100), (2, 300), (3, 600))] for _ in references]
    sealTracking(roots["tracking"], "player", ["player"], references, players)

    ballX = [100] * 5 + [300] * 4
    balls = [[{"classId": 0, "className": "ball", "confidence": 0.2 if frame == 4 else 0.6, "box": ballBox(x)}]
             for frame, x in enumerate(ballX)]
    sealTracking(roots["ball"], "ball", ["ball"], references[:9], balls, tracker="detector")
    sealStage(roots["ballEvaluation"], "ballOnly", ["ball"], references[:9], [[] for _ in balls], balls)

    targets = [[{"annotationIndex": 0, "className": "ball", "box": ballBox(100 if frame < 6 else 300)},
                {"annotationIndex": 1, "className": "outfieldPlayerTeamA", "box": athleteBox(100)},
                {"annotationIndex": 2, "className": "goalkeeperTeamB", "box": athleteBox(300)}]
               for frame in range(10)]
    detailed = roots["detailed"]
    sealStage(detailed, "detailedObjects", detailedClasses, references, targets, [[] for _ in references])

    features, teams = roots["features"], roots["teams"]
    (features / "evidence").mkdir(parents=True)
    writeJsonLines(features / "evidence/crops.jsonl", [])
    sealEvaluation(features, {"kind": "teamFeatures", "status": "completed", "testEvaluated": False,
                              "inputs": {"tracking": {"contractId": contractId(roots["tracking"]),
                                                      "conditionId": "player_botsort"}}})
    (teams / "evidence").mkdir(parents=True)
    writeJsonLines(teams / "evidence/trackAssignments.jsonl", [
        {"recordId": ref["recordId"], "segmentId": "segment", "trackId": trackId, "className": className,
         "role": "outfield"}
        for ref in references for trackId, className in ((1, "outfieldPlayerTeamA"), (2, "outfieldPlayerTeamB"))])
    writeJson(teams / "evidence/trackMatches.json", {"match01": {"outfieldNaming": {"source": "homography"}}})
    sealEvaluation(teams, {"kind": "teamEvaluation", "status": "completed", "testEvaluated": False,
                           "aggregations": ["detection", "track"],
                           "inputs": {"features": {"contractId": contractId(features)},
                                      "homography": {"contractId": "homography"},
                                      "references": {"contractId": contractId(detailed)}}})
    return roots
