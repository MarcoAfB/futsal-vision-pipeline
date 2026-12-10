import copy
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("courtSeeds", Path("scripts") / "courtSeeds.py")
courtSeeds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(courtSeeds)

reference = {"seed": 42, "modelSize": "m", "sourcePolicy": "realWithSyntheticCourt",
             "augmentation": {"policy": "courtSideSwapLight", "exemptOrigins": ["synthetic"]},
             "checkpointSelection": {"metric": "pointSuccessMacro", "confidence": 0.25, "tolerance": 0.01},
             "parameters": {"lr0": 0.001, "batch": 4, "imgsz": 960}}


def testReplicateMayDifferOnlyBySeed():
    assert courtSeeds.replicateDifferences(reference, {**copy.deepcopy(reference), "seed": 44}) == []


@pytest.mark.parametrize("path,value", [(("parameters", "lr0"), 0.01), (("augmentation", "policy"), "none"),
                                        (("checkpointSelection", "metric"), "boxMap50To95")])
def testReplicateRejectsAnyOtherProfileChange(path, value):
    candidate = copy.deepcopy(reference)
    candidate[path[0]][path[1]] = value
    assert courtSeeds.replicateDifferences(reference, candidate) == [".".join(path)]


def testReplicateRejectsAMissingField():
    candidate = {key: value for key, value in reference.items() if key != "augmentation"}
    assert courtSeeds.replicateDifferences(reference, candidate) == ["augmentation"]


def writeJson(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def testRunStateDecidesHowAQueueResumes(tmp_path):
    run, report = tmp_path / "run", tmp_path / "report"
    assert courtSeeds.runState(run, report) == "train"
    writeJson(run / "run.json", {"status": "running"})
    assert courtSeeds.runState(run, report) == "stop"
    writeJson(run / "run.json", {"status": "completed"})
    writeJson(report / "runValidation-1/reportState.json", {"evaluationStatus": "failed"})
    assert courtSeeds.runState(run, report) == "evaluate"
    writeJson(report / "runValidation-2/reportState.json", {"evaluationStatus": "completed"})
    assert courtSeeds.runState(run, report) == "done"
