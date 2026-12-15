from pathlib import Path

import pytest
import yaml

from futsal.geometry.courtModel import landmarkCoordinates, landmarkNames
from futsal.training.augmentationPolicy import mirroredClassIndices
from futsal.training.trainingConfig import checkpointSelectionCriterion, loadTrainingConfig

augmentedProfile = Path("configs/training/courtPointsMAugmented.yaml")
recipe = yaml.safe_load(Path("configs/separatedDetection.yaml").read_text(encoding="utf-8"))


def loadModified(tmp_path, change, profile=augmentedProfile):
    config = yaml.safe_load(profile.read_text(encoding="utf-8"))
    change(config)
    path = tmp_path / "profile.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return loadTrainingConfig(path, recipe)


def testAugmentedProfileDeclaresPolicyAndPointSelection():
    config = loadTrainingConfig(augmentedProfile, recipe)
    assert config["augmentation"] == {"policy": "courtSideSwapLight", "exemptOrigins": ["synthetic"]}
    assert config["parameters"]["fliplr"] == 0.5 and config["parameters"]["mosaic"] == 0.0
    assert checkpointSelectionCriterion(config) == "nativeValidationPointSuccessMacro"
    assert checkpointSelectionCriterion(loadTrainingConfig("configs/training/courtPoints.yaml", recipe)) == \
        "nativeValidationMap50To95"


@pytest.mark.parametrize("change,message", [
    (lambda c: c["parameters"].update(mosaic=1.0), "mosaic is not enabled"),
    (lambda c: c["parameters"].update(flipud=0.5), "flipud is not enabled"),
    (lambda c: c["parameters"].update(degrees=45.0), "degrees must be within"),
    (lambda c: c["parameters"].update(hsv_s=-0.1), "hsv_s must be within"),
    (lambda c: c["augmentation"].update(policy="heavy"), "Unknown augmentation policy"),
    (lambda c: c["augmentation"].update(exemptOrigins=["own"]), "exemptOrigins"),
    (lambda c: c.pop("augmentation"), "must be disabled without an augmentation policy"),
    (lambda c: c["checkpointSelection"].update(metric="pointSuccessMicro"), "pointSuccessMacro"),
    (lambda c: c["checkpointSelection"].update(confidence=1.0), "confidence must be in"),
])
def testInvalidAugmentationOrSelectionIsRejected(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        loadModified(tmp_path, change)


def testPolicyAndPointSelectionAreRestrictedToCourtPoints(tmp_path):
    def objectStage(config):
        config["stages"] = [{"taskId": "detailedObjects", "epochs": 100}]

    with pytest.raises(ValueError, match="courtSideSwapLight supports only independent training of courtPoints"):
        loadModified(tmp_path, objectStage)
    with pytest.raises(ValueError, match="Point-based checkpoint selection is supported only"):
        loadModified(tmp_path, objectStage, Path("configs/training/courtPointsMPointSelection.yaml"))


@pytest.mark.parametrize("stem,taskId", [("ballPlayer", "ballPlayer"), ("ball", "ballOnly"), ("player", "playerOnly")])
def testAugmentedMixedProfilesDeclareObjectLight(stem, taskId):
    mixedRecipe = yaml.safe_load(Path(f"configs/{stem}Mixed.yaml").read_text(encoding="utf-8"))
    augmented = loadTrainingConfig(f"configs/training/{stem}MixedAugmented.yaml", mixedRecipe)
    plain = loadTrainingConfig(f"configs/training/{stem}Mixed.yaml", mixedRecipe)
    assert augmented["augmentation"] == {"policy": "objectLight", "exemptOrigins": []}
    assert augmented["stages"] == plain["stages"] == [{"taskId": taskId, "epochs": 100}]
    changed = {key for key in plain["parameters"] if augmented["parameters"][key] != plain["parameters"][key]}
    assert changed == {"hsv_h", "hsv_s", "hsv_v", "translate", "scale", "fliplr"}
    assert {key: value for key, value in augmented.items() if key not in {"augmentation", "parameters"}} == \
        {key: value for key, value in plain.items() if key != "parameters"}


def testObjectPolicyRejectsCourtTrainingAndUndeclaredKeys(tmp_path):
    objectProfile = Path("configs/training/ballMixedAugmented.yaml")
    ballRecipe = yaml.safe_load(Path("configs/ballMixed.yaml").read_text(encoding="utf-8"))

    def loadObject(change):
        config = yaml.safe_load(objectProfile.read_text(encoding="utf-8"))
        change(config)
        path = tmp_path / "objectProfile.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        return loadTrainingConfig(path, ballRecipe)

    with pytest.raises(ValueError, match="mosaic is not enabled by policy objectLight"):
        loadObject(lambda c: c["parameters"].update(mosaic=1.0))
    with pytest.raises(ValueError, match="degrees is not enabled by policy objectLight"):
        loadObject(lambda c: c["parameters"].update(degrees=3.0))
    with pytest.raises(ValueError, match="courtSideSwapLight supports only independent training of courtPoints"):
        loadObject(lambda c: c["augmentation"].update(policy="courtSideSwapLight"))
    with pytest.raises(ValueError, match="objectLight supports only independent training of ballOnly"):
        loadModified(tmp_path, lambda c: c["augmentation"].update(policy="objectLight"))


def testMirrorMapMatchesTheGeometricMirrorOfTheCourt():
    length, width = 40.0, 20.0
    coordinates = landmarkCoordinates(length, width, {"goalWidth": 3.0, "penaltyDistance": 6.0,
                                                      "secondPenaltyDistance": 10.0, "centerCircleRadius": 3.0,
                                                      "substitutionZoneOffset": 5.0, "substitutionZoneLength": 5.0})
    names = list(landmarkNames)
    mirrored = mirroredClassIndices(names)
    for index, name in enumerate(names):
        x, y = coordinates[name]
        assert coordinates[names[mirrored[index]]] == pytest.approx((length - x, y))
    assert [mirrored[target] for target in mirrored] == list(range(len(names)))
    assert names[mirrored[names.index("lowerGoalpostSideA")]] == "lowerGoalpostSideB"
    assert names[mirrored[names.index("substitutionPoint2")]] == "substitutionPoint3"


def testMirrorMapKeepsObjectsAndRejectsIncompleteOrUnknownLandmarks():
    assert mirroredClassIndices(["ball", "outfieldPlayerTeamA", "goalkeeperTeamB"]) == [0, 1, 2]
    with pytest.raises(ValueError, match="missing from the task"):
        mirroredClassIndices(["upperCornerSideA"])
    with pytest.raises(ValueError, match="Unknown court landmark"):
        mirroredClassIndices(["middleCornerSideA"])
