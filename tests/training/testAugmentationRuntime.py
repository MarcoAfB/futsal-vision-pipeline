from types import SimpleNamespace

import numpy as np
import pytest
from ultralytics.data.augment import Albumentations, Compose, RandomFlip
from ultralytics.utils.instance import Instances

from futsal.training.augmentationPolicy import augmentationKeys
from futsal.training.augmentationRuntime import (
    OriginGatedTransforms,
    SideSwapFlip,
    installTrainingTransforms,
    replaceHorizontalFlip,
    requireInactiveAlbumentations,
)


def sample():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, 0] = 255
    return {"img": image, "cls": np.array([[0.0], [2.0]], dtype=np.float32),
            "instances": Instances(np.array([[0.2, 0.5, 0.1, 0.1], [0.5, 0.5, 0.2, 0.2]], dtype=np.float32),
                                   segments=np.zeros((0, 1000, 2), dtype=np.float32))}


def testSideSwapFlipMirrorsImageBoxesAndClasses():
    flipped = SideSwapFlip(1.0, [1, 0, 2])(sample())
    assert (flipped["img"][:, -1] == 255).all() and (flipped["img"][:, 0] == 0).all()
    assert flipped["instances"].bboxes[:, 0] == pytest.approx([0.8, 0.5])
    assert flipped["cls"].ravel().tolist() == [1.0, 2.0]


def testSideSwapFlipWithoutFlipKeepsSample():
    original = sample()
    kept = SideSwapFlip(0.0, [1, 0, 2])(sample())
    assert (kept["img"] == original["img"]).all()
    assert kept["cls"].ravel().tolist() == [0.0, 2.0]
    assert kept["instances"].bboxes[:, 0] == pytest.approx([0.2, 0.5])


def testOriginGateSendsExemptFilesToThePlainPipeline():
    gate = OriginGatedTransforms(lambda labels: "augmented", lambda labels: "plain", {"synthetic.png"})
    assert gate({"im_file": "synthetic.png"}) == "plain"
    assert gate({"im_file": "own.jpg"}) == "augmented"


def testHorizontalFlipIsReplacedOnce():
    transforms = Compose([RandomFlip(direction="vertical", p=0.0), RandomFlip(direction="horizontal", p=0.5)])
    replacement = SideSwapFlip(0.5, [0])
    replaceHorizontalFlip(transforms, replacement)
    assert transforms.transforms[1] is replacement and transforms.transforms[0].direction == "vertical"
    with pytest.raises(ValueError, match="exactly one native horizontal flip"):
        replaceHorizontalFlip(Compose([RandomFlip(direction="vertical", p=0.0)]), replacement)


def testActiveAlbumentationsIsRejected():
    step = Albumentations(p=1.0)
    requireInactiveAlbumentations(Compose([step]))
    step.transform = object()
    with pytest.raises(ValueError, match="undeclared training augmentations"):
        requireInactiveAlbumentations(Compose([step]))


def testObjectPolicyKeepsTheNativeClassPreservingFlip():
    nativeFlip = RandomFlip(direction="horizontal", p=0.5)
    labels = [{"im_file": f"{name}.jpg", "recordId": name} for name in ("own", "public")]
    dataset = SimpleNamespace(transforms=Compose([nativeFlip]), labels=labels,
                              build_transforms=lambda hyp: lambda sample: "plain")
    args = SimpleNamespace(**dict.fromkeys(augmentationKeys, 0.0), hsv_h=0.015, hsv_s=0.7, hsv_v=0.4,
                           translate=0.1, scale=0.5, fliplr=0.5)
    task = {"classes": ["ball", "player"],
            "training": [{"recordId": "own", "origin": "own"}, {"recordId": "public", "origin": "public"}]}
    config = {"augmentation": {"policy": "objectLight", "exemptOrigins": []}}
    audit = installTrainingTransforms(dataset, args, config, task, lambda label: label["recordId"])
    assert dataset.transforms.augmented.transforms == [nativeFlip] and not dataset.transforms.plainFiles
    assert audit == {"policy": "objectLight", "exemptOrigins": [], "horizontalFlip": "classPreserving",
                     "values": {"hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4, "translate": 0.1, "scale": 0.5,
                                "fliplr": 0.5},
                     "trainingRecords": 2, "exemptRecords": 0}
