import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize("script,stem", [("runBallTraining.py", "ballMixed"), ("runPlayerTraining.py", "playerMixed"),
                                         ("runBallPlayerTraining.py", "ballPlayerMixed")])
def testMixedLaunchersForwardSeedAndNameCampaignAfterIt(script, stem, monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(stem, Path("scripts") / script)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    calls = []
    monkeypatch.setattr(launcher, "trainCampaign", lambda *a, **kw: calls.append(kw) or 0)
    arguments = ["train", "--workDir", str(tmp_path), "--datasetDir", str(tmp_path / "view"),
                 "--mediaStoreDir", str(tmp_path / "store"), "--modelSizes", "m"]
    assert launcher.main(arguments) == 0
    assert launcher.main([*arguments, "--seed", "43"]) == 0
    assert calls[0]["seed"] is None and calls[0]["campaignDir"].name.startswith(f"{stem}AllSizesSeed42_")
    assert calls[1]["seed"] == 43 and calls[1]["campaignDir"].name.startswith(f"{stem}AllSizesSeed43_")
    profile = Path("configs/training") / f"{stem}Augmented.yaml"
    assert launcher.main([*arguments, "--seed", "44", "--config", str(profile)]) == 0
    assert calls[2]["configPath"] == profile and calls[2]["seed"] == 44
    assert calls[2]["campaignDir"].name.startswith(f"{stem}AugmentedAllSizesSeed44_")
