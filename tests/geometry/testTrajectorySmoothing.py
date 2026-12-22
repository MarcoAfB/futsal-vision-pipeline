from pathlib import Path

import numpy as np
import pytest

from futsal.geometry.trajectorySmoothing import loadSmoothingConfig, savitzkyGolay, smoothTrack

config = {"schemaVersion": 1, "framesPerSecond": 30, "windowFrames": 15, "polynomialOrder": 2,
          "minWindowFrames": 5, "maxSpeedMetersPerSecond": 10.0}


def track(points, frames=None, statuses=None):
    frames = range(len(points)) if frames is None else frames
    return [{"frameIndex": frame, "positionStatus": "valid" if statuses is None else statuses[index],
             "courtXMeters": x, "courtYMeters": y}
            for index, (frame, (x, y)) in enumerate(zip(frames, points, strict=True))]


def positions(rows):
    return np.asarray([(row["courtXMeters"], row["courtYMeters"]) for row in rows], dtype=float)


def testQuadraticPathIsReproducedIncludingTheEdges():
    t = np.arange(40, dtype=float) / 30
    path = np.column_stack([3 + 4 * t + 2 * t ** 2, 10 - 1.5 * t])

    assert np.allclose(savitzkyGolay(path, 15, 2), path, atol=1e-9)


def testAlternatingJitterIsReducedAroundAStraightRun():
    t = np.arange(30, dtype=float)
    truth = np.column_stack([5 + 0.2 * t, np.full(30, 8.0)])
    noisy = truth + np.column_stack([0.4 * (-1) ** t, np.zeros(30)])
    rows = track(noisy)

    assert smoothTrack(rows, config) == 0
    errors = np.linalg.norm(positions(rows) - truth, axis=1)
    assert errors[7:-7].max() < 0.05 < errors.max() <= 0.4
    assert {row["smoothing"] for row in rows} == {"smoothed"}
    assert rows[3]["rawCourtXMeters"] == noisy[3, 0]


def testIsolatedJumpIsGatedAndSplitsTheRun():
    points = [(10 + 0.1 * index, 5.0) for index in range(20)]
    points[9] = (15.1, 5.0)
    rows = track(points)

    assert smoothTrack(rows, config) == 1
    assert rows[9]["positionStatus"] == "implausiblePosition" and rows[9]["courtXMeters"] is None
    assert rows[9]["rawCourtXMeters"] == 15.1 and rows[9]["smoothing"] is None
    assert np.allclose(positions(rows[:9])[:, 0], [10 + 0.1 * index for index in range(9)])
    assert np.allclose(positions(rows[10:])[:, 0], [10 + 0.1 * index for index in range(10, 20)])


def testShortRunsStayRawAndOddWindowsShrinkToTheRun():
    jitter = [(1.0, 1.0), (1.3, 1.0), (1.0, 1.0), (1.3, 1.0)]
    rows = track(jitter + [(9.0 + 0.3 * (index % 2), 3.0) for index in range(6)],
                 frames=[0, 1, 2, 3, 10, 11, 12, 13, 14, 15])

    smoothTrack(rows, config)
    assert [row["smoothing"] for row in rows[:4]] == ["shortFragment"] * 4
    assert positions(rows[:4]).tolist() == [list(point) for point in jitter]
    assert {row["smoothing"] for row in rows[4:]} == {"smoothed"}
    assert np.ptp(positions(rows[5:8])[:, 0]) < 0.3


def testInvalidPositionsAreLeftAloneAndSplitRuns():
    statuses = ["valid"] * 6 + ["outsideCourt"] + ["valid"] * 6
    points = [(float(index), 2.0) if status == "valid" else (None, None)
              for index, status in enumerate(statuses)]
    rows = track(points, statuses=statuses)

    smoothTrack(rows, config)
    assert rows[6]["positionStatus"] == "outsideCourt" and rows[6]["smoothing"] is None
    assert np.allclose(positions(rows[:6])[:, 0], range(6))


@pytest.mark.parametrize(("field", "value"), [("windowFrames", 14), ("polynomialOrder", 5), ("windowFrames", 3),
                                              ("maxSpeedMetersPerSecond", 0), ("framesPerSecond", '"30"'),
                                              ("extra", 1)])
def testConfigurationRejectsInvalidValues(tmp_path, field, value):
    path = tmp_path / "smoothing.yaml"
    path.write_text("\n".join(f"{key}: {item}" for key, item in {**config, field: value}.items()), encoding="utf-8")
    with pytest.raises(ValueError):
        loadSmoothingConfig(path)


def testRepositoryConfigurationLoads():
    loaded, evidence = loadSmoothingConfig(Path("configs/evaluation/trajectorySmoothing.yaml"))
    assert loaded == config and len(evidence["sha256"]) == 64
