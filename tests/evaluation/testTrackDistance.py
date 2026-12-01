from futsal.evaluation.trackDistance import projectPositions


def player(trackId, x, y, confidence=0.25):
    return {"trackId": trackId, "classId": 0, "className": "player", "confidence": confidence,
            "box": [x - 1, y - 2, x + 1, y]}


def homography(status="verified", matrix=None):
    return {"status": status, "courtToImage": [[1, 0, 0], [0, 1, 0], [0, 0, 1]] if matrix is None else matrix}


def testTrackDistanceValidatesCourtBoundsAndProjection():
    court = {"length": 40, "width": 20}
    boxes = [player(1, x, 5)["box"] for x in (41, 43)]
    assert projectPositions(boxes, homography(), 100, court, 2) == [
        ("valid", [41.0, 5.0]), ("outsideCourt", None),
    ]
    for matrix in ([[1, 0, 0], [0, 1, 0], [0, 0, 0]], [[-1, 0, 0], [0, -1, 0], [0, 0, -1]], [[1]]):
        assert projectPositions(boxes, homography(matrix=matrix), 100, court, 2) == [
            ("invalidProjection", None), ("invalidProjection", None),
        ]
