from collections import Counter

import numpy as np

from futsal.evaluation.homographyMetrics import estimateStatuses, policySource, positionPolicies
from futsal.geometry.homographyInterpolation import (
    checkCandidates,
    fillBrackets,
    interpolateHomography,
)
from futsal.geometry.ptzCamera import estimatePtz, sequenceCamera

cameraFields = ("available", "reasons", "anchors", "decomposed", "centre", "centreMad", "focalRange",
                "anchorAgreement")


def clipFill(rows, position, bracket, court, fillConfig):
    """Checked temporal fill of one non-verified frame between two verified frames of the clip."""
    row, (start, end) = rows[position], (rows[index] for index in bracket)
    fraction = (row["frameIndex"] - start["frameIndex"]) / (end["frameIndex"] - start["frameIndex"])
    fill = {"status": "fillRejected", "reasons": [], "gapFrames": end["frameIndex"] - start["frameIndex"] - 1,
            "previousRecordId": start["recordId"], "nextRecordId": end["recordId"], "fraction": fraction,
            "courtToImage": None, "check": None}
    matrix, reasons = interpolateHomography(
        np.asarray(start["prediction"]["courtToImage"]), np.asarray(end["prediction"]["courtToImage"]), fraction,
        court, row["dimensions"], fillConfig["interpolationGridStepMeters"])
    if matrix is None or reasons:
        return {**fill, "reasons": reasons}
    check = checkCandidates(matrix, row["prediction"]["candidates"], row["dimensions"],
                            fillConfig["candidateToleranceDiagonal"], fillConfig["minCandidateAgreement"])
    status = check.pop("status")
    return {**fill, "status": status, "reasons": ["candidatesDisagree"] if status == "fillRejected" else [],
            "courtToImage": matrix.tolist(), "check": check}


def addFills(rows, court, fillConfig, maxGapFrames):
    brackets = fillBrackets([(row["sourceId"], row["frameIndex"], row["prediction"]["status"] == "verified")
                             for row in rows], maxGapFrames)
    for position, bracket in brackets.items():
        rows[position]["fill"] = clipFill(rows, position, bracket, court, fillConfig)


def addPtz(rows, court, config):
    """One fixed-centre camera for the clip, fitted on its verified frames; estimates for the others."""
    anchors = [row for row in rows if row["prediction"]["status"] == "verified"]
    dimensions = rows[0]["dimensions"]
    camera = sequenceCamera([{key: row["prediction"][key] for key in ("courtToImage", "candidates")}
                             for row in anchors], dimensions, config)
    if camera["available"]:
        for row in rows:
            if row["prediction"]["status"] != "verified":
                row["ptz"] = estimatePtz(camera["centre"], row["prediction"]["candidates"], dimensions,
                                         camera["focalRange"], config)
    return {key: camera[key] for key in cameraFields}


def positionSource(row, policy):
    """Which estimate (prediction, fill or ptz) supplies positions under the policy, or None."""
    return policySource(positionPolicies[policy], estimateStatuses(row))


def clipGeometry(frames, court, settings, timing):
    """Homography rows of the clip: own prediction, checked fill and PTZ estimate per frame."""
    rows = [{**{key: frame[key] for key in ("recordId", "matchId", "sourceId", "segmentId", "frameIndex",
                                            "dimensions")},
             "prediction": frame["homography"], "fill": None, "ptz": None} for frame in frames]
    statuses = positionPolicies[settings["video"]["positionPolicy"]]
    camera = None
    if any(status.startswith("interpolated") for status in statuses):
        addFills(rows, court, settings["homographyFill"], timing["clip"]["maxGapFrames"])
    if any(status.startswith("ptz") for status in statuses):
        camera = addPtz(rows, court, {**settings["homography"], **settings["ptzCamera"]})
    policy = settings["video"]["positionPolicy"]
    for row in rows:
        row["positionSource"] = positionSource(row, policy)
    summary = {"policy": policy, "statuses": list(statuses), "camera": camera,
               "ownStatuses": dict(Counter(row["prediction"]["status"] for row in rows)),
               "positionSources": dict(Counter(str(row["positionSource"]) for row in rows)),
               "fillStatuses": dict(Counter(row["fill"]["status"] for row in rows if row["fill"])),
               "ptzStatuses": dict(Counter(row["ptz"]["status"] for row in rows if row["ptz"]))}
    return rows, summary
