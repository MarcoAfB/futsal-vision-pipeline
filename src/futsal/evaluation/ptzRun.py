import traceback
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, validateResearchOutput, writeJsonLines
from futsal.evaluation.evaluationRun import saveEvaluation, sealEvaluation
from futsal.evaluation.homographyFillRun import fillP90, parentInputs, policyRates
from futsal.evaluation.homographyMetrics import (
    acceptedMatrix,
    athleteErrors,
    distribution,
    estimateStatuses,
    frameP90,
    geometryOutcome,
    policySource,
    positionPolicies,
    rate,
)
from futsal.evaluation.homographyRun import finiteNumber
from futsal.geometry.courtModel import matchCourt
from futsal.geometry.ptzCamera import estimatePtz, sequenceCamera
from futsal.inventory.catalog import readYaml
from futsal.reporting.researchReport import verifyEvaluation
from futsal.training.trainingRun import snapshotCode, utcNow

ptzFields = {"schemaVersion", "minAnchorFrames", "minAnchorAgreement", "candidateToleranceDiagonal",
             "focalMarginFactor", "focalGridSteps"}
ptzStatuses = ("ptzVerified", "ptzMinimal", "ptzRejected")
cameraFields = ("available", "reasons", "anchors", "decomposed", "centre", "centreMad", "focalRange",
                "anchorAgreement")


def loadPtzConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != ptzFields:
        raise ValueError("Unexpected or missing PTZ camera configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only PTZ camera schemaVersion 1 is supported.")
    for key, minimum in (("minAnchorFrames", 1), ("focalGridSteps", 10)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer of at least {minimum}.")
    for key in ("minAnchorAgreement", "candidateToleranceDiagonal"):
        if not finiteNumber(config[key]) or not 0 < config[key] <= 1:
            raise ValueError(f"{key} must be finite and in (0, 1].")
    if not finiteNumber(config["focalMarginFactor"]) or config["focalMarginFactor"] < 1:
        raise ValueError("focalMarginFactor must be a finite number of at least 1.")
    return config, evidence


def ptzParent(directory):
    root = Path(directory).resolve()
    state, contract = verifyEvaluation(root)
    if state.get("kind") != "homographyEvaluation" or state["status"] != "completed" or \
            state.get("testEvaluated") is not False:
        raise ValueError("PTZ cameras require a completed validation-only homography evaluation.")
    if "ptzCamera" in state:
        raise ValueError("The homography evaluation already has PTZ camera estimates.")
    identity = {"directory": str(root), "contractId": contract["contractId"],
                "evaluationSha256": contract["evaluationSha256"]}
    # A filled parent names its own parent, the evaluation the team assignment was scored with.
    origin = state["inputs"].get("rootHomography") or state["inputs"].get("parentHomography") or identity
    return root, state, identity, origin


def estimateGeometry(estimate, row, reference, court, config):
    if estimate["courtToImage"] is None:
        return None
    return geometryOutcome(acceptedMatrix(row["reference"]), estimate, reference, court, config)


def sequenceEstimates(rows, positions, references, court, config):
    dimensions = rows[positions[0]]["dimensions"]
    if any(rows[position]["dimensions"] != dimensions for position in positions):
        raise ValueError("A PTZ sequence mixes image dimensions.")
    anchors = [position for position in positions if rows[position]["prediction"]["status"] == "verified"]
    camera = sequenceCamera([{key: rows[position]["prediction"][key] for key in ("courtToImage", "candidates")}
                             for position in anchors], dimensions, config)
    for position, refit, agrees in zip(anchors, camera["refits"], camera["agrees"], strict=True):
        geometry = estimateGeometry(refit, rows[position], references[position], court, config)
        rows[position]["ptzRefit"] = {"status": refit["status"], "agrees": agrees, "inlierCount": refit["inlierCount"],
                                      "focal": refit["focal"], "p90Meters": fillP90({"geometry": geometry})}
    if camera["available"]:
        for position in positions:
            row = rows[position]
            if row["prediction"]["status"] != "verified":
                estimate = estimatePtz(camera["centre"], row["prediction"]["candidates"], dimensions,
                                       camera["focalRange"], config)
                row["ptz"] = {**estimate, "geometry": estimateGeometry(estimate, row, references[position], court,
                                                                       config)}
    return {key: camera[key] for key in cameraFields}


def ptzAthletes(row, athletes, court, config):
    matrix = acceptedMatrix(row["reference"])
    if row["ptz"] is None or row["ptz"]["courtToImage"] is None or matrix is None or athletes is None:
        return {}
    items, _ = athleteErrors(*athletes, matrix, np.asarray(row["ptz"]["courtToImage"]), court, config)
    return {item["annotationIndex"]: item for item in items}


def ptzRows(rows, athleteRows, references, athletes, geometry, config):
    sequences = defaultdict(list)
    for position, row in enumerate(rows):
        row.update(ptz=None, ptzRefit=None)
        sequences[row["matchId"], row["sourceId"]].append(position)
    cameras = []
    for (matchId, sourceId), positions in sequences.items():
        court = matchCourt(geometry, matchId)
        cameras.append({"matchId": matchId, "sourceId": sourceId,
                        **sequenceEstimates(rows, positions, references, court, config)})
    estimated = {row["recordId"]: (row["ptz"]["status"], ptzAthletes(
        row, athletes.get(row["recordId"]) if athletes else None, matchCourt(geometry, row["matchId"]), config))
        for row in rows if row["ptz"]}
    for item in athleteRows:
        status, byIndex = estimated.get(item["recordId"], (None, {}))
        found = byIndex.get(item["annotationIndex"], {})
        item.update(ptzStatus=status, ptzCourtOnlyMeters=found.get("courtOnlyMeters"),
                    ptzEndToEndMeters=found.get("endToEndMeters"))
    return rows, athleteRows, cameras


def effectiveFrame(row, statuses):
    """Status and grid p90 of the estimate a policy uses, in the precedence of its statuses."""
    key = policySource(statuses, estimateStatuses(row))
    if key is None:
        return row["prediction"]["status"], None
    return row[key]["status"], frameP90(row) if key == "prediction" else fillP90(row[key])


def athleteError(row, statuses):
    key = policySource(statuses, {"prediction": row["predictionStatus"], "ptz": row.get("ptzStatus"),
                                  "fill": row.get("fillStatus")})
    return None if key is None else row["endToEndMeters" if key == "prediction" else f"{key}EndToEndMeters"]


def athleteRates(rows, statuses, config):
    errors = [athleteError(row, statuses) for row in rows]
    return {"positions": sum(error is not None for error in errors), "endToEndMeters": distribution(errors),
            "successRates": {str(threshold): rate(sum(error is not None and error <= threshold for error in errors),
                                                  len(rows)) for threshold in config["errorThresholdsMeters"]}}


def falseValid(p90, config):
    return p90 is None or p90 > config["falseValidP90Meters"]


def ptzGroup(rows, athleteRows, policies, config):
    cohort = [row for row in rows if row["reference"]["status"] == "verified"]
    records = {row["recordId"] for row in cohort}
    athletes = [row for row in athleteRows if row["recordId"] in records and row["truthAvailable"]]
    estimates = [row["ptz"] for row in cohort if row["ptz"]]
    anchors = [row["ptzRefit"] for row in cohort if row["ptzRefit"]]
    both = [row for row in cohort if row["ptz"] and row["ptz"]["status"] == "ptzVerified" and row.get("fill")
            and row["fill"]["status"] == "interpolatedChecked"]
    return {
        "frames": len(rows), "estimatedFrames": dict(Counter(row["ptz"]["status"] for row in rows if row["ptz"])),
        "verifiedReferenceFrames": len(cohort), "ptzStatus": dict(Counter(item["status"] for item in estimates)),
        "ptzReasons": dict(Counter(reason for item in estimates for reason in item["reasons"])),
        "ptzByStatus": {status: {"frames": sum(item["status"] == status for item in estimates),
                                 "p90Meters": distribution(fillP90(item) for item in estimates
                                                           if item["status"] == status),
                                 # An estimate without a matrix (too few landmarks, no pair) cannot be valid.
                                 "falseValid": sum(falseValid(fillP90(item), config) for item in estimates
                                                   if item["status"] == status and item["courtToImage"] is not None)}
                         for status in ptzStatuses},
        "policies": {name: policyRates([effectiveFrame(row, statuses) for row in cohort], statuses, config)
                     for name, statuses in policies.items()},
        "athletes": {"truthAvailable": len(athletes),
                     **{name: athleteRates(athletes, statuses, config) for name, statuses in policies.items()}},
        "anchorRefit": {"anchors": len(anchors), "agree": sum(item["agrees"] for item in anchors),
                        "refitP90Meters": distribution(item["p90Meters"] for item in anchors),
                        "ownP90Meters": distribution(frameP90(row) for row in cohort if row["ptzRefit"]),
                        "refitFalseValid": sum(falseValid(item["p90Meters"], config) for item in anchors)},
        "ptzAndCheckedFill": {"frames": len(both), "ptzP90Meters": distribution(fillP90(row["ptz"]) for row in both),
                              "fillP90Meters": distribution(fillP90(row["fill"]) for row in both)}}


def summarizePtz(rows, athleteRows, cameras, policies, config):
    matches = sorted({row["matchId"] for row in rows})
    return {"sequences": cameras, "overall": ptzGroup(rows, athleteRows, policies, config),
            "byMatch": {matchId: ptzGroup([row for row in rows if row["matchId"] == matchId], athleteRows, policies,
                                          config) for matchId in matches}}


def estimatePtzHomography(homographyEvaluationDir, courtEvaluationDir, outputDir, configPath, *,
                          playerEvaluationDir=None, progress=print):
    """Seal a copy of a homography evaluation with fixed-centre PTZ estimates for its non-verified frames."""
    inputs = [Path(homographyEvaluationDir), Path(courtEvaluationDir)] + (
        [Path(playerEvaluationDir)] if playerEvaluationDir else [])
    outputDir = validateResearchOutput(outputDir, inputs, [Path(configPath)])
    ptzConfig, ptzEvidence = loadPtzConfig(configPath)
    parentRoot, parent, parentIdentity, origin = ptzParent(homographyEvaluationDir)
    courtIdentity, athleteIdentity, references, athletes = parentInputs(parent, courtEvaluationDir,
                                                                        playerEvaluationDir)
    rows = readJsonLines(parentRoot / "evidence" / "frames.jsonl")
    if [row["recordId"] for row in rows] != [reference["recordId"] for reference in references]:
        raise ValueError("Homography frames do not align with the court evaluation.")
    filled = "temporalFill" in parent
    policies = {name: statuses for name, statuses in positionPolicies.items()
                if filled or not any(status.startswith("interpolated") for status in statuses)}
    config = {**parent["configuration"], **ptzConfig}
    evidenceDir = outputDir / "evidence"
    evidenceDir.mkdir(parents=True)
    state = {"schemaVersion": 1, "kind": "homographyEvaluation", "status": "running", "startedAt": utcNow(),
             "purpose": "homographyPtzCamera", "selection": "sealedCourtValidation", "testEvaluated": False,
             "inputs": {"court": courtIdentity, "athletes": athleteIdentity, "parentHomography": parentIdentity,
                        "rootHomography": origin},
             "configuration": parent["configuration"], "configurationEvidence": parent["configurationEvidence"],
             **({"temporalFill": {**parent["temporalFill"], "parentHomography": parent["inputs"]["parentHomography"]}}
                if filled else {}),
             "ptzCamera": {"configuration": ptzConfig, "configurationEvidence": ptzEvidence,
                           "sequenceKey": ["matchId", "sourceId"],
                           # Fill before PTZ was selected on validation by the rule in docs/ptzCamera.md.
                           "primaryPolicy": "interpolatedCheckedPtzVerified" if filled else "ptzVerified"},
             "courtGeometry": parent["courtGeometry"]}
    saveEvaluation(outputDir, state)
    try:
        state["code"] = snapshotCode(evidenceDir)
        rows, athleteRows, cameras = ptzRows(rows, readJsonLines(parentRoot / "evidence" / "athletes.jsonl"),
                                             references, athletes, parent["courtGeometry"], config)
        writeJsonLines(evidenceDir / "frames.jsonl", rows)
        writeJsonLines(evidenceDir / "athletes.jsonl", athleteRows)
        summary = readJson(parentRoot / "evidence" / "summary.json")
        summary["ptzCamera"] = summarizePtz(rows, athleteRows, cameras, policies, config)
        writeJson(evidenceDir / "summary.json", summary)
        state.update(status="completed", frameCount=len(rows), athleteCount=len(athleteRows),
                     ptzSequences=[{key: camera[key] for key in ("matchId", "sourceId", "available", "reasons")}
                                   for camera in cameras],
                     estimatedFrames=summary["ptzCamera"]["overall"]["estimatedFrames"])
        progress(f"PTZ camera: {state['estimatedFrames']} of {len(rows)} frames")
    except (Exception, KeyboardInterrupt) as error:
        (outputDir / "pipelineFailure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error={"type": type(error).__name__, "message": str(error)})
        sealEvaluation(outputDir, state)
        raise
    sealEvaluation(outputDir, state)
    return state
