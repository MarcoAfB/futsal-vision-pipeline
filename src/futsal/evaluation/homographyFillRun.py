import traceback
from collections import Counter
from pathlib import Path

import numpy as np

from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.evaluationData import readJsonLines, validateResearchOutput, writeJsonLines
from futsal.evaluation.evaluationRun import saveEvaluation, sealEvaluation
from futsal.evaluation.homographyMetrics import (
    acceptedMatrix,
    athleteErrors,
    distribution,
    frameP90,
    geometryOutcome,
    positionPolicies,
    rate,
)
from futsal.evaluation.homographyRun import athleteInputs, finiteNumber, sealedStage
from futsal.geometry.courtModel import landmarkNames, matchCourt
from futsal.geometry.homographyInterpolation import (
    checkCandidates,
    fillBrackets,
    interpolateHomography,
)
from futsal.inventory.catalog import readYaml
from futsal.reporting.researchReport import verifyEvaluation
from futsal.training.trainingRun import snapshotCode, utcNow

fillFields = {"schemaVersion", "maxGapFrames", "diagnosticMaxGapFrames", "candidateToleranceDiagonal",
              "minCandidateAgreement", "interpolationGridStepMeters"}
fillStatuses = ("interpolatedChecked", "interpolatedUnchecked", "fillRejected")


def loadFillConfig(path):
    config, evidence = readYaml(Path(path))
    if set(config) != fillFields:
        raise ValueError("Unexpected or missing temporal fill configuration fields.")
    if config["schemaVersion"] != 1:
        raise ValueError("Only temporal fill schemaVersion 1 is supported.")
    gaps = config["diagnosticMaxGapFrames"]
    if (not isinstance(gaps, list) or not gaps or not all(type(gap) is int and gap > 0 for gap in gaps)
            or gaps != sorted(set(gaps)) or config["maxGapFrames"] not in gaps):
        raise ValueError("diagnosticMaxGapFrames must be increasing positive integers including maxGapFrames.")
    for key in ("candidateToleranceDiagonal", "minCandidateAgreement"):
        if not finiteNumber(config[key]) or not 0 < config[key] <= 1:
            raise ValueError(f"{key} must be finite and in (0, 1].")
    if not finiteNumber(config["interpolationGridStepMeters"]) or config["interpolationGridStepMeters"] <= 0:
        raise ValueError("interpolationGridStepMeters must be a positive finite number.")
    return config, evidence


def parentEvaluation(directory):
    root = Path(directory).resolve()
    state, contract = verifyEvaluation(root)
    if state.get("kind") != "homographyEvaluation" or state["status"] != "completed" or \
            state.get("testEvaluated") is not False:
        raise ValueError("Temporal fill requires a completed validation-only homography evaluation.")
    if "parentHomography" in state["inputs"]:
        raise ValueError("The homography evaluation is already temporally filled.")
    return root, state, {"directory": str(root), "contractId": contract["contractId"],
                         "evaluationSha256": contract["evaluationSha256"]}


def parentInputs(parent, courtEvaluationDir, playerEvaluationDir):
    courtIdentity, references, _ = sealedStage(
        courtEvaluationDir, lambda classes: set(landmarkNames) <= set(classes), "Court evaluation")
    if courtIdentity["contractId"] != parent["inputs"]["court"]["contractId"]:
        raise ValueError("The court evaluation is not the input of the homography evaluation.")
    expected = parent["inputs"]["athletes"]
    if (playerEvaluationDir is None) != (expected is None):
        raise ValueError("Supply the athlete evaluation exactly when the homography evaluation used one.")
    athleteIdentity, athletes = athleteInputs(playerEvaluationDir, references)
    if athleteIdentity and athleteIdentity["contractId"] != expected["contractId"]:
        raise ValueError("The athlete evaluation is not the input of the homography evaluation.")
    return courtIdentity, athleteIdentity, references, athletes


def frameFill(rows, position, bracket, reference, court, config, fillConfig):
    row, (start, end) = rows[position], (rows[index] for index in bracket)
    fraction = (row["frameIndex"] - start["frameIndex"]) / (end["frameIndex"] - start["frameIndex"])
    fill = {"status": "fillRejected", "reasons": [], "gapFrames": end["frameIndex"] - start["frameIndex"] - 1,
            "previousRecordId": start["recordId"], "nextRecordId": end["recordId"], "fraction": fraction,
            "courtToImage": None, "check": None, "geometry": None}
    matrix, reasons = interpolateHomography(
        np.asarray(start["prediction"]["courtToImage"]), np.asarray(end["prediction"]["courtToImage"]), fraction,
        court, row["dimensions"], fillConfig["interpolationGridStepMeters"])
    if matrix is None or reasons:
        return {**fill, "reasons": reasons}
    check = checkCandidates(matrix, row["prediction"]["candidates"], row["dimensions"],
                            fillConfig["candidateToleranceDiagonal"], fillConfig["minCandidateAgreement"])
    status = check.pop("status")
    return {**fill, "status": status, "reasons": ["candidatesDisagree"] if status == "fillRejected" else [],
            "courtToImage": matrix.tolist(), "check": check,
            "geometry": geometryOutcome(acceptedMatrix(row["reference"]), {"courtToImage": matrix.tolist()},
                                        reference, court, config)}


def fillP90(fill):
    geometry = fill["geometry"]
    return geometry["grid"]["p90Meters"] if geometry and geometry["grid"] else None


def fillAthletes(row, athletes, court, config):
    matrix = acceptedMatrix(row["reference"])
    if row["fill"] is None or row["fill"]["courtToImage"] is None or matrix is None or athletes is None:
        return {}
    items, _ = athleteErrors(*athletes, matrix, np.asarray(row["fill"]["courtToImage"]), court, config)
    return {item["annotationIndex"]: item for item in items}


def fillRows(rows, athleteRows, references, athletes, geometry, config, fillConfig):
    frames = [((row["matchId"], row["sourceId"]), row["frameIndex"], row["prediction"]["status"] == "verified")
              for row in rows]
    brackets = fillBrackets(frames, max(fillConfig["diagnosticMaxGapFrames"]))
    filledAthletes = {}
    for position, row in enumerate(rows):
        row.update(fill=None, fillSensitivity=None)
        if position not in brackets:
            continue
        court = matchCourt(geometry, row["matchId"])
        fill = frameFill(rows, position, brackets[position], references[position], court, config, fillConfig)
        row["fillSensitivity"] = {"gapFrames": fill["gapFrames"], "status": fill["status"], "p90Meters": fillP90(fill)}
        if fill["gapFrames"] <= fillConfig["maxGapFrames"]:
            row["fill"] = fill
            filledAthletes[row["recordId"]] = (row["fill"]["status"], fillAthletes(
                row, athletes.get(row["recordId"]) if athletes else None, court, config))
    for item in athleteRows:
        status, byIndex = filledAthletes.get(item["recordId"], (None, {}))
        filled = byIndex.get(item["annotationIndex"], {})
        item.update(fillStatus=status, fillCourtOnlyMeters=filled.get("courtOnlyMeters"),
                    fillEndToEndMeters=filled.get("endToEndMeters"))
    return rows, athleteRows


def effectiveFrame(row, maxGap=None):
    if row["prediction"]["status"] == "verified":
        return "verified", frameP90(row)
    if maxGap is None and row["fill"]:
        return row["fill"]["status"], fillP90(row["fill"])
    sensitivity = row["fillSensitivity"]
    if maxGap is not None and sensitivity and sensitivity["gapFrames"] <= maxGap:
        return sensitivity["status"], sensitivity["p90Meters"]
    return row["prediction"]["status"], None


def policyRates(frames, statuses, config):
    accepted = [p90 for status, p90 in frames if status in statuses]
    falseValid = sum(p90 is None or p90 > config["falseValidP90Meters"] for p90 in accepted)
    return {"accepted": len(accepted), "coverage": rate(len(accepted), len(frames)),
            "successRates": {str(threshold): rate(sum(p90 is not None and p90 <= threshold for p90 in accepted),
                                                  len(frames)) for threshold in config["errorThresholdsMeters"]},
            "falseValid": falseValid, "falseValidRate": rate(falseValid, len(accepted))}


def athleteRates(rows, statuses, config):
    errors = [row["endToEndMeters"] if row["predictionStatus"] == "verified" else
              row["fillEndToEndMeters"] if row["fillStatus"] in statuses else None for row in rows]
    return {"positions": sum(error is not None for error in errors), "endToEndMeters": distribution(errors),
            "successRates": {str(threshold): rate(sum(error is not None and error <= threshold for error in errors),
                                                  len(rows)) for threshold in config["errorThresholdsMeters"]}}


def fillGroup(rows, athleteRows, config, fillConfig):
    cohort = [row for row in rows if row["reference"]["status"] == "verified"]
    records = {row["recordId"] for row in cohort}
    athletes = [row for row in athleteRows if row["recordId"] in records and row["truthAvailable"]]
    frames = [effectiveFrame(row) for row in cohort]
    fills = [row["fill"] for row in cohort if row["fill"]]
    return {
        "frames": len(rows), "filledFrames": dict(Counter(row["fill"]["status"] for row in rows if row["fill"])),
        "verifiedReferenceFrames": len(cohort), "fillStatus": dict(Counter(fill["status"] for fill in fills)),
        "fillReasons": dict(Counter(reason for fill in fills for reason in fill["reasons"])),
        "fillByStatus": {status: {"frames": sum(fill["status"] == status for fill in fills),
                                  "p90Meters": distribution(fillP90(fill) for fill in fills if fill["status"] == status),
                                  "falseValid": sum(fillP90(fill) is None or fillP90(fill) > config["falseValidP90Meters"]
                                                    for fill in fills if fill["status"] == status)}
                         for status in fillStatuses},
        "policies": {name: policyRates(frames, statuses, config) for name, statuses in positionPolicies.items()},
        "athletes": {"truthAvailable": len(athletes), **{name: athleteRates(athletes, statuses, config)
                                                         for name, statuses in positionPolicies.items()}},
        "gapSensitivity": {str(gap): policyRates([effectiveFrame(row, gap) for row in cohort],
                                                 positionPolicies["interpolatedChecked"], config)
                           for gap in fillConfig["diagnosticMaxGapFrames"]}}


def summarizeFill(rows, athleteRows, config, fillConfig):
    matches = sorted({row["matchId"] for row in rows})
    return {"overall": fillGroup(rows, athleteRows, config, fillConfig),
            "byMatch": {matchId: fillGroup([row for row in rows if row["matchId"] == matchId], athleteRows, config,
                                           fillConfig) for matchId in matches}}


def fillHomography(homographyEvaluationDir, courtEvaluationDir, outputDir, configPath, *, playerEvaluationDir=None,
                   progress=print):
    """Seal a copy of a homography evaluation whose non-verified frames between verified ones are filled."""
    inputs = [Path(homographyEvaluationDir), Path(courtEvaluationDir)] + (
        [Path(playerEvaluationDir)] if playerEvaluationDir else [])
    outputDir = validateResearchOutput(outputDir, inputs, [Path(configPath)])
    fillConfig, fillEvidence = loadFillConfig(configPath)
    parentRoot, parent, parentIdentity = parentEvaluation(homographyEvaluationDir)
    courtIdentity, athleteIdentity, references, athletes = parentInputs(parent, courtEvaluationDir,
                                                                        playerEvaluationDir)
    rows = readJsonLines(parentRoot / "evidence" / "frames.jsonl")
    if [row["recordId"] for row in rows] != [reference["recordId"] for reference in references]:
        raise ValueError("Homography frames do not align with the court evaluation.")
    evidenceDir = outputDir / "evidence"
    evidenceDir.mkdir(parents=True)
    config = parent["configuration"]
    state = {"schemaVersion": 1, "kind": "homographyEvaluation", "status": "running", "startedAt": utcNow(),
             "purpose": "homographyTemporalFill", "selection": "sealedCourtValidation", "testEvaluated": False,
             "inputs": {"court": courtIdentity, "athletes": athleteIdentity, "parentHomography": parentIdentity},
             "configuration": config, "configurationEvidence": parent["configurationEvidence"],
             "temporalFill": {"configuration": fillConfig, "configurationEvidence": fillEvidence,
                              "primaryPolicy": "interpolatedChecked"},
             "courtGeometry": parent["courtGeometry"]}
    saveEvaluation(outputDir, state)
    try:
        state["code"] = snapshotCode(evidenceDir)
        rows, athleteRows = fillRows(rows, readJsonLines(parentRoot / "evidence" / "athletes.jsonl"), references,
                                     athletes, parent["courtGeometry"], config, fillConfig)
        writeJsonLines(evidenceDir / "frames.jsonl", rows)
        writeJsonLines(evidenceDir / "athletes.jsonl", athleteRows)
        summary = readJson(parentRoot / "evidence" / "summary.json")
        summary["temporalFill"] = summarizeFill(rows, athleteRows, config, fillConfig)
        writeJson(evidenceDir / "summary.json", summary)
        state.update(status="completed", frameCount=len(rows), athleteCount=len(athleteRows),
                     filledFrames=summary["temporalFill"]["overall"]["filledFrames"])
        progress(f"Temporal fill: {state['filledFrames']} of {len(rows)} frames")
    except (Exception, KeyboardInterrupt) as error:
        (outputDir / "pipelineFailure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error={"type": type(error).__name__, "message": str(error)})
        sealEvaluation(outputDir, state)
        raise
    sealEvaluation(outputDir, state)
    return state
