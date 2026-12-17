from collections import Counter, defaultdict
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.evaluation.evaluationRun import sealEvaluation
from futsal.evaluation.homographyMetrics import athleteClasses
from futsal.evaluation.homographyRun import sealedStage
from futsal.evaluation.possession import (
    boxCentre,
    frameState,
    loadPossessionConfig,
    possessionShares,
    possessionSpells,
    possessionSwitches,
    smoothTimeline,
    stateConfusion,
)
from futsal.evaluation.teamMetrics import athleteClassNames
from futsal.evaluation.trackDistance import frameIdentity
from futsal.evaluation.trackingRun import sealedTrackingEvidence
from futsal.evaluation.trackTeamLabels import detailedReferences, teamInputs
from futsal.reporting.researchReport import writeCsv
from futsal.training.trainingRun import snapshotCode, utcNow

comparedSources = ("predicted", "predictedBallReferenceAthletes", "referenceBallPredictedAthletes")
frameFields = ("matchId", "sourceId", "segmentId", "blockIndex", "recordId", "frameIndex", "seconds", "ballX",
               "ballY", "ballConfidence", "predictedTrackId", "predictedDistance",
               *(f"{source}{suffix}" for source in ("predicted", "reference", *comparedSources[1:])
                 for suffix in ("State", "Smoothed")))
spellFields = ("source", "matchId", "segmentId", "blockIndex", "team", "startFrame", "endFrame", "frames",
               "startSeconds", "endSeconds", "seconds")


def alignedBalls(references, ballReferences, ballPredictions):
    byRecord = {reference["recordId"]: (reference, prediction)
                for reference, prediction in zip(ballReferences, ballPredictions, strict=True)}
    aligned = []
    for reference in references:
        pair = byRecord.get(reference["recordId"])
        if pair is not None and any(pair[0][key] != reference[key] for key in frameIdentity):
            raise ValueError(f"Player and ball frames disagree for {reference['recordId']}.")
        aligned.append(None if pair is None else pair[1])
    if not any(item is not None for item in aligned):
        raise ValueError("Player tracking and the ball source have no common validation frames.")
    return aligned


def predictedBall(prediction, confidence):
    balls = [item for item in prediction["detections"] if item["className"] == "ball" and item["confidence"] >= confidence]
    if not balls:
        return None, None
    best = max(balls, key=lambda item: item["confidence"])
    return boxCentre(best["box"]), best["confidence"]


def predictedAthletes(reference, prediction, labels, confidence):
    athletes = []
    for item in prediction["detections"]:
        if item["className"] in athleteClasses and item["confidence"] >= confidence:
            label = labels.get((reference["recordId"], reference["segmentId"], item["trackId"]))
            team = label["teamClass"][-1] if label and label["teamClass"] else None
            athletes.append(((item["box"], team), item["trackId"]))
    return athletes


def referenceObjects(reference, record):
    if record["imageSha256"] != reference["imageSha256"] or record["dimensions"] != reference["dimensions"]:
        raise ValueError(f"Tracking and detailed references disagree for {reference['recordId']}.")
    balls = [target for target in record["targets"] if target["className"] == "ball"]
    athletes = [(target["box"], target["className"][-1]) for target in record["targets"]
                if target["className"] in athleteClassNames]
    return (None if not balls else boxCentre(balls[0]["box"])), len(balls) > 1, athletes


def stateOf(ball, ambiguous, athletes, config):
    return "ambiguousBall" if ambiguous else frameState(ball, athletes, config)["state"]


def frameRows(references, predictions, balls, labels, detailed, playerConfidence, ballConfidence, config):
    rows, excluded = [], Counter()
    for reference, prediction, ballPrediction in zip(references, predictions, balls, strict=True):
        record = None if detailed is None else detailed.get(reference["recordId"])
        if ballPrediction is None or (detailed is not None and record is None):
            excluded["noBallRecord" if ballPrediction is None else "noReferenceRecord"] += 1
            continue
        ball, ballScore = predictedBall(ballPrediction, ballConfidence)
        tracked = predictedAthletes(reference, prediction, labels, playerConfidence)
        athletes = [athlete for athlete, _ in tracked]
        decision = frameState(ball, athletes, config)
        row = {**{key: reference[key] for key in ("matchId", "sourceId", "segmentId", "recordId", "frameIndex")},
               "seconds": reference["frameIndex"] / config["framesPerSecond"],
               "ballX": None if ball is None else ball[0], "ballY": None if ball is None else ball[1],
               "ballConfidence": ballScore, "predictedState": decision["state"],
               "predictedDistance": decision["distance"],
               "predictedTrackId": None if decision["athleteIndex"] is None else tracked[decision["athleteIndex"]][1]}
        if record is not None:
            referenceBall, ambiguous, referenceAthletes = referenceObjects(reference, record)
            row.update(referenceState=stateOf(referenceBall, ambiguous, referenceAthletes, config),
                       predictedBallReferenceAthletesState=frameState(ball, referenceAthletes, config)["state"],
                       referenceBallPredictedAthletesState=stateOf(referenceBall, ambiguous, athletes, config))
        rows.append(row)
    return rows, excluded


def timelineBlocks(rows):
    """Consecutive frames of one tracking segment; a missing frame starts a new block."""
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["segmentId"]].append(row)
    result = []
    for segment in blocks.values():
        segment.sort(key=lambda row: row["frameIndex"])
        current = [segment[0]]
        for row in segment[1:]:
            if row["frameIndex"] != current[-1]["frameIndex"] + 1:
                result.append(current)
                current = []
            current.append(row)
        result.append(current)
    return result


def smoothRows(rows, sources, config):
    spells = []
    for blockIndex, block in enumerate(timelineBlocks(rows)):
        for row in block:
            row["blockIndex"] = blockIndex
        frameIndices = [row["frameIndex"] for row in block]
        for source in sources:
            smoothed = smoothTimeline([row[f"{source}State"] for row in block], config["holdFrames"],
                                      config["switchFrames"])
            for row, state in zip(block, smoothed, strict=True):
                row[f"{source}Smoothed"] = state
            for spell in possessionSpells(frameIndices, smoothed, config["framesPerSecond"]):
                spells.append({"source": source, "matchId": block[0]["matchId"], "segmentId": block[0]["segmentId"],
                               "blockIndex": blockIndex, **spell,
                               "startSeconds": spell["startFrame"] / config["framesPerSecond"],
                               "endSeconds": (spell["endFrame"] + 1) / config["framesPerSecond"]})
    return spells


def sourceSummary(rows, spells, source):
    blocks = defaultdict(list)
    for spell in spells:
        if spell["source"] == source:
            blocks[spell["blockIndex"]].append(spell)
    return {"rawStates": dict(Counter(row[f"{source}State"] for row in rows)),
            "raw": possessionShares([row[f"{source}State"] for row in rows]),
            "smoothedStates": dict(Counter(row[f"{source}Smoothed"] for row in rows)),
            "smoothed": possessionShares([row[f"{source}Smoothed"] for row in rows]),
            "spells": sum(len(items) for items in blocks.values()),
            "switches": sum(possessionSwitches(items) for items in blocks.values())}


def compareSource(rows, summaries, source):
    candidate, reference = summaries[source]["smoothed"]["teamAShare"], summaries["reference"]["smoothed"]["teamAShare"]
    both = candidate is not None and reference is not None
    agreement = [row[f"{source}Smoothed"] == row["referenceSmoothed"] for row in rows]
    return {"teamAShareError": abs(candidate - reference) if both else None,
            "swappedTeamAShareError": abs(1 - candidate - reference) if both else None,
            "smoothedAgreement": sum(agreement) / len(agreement) if agreement else None,
            "switches": summaries[source]["switches"], "referenceSwitches": summaries["reference"]["switches"],
            "rawConfusion": stateConfusion([row[f"{source}State"] for row in rows],
                                           [row["referenceState"] for row in rows])}


def matchSummaries(rows, spells, sources, naming, excluded):
    result = {}
    for matchId in sorted({row["matchId"] for row in rows}):
        matchRows = [row for row in rows if row["matchId"] == matchId]
        matchSpells = [spell for spell in spells if spell["matchId"] == matchId]
        summaries = {source: sourceSummary(matchRows, matchSpells, source) for source in sources}
        result[matchId] = {"frames": len(matchRows), "teamNamingSource": naming.get(matchId),
                           "sources": summaries,
                           "comparison": {source: compareSource(matchRows, summaries, source)
                                          for source in comparedSources} if "reference" in sources else None}
    return {"byMatch": result, "excludedFrames": dict(excluded)}


def ballInputs(ballTrackingDir, ballCondition, ballEvaluationDir):
    """Ball detections from a sealed runValidation stage or from one condition of a tracking campaign."""
    if (ballEvaluationDir is None) == (ballTrackingDir is None):
        raise ValueError("Give either a ball evaluation or a ball tracking campaign, not both.")
    if ballEvaluationDir is not None:
        identity, references, predictions = sealedStage(ballEvaluationDir, lambda classes: "ball" in classes,
                                                        "Ball evaluation")
        # sealedStage has verified evaluation.json against its contract.
        protocol = readJson(Path(identity["directory"]) / "evaluation.json")["protocol"]
        return {**identity, "kind": "runValidation"}, references, predictions, protocol["operationalConfidence"]
    identity, selection, predictions, protocol = sealedTrackingEvidence(ballTrackingDir, ballCondition)
    if "ball" not in identity["classes"]:
        raise ValueError("The ball tracking condition has no ball class.")
    return identity, selection["references"], predictions, protocol["operationalConfidence"]


def measurePossession(trackingDir, condition, teamFeaturesDir, teamEvaluationDir, outputDir, configPath, *,
                      ballEvaluationDir=None, ballTrackingDir=None, ballCondition=None, referenceEvaluationDir=None):
    startedAt = utcNow()
    inputDirs = list(dict.fromkeys(Path(path).resolve() for path in (
        trackingDir, ballEvaluationDir, ballTrackingDir, teamFeaturesDir, teamEvaluationDir, referenceEvaluationDir)
        if path is not None))
    outputDir = validateResearchOutput(outputDir, inputDirs, [Path(configPath)])
    config, configEvidence = loadPossessionConfig(configPath)
    players, selected, predictions, protocol = sealedTrackingEvidence(trackingDir, condition)
    if not players["tracked"] or not athleteClasses.intersection(players["classes"]):
        raise ValueError("Possession requires a player tracker condition with track IDs and athlete classes.")
    ball, ballReferences, ballPredictions, ballConfidence = ballInputs(ballTrackingDir, ballCondition,
                                                                      ballEvaluationDir)
    features, team, teamState, labels, naming = teamInputs(players, condition, teamFeaturesDir, teamEvaluationDir)
    referenceIdentity, detailed = detailedReferences(referenceEvaluationDir, teamState)
    if referenceIdentity is not None and "ball" not in referenceIdentity["classes"]:
        raise ValueError("The detailed reference evaluation has no ball class.")

    references = selected["references"]
    balls = alignedBalls(references, ballReferences, ballPredictions)
    rows, excluded = frameRows(references, predictions, balls, labels, detailed, protocol["operationalConfidence"],
                               ballConfidence, config)
    if not rows:
        raise ValueError("No validation frame has player, ball and reference records.")
    sources = ("predicted",) if detailed is None else ("predicted", "reference", *comparedSources[1:])
    spells = smoothRows(rows, sources, config)
    summary = matchSummaries(rows, spells, sources, naming, excluded)

    state = {"schemaVersion": 1, "kind": "possession", "status": "completed", "startedAt": startedAt,
             "purpose": "teamBallPossession", "selection": "sealedValidation", "testEvaluated": False,
             "inputs": {"tracking": players, "ball": ball, "teamFeatures": features, "teamEvaluation": team,
                        **({"references": referenceIdentity} if referenceIdentity else {})},
             "configuration": config, "configurationEvidence": configEvidence,
             "method": {"playerConfidence": protocol["operationalConfidence"],
                        "ballConfidence": ballConfidence, "space": "image",
                        "distance": "ballCentreToFootOverBoxHeight", "sources": list(sources),
                        "frameCount": len(rows)}}
    with stagedDirectory(outputDir, inputDirs[0], inputDirs[1:]) as stage:
        evidence = stage / "evidence"
        evidence.mkdir()
        state["code"] = snapshotCode(evidence)
        writeCsv(evidence / "frames.csv", rows, frameFields)
        writeCsv(evidence / "spells.csv", spells, spellFields)
        writeJson(evidence / "summary.json", summary)
        sealEvaluation(stage, state)
    return state
