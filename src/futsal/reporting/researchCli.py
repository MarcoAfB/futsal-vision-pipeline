import traceback
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, writeJson

policyNames = ("verified", "interpolatedChecked", "interpolated", "ptzVerified", "ptz", "ptzVerifiedInterpolatedChecked",
               "interpolatedCheckedPtzVerified")
policyHelp = ("Homographies used for positions; interpolated policies need a fillHomography archive and PTZ policies "
              "an estimatePtzHomography archive.")


def addResearchCommands(commands):
    from futsal.evaluation.modelComparison import comparisonModes

    tracking = commands.add_parser("compareBallTrackers", help="Compare ball-only models and native trackers on own validation.")
    for name in ("runsConfig", "datasetDir", "mediaStoreDir", "outputDir"):
        tracking.add_argument(f"--{name}", type=Path, required=True)
    tracking.add_argument("--config", type=Path, default=Path("configs/evaluation/ballTracking.yaml"))
    tracking.add_argument("--device", default="cpu")
    tracking.add_argument("--resumeFrom", type=Path)

    tracked = commands.add_parser("trackRun", help="Run native trackers on the own validation cohort of any trained detector.")
    tracked.add_argument("--runDir", action="append", required=True, metavar="[LABEL=]PATH",
                         help="Completed training run; repeat for models of the same final task.")
    for name in ("datasetDir", "mediaStoreDir", "outputDir"):
        tracked.add_argument(f"--{name}", type=Path, required=True)
    tracked.add_argument("--config", type=Path, default=Path("configs/evaluation/tracking.yaml"))
    tracked.add_argument("--device", default="cpu")
    tracked.add_argument("--resumeFrom", type=Path)

    homography = commands.add_parser("evaluateHomography",
                                     help="Evaluate court homographies from sealed validation predictions.")
    homography.add_argument("--courtEvaluationDir", type=Path, required=True)
    homography.add_argument("--outputDir", type=Path, required=True)
    homography.add_argument("--playerEvaluationDir", type=Path)
    homography.add_argument("--mediaStoreDir", type=Path, help="Render overlay examples from validation images.")
    homography.add_argument("--config", type=Path, default=Path("configs/evaluation/homography.yaml"))
    homography.add_argument("--courtConfig", type=Path, default=Path("configs/courtGeometry.yaml"))
    homography.add_argument("--courtLength", type=float, help="Court length in metres for every match.")
    homography.add_argument("--courtWidth", type=float, help="Court width in metres for every match.")

    fill = commands.add_parser("fillHomography",
                               help="Fill homographies between verified validation frames of a sealed evaluation.")
    for name in ("homographyEvaluationDir", "courtEvaluationDir", "outputDir"):
        fill.add_argument(f"--{name}", type=Path, required=True)
    fill.add_argument("--playerEvaluationDir", type=Path, help="Athlete evaluation used by the homography evaluation.")
    fill.add_argument("--config", type=Path, default=Path("configs/evaluation/homographyFill.yaml"))

    ptz = commands.add_parser("estimatePtzHomography",
                              help="Estimate fixed-centre PTZ camera homographies for non-verified validation frames.")
    for name in ("homographyEvaluationDir", "courtEvaluationDir", "outputDir"):
        ptz.add_argument(f"--{name}", type=Path, required=True)
    ptz.add_argument("--playerEvaluationDir", type=Path, help="Athlete evaluation used by the homography evaluation.")
    ptz.add_argument("--config", type=Path, default=Path("configs/evaluation/ptzCamera.yaml"))

    distance = commands.add_parser("measureTrackDistance", help="Measure observed athlete track distances from sealed validation evidence.")
    for name in ("trackingDir", "homographyEvaluationDir", "outputDir"):
        distance.add_argument(f"--{name}", type=Path, required=True)
    distance.add_argument("--condition", required=True)
    distance.add_argument("--homographyPolicy", choices=policyNames, default="verified", help=policyHelp)
    distance.add_argument("--smoothingConfig", type=Path,
                          help="Trajectory smoothing configuration; adds smoothed positions and position accuracy.")

    heatmaps = commands.add_parser("buildHeatmaps",
                                   help="Build team and track court heatmaps from sealed validation evidence.")
    for name in ("trackingDir", "homographyEvaluationDir", "teamFeaturesDir", "teamEvaluationDir", "outputDir"):
        heatmaps.add_argument(f"--{name}", type=Path, required=True)
    heatmaps.add_argument("--condition", required=True)
    heatmaps.add_argument("--referenceEvaluationDir", type=Path,
                          help="Detailed athlete references of the team evaluation; enables the reference comparison.")
    heatmaps.add_argument("--config", type=Path, default=Path("configs/evaluation/heatmaps.yaml"))
    heatmaps.add_argument("--homographyPolicy", choices=policyNames, default="verified", help=policyHelp)

    possession = commands.add_parser("measurePossession",
                                     help="Measure team ball possession from sealed validation tracking.")
    for name in ("trackingDir", "teamFeaturesDir", "teamEvaluationDir", "outputDir"):
        possession.add_argument(f"--{name}", type=Path, required=True)
    possession.add_argument("--condition", required=True, help="Player tracker condition with team labels.")
    ballSource = possession.add_mutually_exclusive_group(required=True)
    ballSource.add_argument("--ballEvaluationDir", type=Path, help="Sealed runValidation archive with a ball stage.")
    ballSource.add_argument("--ballTrackingDir", type=Path, help="Sealed trackRun campaign; requires --ballCondition.")
    possession.add_argument("--ballCondition", help="Condition of the ball tracking campaign.")
    possession.add_argument("--referenceEvaluationDir", type=Path,
                            help="Detailed ball and athlete references of the team evaluation.")
    possession.add_argument("--config", type=Path, default=Path("configs/evaluation/possession.yaml"))

    zones = commands.add_parser("measureCourtZones",
                                help="Measure court zone occupancy from a sealed court heatmap archive.")
    for name in ("heatmapEvaluationDir", "outputDir"):
        zones.add_argument(f"--{name}", type=Path, required=True)

    shape = commands.add_parser("measureTeamShape",
                                help="Measure team centroid, width, depth and mean positions from a sealed court heatmap archive.")
    for name in ("heatmapEvaluationDir", "outputDir"):
        shape.add_argument(f"--{name}", type=Path, required=True)
    shape.add_argument("--config", type=Path, default=Path("configs/evaluation/teamShape.yaml"))

    cost = commands.add_parser("benchmarkInference",
                               help="Time the detector configurations on sealed validation frames.")
    cost.add_argument("--evaluation", action="append", required=True, metavar="LABEL=PATH",
                      help="Sealed runValidation archive of one component; repeat for every component.")
    cost.add_argument("--runDir", action="append", metavar="LABEL=PATH",
                      help="Training run holding the checkpoint when it moved from the recorded directory.")
    for name in ("mediaStoreDir", "outputDir"):
        cost.add_argument(f"--{name}", type=Path, required=True)
    cost.add_argument("--config", type=Path, default=Path("configs/evaluation/inferenceCost.yaml"))
    cost.add_argument("--device", default="0")

    teamFeatures = commands.add_parser("extractTeamFeatures",
                                       help="Embed torso crops of sealed generic player validation detections.")
    detections = teamFeatures.add_mutually_exclusive_group(required=True)
    detections.add_argument("--playerEvaluationDir", type=Path)
    detections.add_argument("--trackingDir", type=Path, help="Sealed trackRun campaign; requires --condition.")
    teamFeatures.add_argument("--condition", help="Tracking condition, for example player_botsort.")
    for name in ("mediaStoreDir", "outputDir"):
        teamFeatures.add_argument(f"--{name}", type=Path, required=True)
    teamFeatures.add_argument("--config", type=Path, default=Path("configs/evaluation/teamFeatures.yaml"))
    teamFeatures.add_argument("--device", default="cpu")

    teams = commands.add_parser("evaluateTeams",
                                help="Assign and score team/role classes from sealed features and homographies.")
    for name in ("featuresDir", "homographyEvaluationDir", "referenceEvaluationDir", "outputDir"):
        teams.add_argument(f"--{name}", type=Path, required=True)
    teams.add_argument("--config", type=Path, default=Path("configs/evaluation/teamAssignment.yaml"))

    courtComparison = commands.add_parser("compareCourtTraining", help="Compare real-only and supplemented court training.")
    for name in ("baselineEvaluationDir", "candidateEvaluationDir", "outputDir"):
        courtComparison.add_argument(f"--{name}", type=Path, required=True)
    comparison = commands.add_parser("compareConfigurations", help="Compare sealed scientific evaluations without inference.")
    for name in ("baselineEvaluationDir", "candidateEvaluationDir", "outputDir"):
        comparison.add_argument(f"--{name}", type=Path, required=True)
    for command in (courtComparison, comparison):
        command.add_argument("--comparisonMode", choices=comparisonModes, default="controlled")
    configuration = commands.add_parser("evaluateConfiguration", help="Evaluate independent object/court checkpoints jointly.")
    for name in ("objectsRunDir", "courtRunDir", "datasetDir", "referenceDatasetDir", "outputDir"):
        configuration.add_argument(f"--{name}", type=Path, required=True)
    configuration.add_argument("--config", type=Path, default=Path("configs/evaluation/researchValidation.yaml"))
    configuration.add_argument("--workRoot", type=Path)
    configuration.add_argument("--mediaStoreDir", type=Path)
    evaluate = commands.add_parser("evaluateRun", help="Evaluate archived best checkpoints on own validation data.")
    evaluate.add_argument("--runDir", type=Path, required=True)
    evaluate.add_argument("--datasetDir", type=Path, required=True)
    evaluate.add_argument("--selection", choices=["runValidation", "fullValidation"], default="runValidation")
    evaluate.add_argument("--config", type=Path, default=Path("configs/evaluation/researchValidation.yaml"))
    evaluate.add_argument("--outputDir", type=Path, required=True)
    evaluate.add_argument("--workRoot", type=Path)
    evaluate.add_argument("--mediaStoreDir", type=Path)
    report = commands.add_parser("reportRun", help="Render archived evaluation or training evidence without inference.")
    source = report.add_mutually_exclusive_group(required=True)
    source.add_argument("--evaluationDir", type=Path)
    source.add_argument("--runDir", type=Path)
    report.add_argument("--outputDir", type=Path, required=True)


def handleResearchCommand(arguments):
    from futsal.evaluation.evaluationRun import evaluateRun
    from futsal.reporting.researchReport import renderReport, renderTrainingReport

    if arguments.command == "compareBallTrackers":
        from futsal.evaluation.ballTrackingRun import compareBallTrackers

        result = compareBallTrackers(arguments.runsConfig, arguments.datasetDir, arguments.mediaStoreDir,
            arguments.outputDir, configPath=arguments.config, device=arguments.device,
            resumeFrom=arguments.resumeFrom, progress=lambda message: print(message, flush=True))
        path = renderReport(arguments.outputDir)
        print(f"Ball tracking comparison: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1

    if arguments.command == "trackRun":
        from futsal.evaluation.trackingRun import trackRuns

        result = trackRuns(arguments.runDir, arguments.datasetDir, arguments.mediaStoreDir, arguments.outputDir,
            configPath=arguments.config, device=arguments.device, resumeFrom=arguments.resumeFrom,
            progress=lambda message: print(message, flush=True))
        path = renderReport(arguments.outputDir)
        print(f"Tracking comparison: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1

    if arguments.command == "evaluateHomography":
        from futsal.evaluation.homographyRun import evaluateHomography

        result = evaluateHomography(arguments.courtEvaluationDir, arguments.outputDir, arguments.config,
                                    arguments.courtConfig, playerEvaluationDir=arguments.playerEvaluationDir,
                                    courtLength=arguments.courtLength, courtWidth=arguments.courtWidth,
                                    mediaStoreDir=arguments.mediaStoreDir,
                                    progress=lambda message: print(message, flush=True))
        path = renderReport(arguments.outputDir)
        print(f"Homography evaluation: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "fillHomography":
        from futsal.evaluation.homographyFillRun import fillHomography

        result = fillHomography(arguments.homographyEvaluationDir, arguments.courtEvaluationDir, arguments.outputDir,
                                arguments.config, playerEvaluationDir=arguments.playerEvaluationDir)
        path = renderReport(arguments.outputDir)
        print(f"Temporal homography fill: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "estimatePtzHomography":
        from futsal.evaluation.ptzRun import estimatePtzHomography

        result = estimatePtzHomography(arguments.homographyEvaluationDir, arguments.courtEvaluationDir,
                                       arguments.outputDir, arguments.config,
                                       playerEvaluationDir=arguments.playerEvaluationDir)
        path = renderReport(arguments.outputDir)
        print(f"PTZ camera homographies: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "measureTrackDistance":
        from futsal.evaluation.trackDistance import measureTrackDistance

        measureTrackDistance(arguments.trackingDir, arguments.condition, arguments.homographyEvaluationDir,
                             arguments.outputDir, arguments.homographyPolicy, arguments.smoothingConfig)
        path = renderReport(arguments.outputDir)
        print(f"Track distances: {path}")
        return 0
    if arguments.command == "buildHeatmaps":
        from futsal.evaluation.heatmapRun import buildHeatmaps

        buildHeatmaps(arguments.trackingDir, arguments.condition, arguments.homographyEvaluationDir,
                      arguments.teamFeaturesDir, arguments.teamEvaluationDir, arguments.outputDir, arguments.config,
                      referenceEvaluationDir=arguments.referenceEvaluationDir,
                      homographyPolicy=arguments.homographyPolicy)
        path = renderReport(arguments.outputDir)
        print(f"Court heatmaps: {path}")
        return 0
    if arguments.command == "measurePossession":
        from futsal.evaluation.possessionRun import measurePossession

        if (arguments.ballTrackingDir is None) != (arguments.ballCondition is None):
            raise ValueError("--ballCondition is required with --ballTrackingDir and only valid with it.")
        measurePossession(arguments.trackingDir, arguments.condition, arguments.teamFeaturesDir,
                          arguments.teamEvaluationDir, arguments.outputDir, arguments.config,
                          ballEvaluationDir=arguments.ballEvaluationDir, ballTrackingDir=arguments.ballTrackingDir,
                          ballCondition=arguments.ballCondition, referenceEvaluationDir=arguments.referenceEvaluationDir)
        path = renderReport(arguments.outputDir)
        print(f"Team possession: {path}")
        return 0
    if arguments.command == "measureCourtZones":
        from futsal.evaluation.zoneOccupancyRun import measureCourtZones

        measureCourtZones(arguments.heatmapEvaluationDir, arguments.outputDir)
        path = renderReport(arguments.outputDir)
        print(f"Court zone occupancy: {path}")
        return 0
    if arguments.command == "measureTeamShape":
        from futsal.evaluation.teamShapeRun import measureTeamShape

        measureTeamShape(arguments.heatmapEvaluationDir, arguments.outputDir, arguments.config)
        path = renderReport(arguments.outputDir)
        print(f"Team shape: {path}")
        return 0
    if arguments.command == "benchmarkInference":
        from futsal.evaluation.inferenceCost import benchmarkInference

        result = benchmarkInference(arguments.evaluation, arguments.mediaStoreDir, arguments.outputDir,
                                    configPath=arguments.config, runSpecs=arguments.runDir, device=arguments.device,
                                    progress=lambda message: print(message, flush=True))
        if not (arguments.outputDir / "evidence/summary.json").is_file():
            print(f"Inference cost: {result['status']} without a summary; see {arguments.outputDir / 'evaluation.json'}")
            return 1
        path = renderReport(arguments.outputDir)
        print(f"Inference cost: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "extractTeamFeatures":
        from futsal.evaluation.teamFeatureRun import extractTeamFeatures

        if (arguments.trackingDir is None) != (arguments.condition is None):
            raise ValueError("--condition is required with --trackingDir and only valid with it.")
        result = extractTeamFeatures(arguments.trackingDir or arguments.playerEvaluationDir, arguments.mediaStoreDir,
                                     arguments.outputDir, arguments.config, condition=arguments.condition,
                                     device=arguments.device, progress=lambda message: print(message, flush=True))
        print(f"Team features: {result['status']}; crops: {result.get('cropCount')}; "
              f"evaluation: {arguments.outputDir / 'evaluation.json'}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "evaluateTeams":
        from futsal.evaluation.teamRun import evaluateTeams

        result = evaluateTeams(arguments.featuresDir, arguments.homographyEvaluationDir,
                               arguments.referenceEvaluationDir, arguments.outputDir, arguments.config,
                               progress=lambda message: print(message, flush=True))
        path = renderReport(arguments.outputDir)
        print(f"Team evaluation: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "compareCourtTraining":
        from futsal.evaluation.courtComparison import compareCourtTraining

        result = compareCourtTraining(arguments.baselineEvaluationDir, arguments.candidateEvaluationDir, arguments.outputDir,
                                      comparisonMode=arguments.comparisonMode)
        path = renderReport(arguments.outputDir)
        print(f"Court training comparison: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "compareConfigurations":
        from futsal.evaluation.configurationComparison import compareConfigurations

        result = compareConfigurations(arguments.baselineEvaluationDir, arguments.candidateEvaluationDir, arguments.outputDir,
                                       comparisonMode=arguments.comparisonMode)
        path = renderReport(arguments.outputDir)
        print(f"Comparison: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "evaluateConfiguration":
        from futsal.evaluation.configurationRun import evaluateConfiguration

        result = evaluateConfiguration(arguments.objectsRunDir, arguments.courtRunDir, arguments.datasetDir,
            arguments.referenceDatasetDir, arguments.config, arguments.outputDir,
            progress=lambda message: print(message, flush=True), workRoot=arguments.workRoot,
            mediaStoreDir=arguments.mediaStoreDir)
        path = renderReport(arguments.outputDir)
        print(f"Configuration evaluation: {result['status']}; report: {path}")
        return 0 if result["status"] == "completed" else 1
    if arguments.command == "reportRun":
        path = (renderReport(arguments.evaluationDir, arguments.outputDir) if arguments.evaluationDir else
                renderTrainingReport(arguments.runDir, arguments.outputDir))
        print(f"Report: {path}")
        return 0
    result = evaluateRun(arguments.runDir, arguments.datasetDir, arguments.config,
                         arguments.selection, arguments.outputDir,
                         progress=lambda message: print(message, flush=True), workRoot=arguments.workRoot,
                         mediaStoreDir=arguments.mediaStoreDir)
    path = renderReport(arguments.outputDir)
    print(f"Evaluation status: {result['status']}; report: {path}")
    return 0 if result["status"] == "completed" else 1


def generateRunReport(runDir, datasetDir, configPath, reportRoot=None, workRoot=None, mediaStoreDir=None):
    from futsal.evaluation.evaluationData import validateResearchOutput
    from futsal.evaluation.evaluationRun import evaluateRun, newEvaluationPath
    from futsal.reporting.researchReport import (
        renderReport,
        renderTrainingReport,
        updateReportIndex,
    )
    from futsal.training.trainingRun import utcNow

    runDir = Path(runDir).resolve()
    run = readJson(runDir / "run.json")
    output = newEvaluationPath(runDir) if reportRoot is None else newEvaluationPath(runDir, reportRoot=reportRoot)
    validateResearchOutput(output, [runDir, Path(datasetDir)], [Path(configPath)])
    startedAt = utcNow()
    try:
        if run["status"] == "completed":
            result = evaluateRun(runDir, datasetDir, configPath, "runValidation", output,
                                 progress=lambda message: print(message, flush=True), workRoot=workRoot,
                                 mediaStoreDir=mediaStoreDir)
            path = renderReport(output)
            return result["status"] == "completed", path
        return False, renderTrainingReport(runDir, output)
    except (Exception, KeyboardInterrupt) as error:
        output.mkdir(parents=True, exist_ok=True)
        (output / "pipelineFailure.txt").write_text(traceback.format_exc(), encoding="utf-8")
        record = readJson(output / "reportState.json") if (output / "reportState.json").is_file() else {}
        record.update({"schemaVersion": 1, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                  "startedAt": startedAt, "endedAt": utcNow(), "runId": runDir.name,
                  "purpose": run["purpose"], "selection": "runValidation", "trainingStatus": run["status"],
                  "evaluationStatus": readJson(output / "evaluation.json")["status"]
                  if (output / "evaluation.json").is_file() else "couldNotStart",
                  "error": {"type": type(error).__name__, "message": str(error)}})
        writeJson(output / "reportState.json", record)
        updateReportIndex(output.parent.parent)
        print(f"Research report failed: {error}; details: {output / 'pipelineFailure.txt'}", flush=True)
        return False, output / "reportState.json"
