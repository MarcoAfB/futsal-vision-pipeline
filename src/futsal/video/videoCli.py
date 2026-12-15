from pathlib import Path

videoCommands = {"analyzeVideo", "renderVideo", "reportVideo"}


def addVideoCommands(commands):
    analyze = commands.add_parser("analyzeVideo", help="Detect, track, assign teams and measure statistics on a clip.")
    analyze.add_argument("--video", type=Path, required=True)
    analyze.add_argument("--outputDir", type=Path, required=True)
    analyze.add_argument("--config", type=Path, default=Path("configs/video/videoAnalysis.yaml"))
    for role in ("ball", "player", "court"):
        analyze.add_argument(f"--{role}Checkpoint", type=Path, required=True)
    analyze.add_argument("--device", default="0", help="CUDA index such as 0, or cpu.")
    analyze.add_argument("--startFrame", type=int, default=0)
    analyze.add_argument("--endFrame", type=int, help="Last frame, inclusive; the end of the video by default.")
    analyze.add_argument("--courtLength", type=float)
    analyze.add_argument("--courtWidth", type=float)
    analyze.add_argument("--layers", default="boxes,ball",
                         help="Annotated video layers: boxes, ball, court, landmarks, minimap, possession; all; none.")
    analyze.add_argument("--outputScale", type=float, default=1.0)
    analyze.add_argument("--noReport", action="store_true", help="Skip the Markdown report and figures.")
    render = commands.add_parser("renderVideo", help="Draw a sealed clip analysis onto its video again.")
    render.add_argument("--analysisDir", type=Path, required=True)
    render.add_argument("--video", type=Path, required=True)
    render.add_argument("--output", type=Path, required=True, help="New .mp4 file.")
    render.add_argument("--layers", default="boxes,ball")
    render.add_argument("--outputScale", type=float, default=1.0)
    report = commands.add_parser("reportVideo", help="Write the report of a sealed clip analysis.")
    report.add_argument("--analysisDir", type=Path, required=True)
    report.add_argument("--outputDir", type=Path, help="New directory; <analysisDir>/report by default.")


def writeReport(analysisDir, outputDir=None):
    try:
        from futsal.reporting.videoReport import writeVideoReport

        path = writeVideoReport(analysisDir, outputDir)
    except ImportError as error:
        print(f"Report skipped ({error}); install the reporting extra and run reportVideo.")
        return None
    print(f"Report: {path}")
    return path


def handleVideoCommand(arguments):
    from futsal.video.videoRendering import parseLayers

    if arguments.command == "reportVideo":
        return 0 if writeReport(arguments.analysisDir, arguments.outputDir) else 1
    layers = parseLayers(arguments.layers)
    if arguments.command == "renderVideo":
        from futsal.video.videoAnalysis import renderAnalysis

        renderAnalysis(arguments.analysisDir, arguments.video, arguments.output, layers,
                       outputScale=arguments.outputScale, progress=lambda message: print(message, flush=True))
        return 0
    from futsal.video.videoAnalysis import analyzeVideo

    checkpoints = {role: getattr(arguments, f"{role}Checkpoint") for role in ("ball", "player", "court")}
    state = analyzeVideo(arguments.video, arguments.outputDir, configPath=arguments.config, checkpoints=checkpoints,
                         device=arguments.device, startFrame=arguments.startFrame, endFrame=arguments.endFrame,
                         courtLength=arguments.courtLength, courtWidth=arguments.courtWidth, layers=layers,
                         outputScale=arguments.outputScale, progress=lambda message: print(message, flush=True))
    print(f"Video analysis {state['status']}: {arguments.outputDir}")
    if not arguments.noReport:
        writeReport(arguments.outputDir)
    return 0
