import shutil
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, stagedDirectory, writeJson
from futsal.evaluation.evaluationData import validateResearchOutput
from futsal.reporting.report import atomicWrite
from futsal.reporting.researchReport import markdownTable, updateReportIndex, verifyEvaluation
from futsal.training.trainingRun import fileEvidence, utcNow


def fixed(value, digits=2):
    return "N/A" if value is None else f"{value:.{digits}f}"


def systemRows(systems, precision):
    return [[row["configuration"], row["components"], row["passes"], fixed(row["systemMedianMs"]),
             fixed(row["systemMeanMs"]), fixed(row["systemP95Ms"]), fixed(row["systemStdMs"]),
             fixed(row["fpsAtMedian"], 1), ", ".join(fixed(value) for value in row["repetitionMedianMs"]),
             fixed(row["peakAllocatedMiB"], 0), fixed(row["peakReservedMiB"], 0),
             fixed(row["parameters"] / 1e6 if row["parameters"] is not None else None),
             fixed(row["gflopsSquareInput"], 1)] for row in systems if row["precision"] == precision]


def deviceName(state):
    return next((condition["deviceName"] for condition in state["conditions"] if condition.get("deviceName")),
                state["requestedDevice"])


def protocolLines(state):
    protocol, cohort = state["protocol"], state["cohort"]
    matches = ", ".join(f"{matchId} {count}" for matchId, count in cohort["matches"].items())
    return [f"Own validation cohort `{cohort['cohortId']}`: {cohort['frames']} frames ({matches}), common to the "
            f"sealed evaluations of all components. Device: {deviceName(state)}.", "",
            f"Each frame is decoded once and passed to every component in sequence with the native predictor: input "
            f"{protocol['imgsz']}, rect {str(protocol['rect']).lower()}, batch 1, end-to-end head, confidence "
            f"{protocol['detectorConfidence']}, at most {protocol['maxDetections']} detections. Each model call is "
            "timed between CUDA synchronizations. The system time adds the model calls, the class merge and the "
            "court point selection; image decoding is reported separately. Model loading is excluded.", "",
            f"Every configuration, precision and repetition runs in a fresh worker after {protocol['warmupFrames']} "
            f"warm-up frames. There are {protocol['repetitions']} repetitions with the configuration order rotated. "
            "A worker does not start while another process uses the GPU.", "",
            "FP32 is the precision of the sealed quality evaluations. FP16 is exploratory and has no quality "
            "evaluation of its own.", ""]


def costMarkdown(summary, state):
    lines = ["# Inference cost of the detector configurations", "", *protocolLines(state)]
    for precision in state["protocol"]["precisions"]:
        lines += [f"## Detector system latency, {precision}", ""]
        lines += markdownTable(["Configuration", "Components", "Passes", "Median ms", "Mean ms", "p95 ms", "Std ms",
                                "FPS at median", "Repetition medians ms", "Peak allocated MiB", "Peak reserved MiB",
                                "Parameters (M)", "GFLOPs (960 x 960)"], systemRows(summary["systems"], precision))
    lines += ["Parameters and GFLOPs come from the fp32 workers. GFLOPs use the native square-input estimate; "
              "the timed rect input is smaller.", "", "## Component latency", ""]
    lines += markdownTable(["Configuration", "Precision", "Component", "Median ms", "p95 ms", "Preprocess ms",
                            "Inference ms", "Postprocess ms", "Mean detections"], [
        [row["configuration"], row["precision"], row["component"], fixed(row["medianMs"]), fixed(row["p95Ms"]),
         fixed(row["medianPreprocessMs"]), fixed(row["medianInferenceMs"]), fixed(row["medianPostprocessMs"]),
         fixed(row["meanDetections"], 1)] for row in summary["components"]])
    lines += ["Preprocess, inference and postprocess are the native per-call medians; the component time also "
              "includes the conversion of results to detections.", "",
              "## Team and role recovery", "",
              "Generic player configurations recover team and goalkeeper roles from torso crops, appearance "
              "embeddings, the predicted homography and per-match clustering, using the fp32 detections of the "
              "first repetition. Clustering fits a whole match, so it is offline processing; its time is divided by "
              "the frames of the match. Means are added because medians do not add.", ""]
    lines += markdownTable(["Configuration", "Online mean ms", "Online p95 ms", "Crop median ms",
                            "Embedding median ms", "Homography median ms", "Clustering per frame ms",
                            "Post-processing per frame ms", "Detector mean ms", "Detector + post-processing mean ms",
                            "Peak allocated MiB"], [
        [row["configuration"], fixed(row["onlineMeanMs"]), fixed(row["onlineP95Ms"]), fixed(row["medianCropMs"]),
         fixed(row["medianEmbeddingMs"]), fixed(row["medianHomographyMs"]), fixed(row["clusteringPerFrameMs"]),
         fixed(row["postprocessingMeanPerFrameMs"]), fixed(row["detectorMeanMs"]),
         fixed(row["systemWithPostprocessingMeanMs"]), fixed(row["peakAllocatedMiB"], 0)]
        for row in summary["postprocessing"]])
    lines += ["## Detection agreement", "",
              f"Same-class matches at IoU {state['protocol']['agreementIou']} among detections with confidence at "
              f"least {state['protocol']['retainedConfidence']}. `sealedVsFp32` checks that the timed path "
              "reproduces the evaluated predictions; `fp32VsFp16` shows how much half precision changes them. "
              "Agreement is 2 x matched / (first + second); it is not a quality metric.", ""]
    lines += markdownTable(["Configuration", "Component", "Comparison", "Matched", "First", "Second", "Agreement"], [
        [row["configuration"], row["component"], row["comparison"], row["matched"], row["firstDetections"],
         row["secondDetections"], fixed(row["agreement"], 4)] for row in summary["agreement"]])
    lines += ["## Conditions", ""]
    lines += markdownTable(["Condition", "Stage", "Status", "Frames", "GPU before", "GPU after", "Error"], [
        [condition["conditionId"], condition["stage"], condition["status"], condition.get("frames", 0),
         (condition.get("gpuBefore") or {}).get("gpu", "N/A"), (condition.get("gpuAfter") or {}).get("gpu", "N/A"),
         condition.get("error", "")] for condition in state["conditions"]])
    lines += ["GPU readings list name, temperature (C), SM and memory clocks (MHz), power (W), utilization (%) "
              "and memory used (MiB).", "",
              "## Interpretation", "",
              "These are latency and memory measurements on one machine, with batch 1, the native PyTorch "
              "predictor and sequential components. They do not establish real-time suitability on other "
              "hardware, exported runtimes, batched or concurrent execution, or the reserved test.", "",
              "## Evidence", "", "- [Summary](evidence/summary.json) and [system table](evidence/summary.csv)",
              "- [Per-frame timings by condition](evidence/conditions)", "- [Cohort](evidence/cohort.json)",
              "- [Components](evidence/components.json)", "- [Evaluation metadata](evaluation.json)",
              "- [Evidence contract](evaluationContract.json)", ""]
    return "\n".join(lines)


def writeCostReport(root, text, state, contract):
    path = root / "report.md"
    if path.exists() or (root / "reportState.json").exists():
        raise ValueError("Report output must be new; regenerate into a separate directory.")
    atomicWrite(path, text)
    writeJson(root / "reportState.json", {"schemaVersion": 1, "status": "completed", "endedAt": utcNow(),
              "purpose": state["purpose"], "selection": state["selection"], "evaluationStatus": state["status"],
              "evaluationContractId": contract["contractId"], "artifacts": [fileEvidence(path, root)]})


def indexReport(root):
    catalog = next((parent for parent in root.parents if parent.name == "reports"), None)
    if catalog:
        updateReportIndex(catalog)
    return root / "report.md"


def renderInferenceCostReport(source, state, contract, outputDir=None):
    if not (source / "evidence/summary.json").is_file():
        raise ValueError(f"The benchmark ended as {state['status']} without a summary; see evaluation.json.")
    text = costMarkdown(readJson(source / "evidence/summary.json"), state)
    if outputDir is None:
        writeCostReport(source, text, state, contract)
        return indexReport(source)

    inputDirs = [Path(component["evaluationDirectory"]) for component in state["components"].values()]
    output = validateResearchOutput(outputDir, [source, *inputDirs])
    with stagedDirectory(output, source, inputDirs) as stage:
        shutil.copytree(source / "evidence", stage / "evidence")
        for name in ("evaluation.json", "evaluationContract.json"):
            shutil.copyfile(source / name, stage / name)
        verifyEvaluation(stage)
        writeCostReport(stage, text, state, contract)
    return indexReport(output)
