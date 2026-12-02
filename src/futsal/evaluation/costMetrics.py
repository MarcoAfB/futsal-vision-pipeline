import csv

import numpy as np

from futsal.evaluation.evaluationData import readJsonLines
from futsal.evaluation.evaluationMetrics import matchBoxes
from futsal.evaluation.homographyMetrics import nearestRank

mebibyte = 1024 ** 2


def latencyStats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {"count": 0, "mean": None, "median": None, "p95": None, "std": None, "min": None, "max": None}
    return {"count": len(values), "mean": float(values.mean()), "median": float(np.median(values)),
            "p95": nearestRank(values, 0.95), "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()), "max": float(values.max())}


def readFrames(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{key: value if key in {"recordId", "matchId", "homographyStatus"} else float(value)
                 for key, value in row.items()} for row in csv.DictReader(stream)]


def completedConditions(state, stage, configuration, precision=None):
    return [condition for condition in state["conditions"] if condition["stage"] == stage
            and condition["configuration"] == configuration and condition["status"] == "completed"
            and (precision is None or condition["precision"] == precision)]


def detectorSummary(root, state):
    protocol = state["protocol"]
    systems, components = [], []
    for configuration, labels in protocol["configurations"].items():
        for precision in protocol["precisions"]:
            conditions = completedConditions(state, "detector", configuration, precision)
            if not conditions:
                continue
            frames = {condition["conditionId"]: readFrames(root / condition["evidenceDirectory"] / "frames.csv")
                      for condition in conditions}
            pooled = [row for rows in frames.values() for row in rows]
            system = latencyStats([row["systemMs"] for row in pooled])
            static = next((condition["staticCost"] for condition in conditions if condition.get("staticCost")), {})
            systems.append({
                "configuration": configuration, "precision": precision, "components": "+".join(labels),
                "passes": len(labels), "repetitions": len(conditions), "frames": system["count"],
                **{f"system{key.capitalize()}Ms": value for key, value in system.items() if key != "count"},
                "fpsAtMedian": 1000 / system["median"],
                "repetitionMedianMs": [float(np.median([row["systemMs"] for row in rows])) for rows in frames.values()],
                "mergeAndPointsMeanMs": float(np.mean([row["mergeMs"] + row["pointsMs"] for row in pooled])),
                "decodeMedianMs": float(np.median([row["decodeMs"] for row in pooled])),
                "peakAllocatedMiB": max(condition.get("peakAllocatedBytes", 0) for condition in conditions) / mebibyte,
                "peakReservedMiB": max(condition.get("peakReservedBytes", 0) for condition in conditions) / mebibyte,
                "parameters": sum(item["parameters"] for item in static.values()) if static else None,
                "gflopsSquareInput": sum(item["gflopsSquareInput"] for item in static.values()) if static else None,
            })
            for label in labels:
                total = latencyStats([row[f"{label}Ms"] for row in pooled])
                components.append({
                    "configuration": configuration, "precision": precision, "component": label,
                    "medianMs": total["median"], "p95Ms": total["p95"],
                    **{f"median{name}Ms": float(np.median([row[f"{label}{name}Ms"] for row in pooled]))
                       for name in ("Preprocess", "Inference", "Postprocess")},
                    "meanDetections": float(np.mean([row[f"{label}Detections"] for row in pooled])),
                    **(static.get(label) or {}),
                })
    return {"systems": systems, "components": components}


def postprocessingSummary(root, state, systems):
    detectorMeans = {row["configuration"]: row["systemMeanMs"] for row in systems if row["precision"] == "fp32"}
    rows = []
    for configuration in state["protocol"]["teamRecovery"]:
        conditions = completedConditions(state, "postprocess", configuration)
        if not conditions:
            continue
        pooled, amortized = [], []
        for condition in conditions:
            folder = root / condition["evidenceDirectory"]
            frames = readFrames(folder / "frames.csv")
            pooled += frames
            amortized.append(sum(row["clusteringMs"] for row in readFrames(folder / "matches.csv")) / len(frames))
        online = latencyStats([row["cropMs"] + row["embeddingMs"] + row["homographyMs"] for row in pooled])
        perFrame = online["mean"] + float(np.mean(amortized))
        rows.append({
            "configuration": configuration, "repetitions": len(conditions), "frames": online["count"],
            "onlineMeanMs": online["mean"], "onlineMedianMs": online["median"], "onlineP95Ms": online["p95"],
            **{f"median{name}Ms": float(np.median([row[f"{name[0].lower()}{name[1:]}Ms"] for row in pooled]))
               for name in ("Crop", "Embedding", "Homography")},
            "clusteringPerFrameMs": float(np.mean(amortized)), "postprocessingMeanPerFrameMs": perFrame,
            "detectorMeanMs": detectorMeans.get(configuration),
            "systemWithPostprocessingMeanMs": detectorMeans[configuration] + perFrame
            if configuration in detectorMeans else None,
            "meanCrops": float(np.mean([row["crops"] for row in pooled])),
            "peakAllocatedMiB": max(condition.get("peakAllocatedBytes", 0) for condition in conditions) / mebibyte,
        })
    return rows


def detectionAgreement(first, second, iou):
    """Count same-class detections matched at the IoU threshold between two aligned prediction lists."""
    matched = firstCount = secondCount = 0
    for left, right in zip(first, second, strict=True):
        matched += len(matchBoxes(left, right, iou, sameClass=True))
        firstCount, secondCount = firstCount + len(left), secondCount + len(right)
    total = firstCount + secondCount
    return {"matched": matched, "firstDetections": firstCount, "secondDetections": secondCount,
            "agreement": 2 * matched / total if total else None}


def agreementSummary(root, state, sealedPredictions, cohort):
    protocol = state["protocol"]
    confidence, iou = protocol["retainedConfidence"], protocol["agreementIou"]
    recordIds = [row["recordId"] for row in cohort]
    sealed = {label: {row["recordId"]: [item for item in row["detections"] if item["confidence"] >= confidence]
                      for row in rows} for label, rows in sealedPredictions.items()}
    rows = []
    for configuration, labels in protocol["configurations"].items():
        benchmark = {}
        for precision in protocol["precisions"]:
            first = [condition for condition in completedConditions(state, "detector", configuration, precision)
                     if condition["repetition"] == 1]
            if first:
                predictions = readJsonLines(root / first[0]["evidenceDirectory"] / "predictions.jsonl")
                if [row["recordId"] for row in predictions] != recordIds:
                    raise ValueError(f"{first[0]['conditionId']}: stored predictions do not follow the cohort.")
                benchmark[precision] = predictions
        for label in labels:
            if "fp32" in benchmark:
                fp32 = [row["components"][label] for row in benchmark["fp32"]]
                rows.append({"configuration": configuration, "component": label, "comparison": "sealedVsFp32",
                             **detectionAgreement([sealed[label][recordId] for recordId in recordIds], fp32, iou)})
                if "fp16" in benchmark:
                    rows.append({"configuration": configuration, "component": label, "comparison": "fp32VsFp16",
                                 **detectionAgreement(fp32, [row["components"][label] for row in benchmark["fp16"]],
                                                      iou)})
    return rows
