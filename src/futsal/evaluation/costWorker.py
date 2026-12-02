import argparse
import csv
import json
import time
import traceback
from pathlib import Path

from futsal.datasets.datasetFiles import readJson, writeJson
from futsal.evaluation.configurationBackend import selectGlobalDetections
from futsal.evaluation.homographyMetrics import predictedCandidates
from futsal.inventory.catalog import hashFile
from futsal.tracking.trackingBackend import resultDetections
from futsal.training.trainingBackend import initializeBackend
from futsal.training.trainingRun import utcNow


class Clock:
    """Wall-clock milliseconds that wait for queued CUDA work before each reading."""

    def __init__(self, device):
        import torch

        self.torch, self.cuda = torch, device != "cpu"

    def now(self):
        if self.cuda:
            self.torch.cuda.synchronize()
        return time.perf_counter_ns()

    @staticmethod
    def elapsed(start, end):
        return (end - start) / 1e6


def torchDevice(device):
    return "cpu" if device == "cpu" else f"cuda:{device}"


def startMemoryTracking(device):
    import torch

    if device == "cpu":
        return
    target = torchDevice(device)
    # Memory statistics raise "Invalid device argument" until the device has an allocation.
    torch.cuda.set_device(target)
    torch.empty(1, device=target)
    torch.cuda.reset_peak_memory_stats(target)


def readImage(path, reference):
    import cv2

    image = cv2.imread(path)
    if image is None or [image.shape[1], image.shape[0]] != reference["dimensions"]:
        raise ValueError(f"Cannot decode expected image: {reference['recordId']}.")
    return image


def loadDetectors(request):
    from ultralytics import YOLO

    detectors, loadSeconds = [], {}
    for component in request["components"]:
        if hashFile(Path(component["checkpoint"])) != component["checkpointSha256"]:
            raise ValueError(f"{component['label']}: checkpoint changed before worker execution.")
        started = time.perf_counter()
        model = YOLO(component["checkpoint"])
        native = model.model
        if not native.end2end or list(native.names.values()) != component["classNames"]:
            raise ValueError(f"{component['label']}: checkpoint must be end-to-end with the sealed class names.")
        native.eval().float()
        loadSeconds[component["label"]] = time.perf_counter() - started
        detectors.append((component, model))
    return detectors, loadSeconds


def predictArguments(request):
    config = request["config"]
    return {"imgsz": config["imgsz"], "rect": config["rect"], "batch": 1, "half": request["precision"] == "fp16",
            "device": request["device"], "seed": config["seed"], "deterministic": True, "workers": 0,
            "conf": config["detectorConfidence"], "max_det": config["maxDetections"], "nms": False, "end2end": True,
            "augment": False, "verbose": False, "plots": False, "save": False, "save_txt": False,
            "save_crop": False, "show": False}


def classMaps(components):
    maps, offset = [], 0
    for component in components:
        maps.append({index: offset + index for index in range(len(component["classNames"]))})
        offset += len(component["classNames"])
    return maps


def frameFields(labels):
    fields = ["recordId", "matchId", "decodeMs", "systemMs", "mergeMs", "pointsMs", "landmarks"]
    for label in labels:
        fields += [f"{label}{name}" for name in ("Ms", "PreprocessMs", "InferenceMs", "PostprocessMs", "Detections")]
    return fields


def runSystem(detectors, maps, image, reference, request, clock, arguments):
    row, outputs, total = {}, {}, 0.0
    for component, model in detectors:
        label = component["label"]
        start = clock.now()
        result = model.predict(image, **arguments)[0]
        detections = resultDetections(result, tracked=False, classNames=component["classNames"])
        elapsed = Clock.elapsed(start, clock.now())
        total += elapsed
        outputs[label] = detections
        row.update({f"{label}Ms": elapsed, f"{label}Detections": len(detections),
                    **{f"{label}{name.capitalize()}Ms": result.speed[name]
                       for name in ("preprocess", "inference", "postprocess")}})
    start = clock.now()
    merged = selectGlobalDetections([(component["label"], outputs[component["label"]], classMap)
                                     for (component, _), classMap in zip(detectors, maps, strict=True)],
                                    request["config"]["maxDetections"])
    middle = clock.now()
    court = request["courts"][reference["matchId"]]
    points = predictedCandidates({"detections": merged}, court, request["pointConfidence"], reference["dimensions"])
    end = clock.now()
    row.update(mergeMs=Clock.elapsed(start, middle), pointsMs=Clock.elapsed(middle, end), landmarks=len(points))
    row["systemMs"] = total + row["mergeMs"] + row["pointsMs"]
    return row, outputs


def retained(detections, confidence):
    return [{key: item[key] for key in ("classId", "className", "confidence", "box")}
            for item in detections if item["confidence"] >= confidence]


def staticCost(detectors, imgsz):
    from ultralytics.utils.torch_utils import get_flops, get_num_params

    return {component["label"]: {"parameters": get_num_params(model.model),
                                 "gflopsSquareInput": get_flops(model.model, imgsz)}
            for component, model in detectors}


def runDetectors(request, root, state):
    import torch

    device = request["device"]
    startMemoryTracking(device)
    detectors, state["loadSeconds"] = loadDetectors(request)
    maps, clock, arguments = classMaps(request["components"]), Clock(device), predictArguments(request)
    references, images = request["references"], request["images"]
    for reference, path in zip(references[:request["config"]["warmupFrames"]], images, strict=False):
        runSystem(detectors, maps, readImage(path, reference), reference, request, clock, arguments)
    labels = [component["label"] for component in request["components"]]
    predictions = (root / "predictions.jsonl").open("x", encoding="utf-8", newline="\n") \
        if request["savePredictions"] else None
    try:
        with (root / "frames.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=frameFields(labels))
            writer.writeheader()
            for reference, path in zip(references, images, strict=True):
                start = time.perf_counter_ns()
                image = readImage(path, reference)
                decodeMs = Clock.elapsed(start, time.perf_counter_ns())
                row, outputs = runSystem(detectors, maps, image, reference, request, clock, arguments)
                writer.writerow({"recordId": reference["recordId"], "matchId": reference["matchId"],
                                 "decodeMs": decodeMs, **row})
                if predictions is not None:
                    confidence = request["config"]["retainedConfidence"]
                    predictions.write(json.dumps({"recordId": reference["recordId"],
                                                  "dimensions": reference["dimensions"],
                                                  "components": {label: retained(outputs[label], confidence)
                                                                 for label in labels}}, allow_nan=False) + "\n")
                state["frames"] += 1
    finally:
        if predictions is not None:
            predictions.close()
    if device != "cpu":
        state.update(peakAllocatedBytes=torch.cuda.max_memory_allocated(torchDevice(device)),
                     peakReservedBytes=torch.cuda.max_memory_reserved(torchDevice(device)),
                     deviceName=torch.cuda.get_device_name(torchDevice(device)))
    sample = readImage(images[0], references[0])
    state["nativeArguments"] = {component["label"]: {
        "half": bool(model.predictor.model.fp16), "requestedSize": model.predictor.imgsz,
        "letterboxedShape": list(model.predictor.preprocess([sample]).shape),
        "rect": bool(model.predictor.args.rect), "end2end": bool(model.predictor.model.end2end),
        "device": str(model.predictor.device)} for component, model in detectors}
    state["cudnnBenchmark"] = bool(torch.backends.cudnn.benchmark)
    if request["staticCost"]:
        state["staticCost"] = staticCost(detectors, request["config"]["imgsz"])
    for component in request["components"]:
        if hashFile(Path(component["checkpoint"])) != component["checkpointSha256"]:
            raise ValueError(f"{component['label']}: checkpoint changed during worker execution.")


postFields = ["recordId", "matchId", "crops", "cropMs", "embeddingMs", "homographyMs", "landmarks",
              "homographyStatus"]


def appearanceFeatures(crops, encoder, request):
    import numpy as np

    from futsal.teams.appearanceFeatures import colorHistogram, siglipEmbeddings

    if encoder is not None:
        return siglipEmbeddings(crops, encoder, request["teamFeatures"]["batchSize"])
    bins = request["teamFeatures"]["histogramBins"]
    return np.array([colorHistogram(crop, bins) for crop in crops], dtype=np.float32).reshape(
        len(crops), int(np.prod(bins)))


def processFrame(image, reference, prediction, encoder, request, clock):
    from futsal.evaluation.homographyMetrics import predictedHomography
    from futsal.teams.athleteCrops import cropImage, detectionCrops
    from futsal.teams.sideEvidence import frameEvidence

    components, homography = prediction["components"], request["homography"]
    start = clock.now()
    rows = detectionCrops({"detections": components[request["playerLabel"]], "dimensions": reference["dimensions"]},
                          request["teamFeatures"])
    crops = [cropImage(image, row["torsoBox"]).copy() for row in rows if row["torsoBox"] is not None]
    cropped = clock.now()
    features = appearanceFeatures(crops, encoder, request)
    embedded = clock.now()
    estimate = predictedHomography({"detections": components[request["courtLabel"]]},
                                   request["courts"][reference["matchId"]], reference["dimensions"], homography,
                                   homography["pointConfidence"])
    evidence = frameEvidence({"prediction": estimate}, request["teamAssignment"]["homographyStatuses"])
    end = clock.now()
    row = {"recordId": reference["recordId"], "matchId": reference["matchId"], "crops": len(crops),
           "cropMs": Clock.elapsed(start, cropped), "embeddingMs": Clock.elapsed(cropped, embedded),
           "homographyMs": Clock.elapsed(embedded, end), "landmarks": len(estimate["candidates"]),
           "homographyStatus": estimate["status"]}
    return row, rows, features, evidence


def clusterMatches(cropRows, features, frames, request, clock):
    import numpy as np

    from futsal.evaluation.teamRun import matchPositions
    from futsal.teams.clusterRoles import assignMatch

    results = []
    for matchId in sorted({row["matchId"] for row in cropRows}):
        rows = [row for row in cropRows if row["matchId"] == matchId and row["featureIndex"] is not None]
        start = clock.now()
        positions = matchPositions(rows, frames)
        assignMatch(features[[row["featureIndex"] for row in rows]], np.array([row["clean"] for row in rows]),
                    positions, [frames[row["recordId"]]["sideVote"] for row in rows],
                    [row["recordId"] for row in rows], request["courts"][matchId], request["teamAssignment"])
        results.append({"matchId": matchId, "crops": len(rows), "clusteringMs": Clock.elapsed(start, clock.now())})
    return results


def runPostprocessing(request, root, state):
    import numpy as np
    import torch

    from futsal.evaluation.evaluationData import readJsonLines

    device = request["device"]
    startMemoryTracking(device)
    encoder = None
    if request["teamAssignment"]["featureKind"] == "siglip":
        from futsal.teams.appearanceFeatures import loadSiglip

        started = time.perf_counter()
        encoder, state["model"] = loadSiglip(request["teamFeatures"]["siglipModel"],
                                             request["teamFeatures"]["siglipRevision"], torchDevice(device))
        state["loadSeconds"] = {"appearance": time.perf_counter() - started}
    predictions = {row["recordId"]: row for row in readJsonLines(Path(request["predictionsPath"]))}
    clock, references, images = Clock(device), request["references"], request["images"]
    for reference, path in zip(references[:request["config"]["warmupFrames"]], images, strict=False):
        processFrame(readImage(path, reference), reference, predictions[reference["recordId"]], encoder, request, clock)
    cropRows, features, frames = [], [], {}
    with (root / "frames.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=postFields)
        writer.writeheader()
        for reference, path in zip(references, images, strict=True):
            row, rows, frameFeatures, frames[reference["recordId"]] = processFrame(
                readImage(path, reference), reference, predictions[reference["recordId"]], encoder, request, clock)
            offset = sum(len(item) for item in features)
            index = 0
            for item in rows:
                featureIndex = None
                if item["torsoBox"] is not None:
                    featureIndex, index = offset + index, index + 1
                cropRows.append({**item, "recordId": reference["recordId"], "matchId": reference["matchId"],
                                 "featureIndex": featureIndex})
            features.append(frameFeatures)
            writer.writerow(row)
            state["frames"] += 1
    matches = clusterMatches(cropRows, np.concatenate(features), frames, request, clock)
    with (root / "matches.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["matchId", "crops", "clusteringMs"])
        writer.writeheader()
        writer.writerows(matches)
    if device != "cpu":
        state.update(peakAllocatedBytes=torch.cuda.max_memory_allocated(torchDevice(device)),
                     peakReservedBytes=torch.cuda.max_memory_reserved(torchDevice(device)),
                     deviceName=torch.cuda.get_device_name(torchDevice(device)))


def runWorker(requestPath):
    request = readJson(requestPath)
    root = Path(requestPath).parent
    state = {"status": "running", "startedAt": utcNow(), "frames": 0, "mode": request["mode"]}
    try:
        initializeBackend(root / "runtime", request["config"]["numThreads"])
        from ultralytics.utils.torch_utils import init_seeds

        init_seeds(request["config"]["seed"], deterministic=True)
        (runDetectors if request["mode"] == "detector" else runPostprocessing)(request, root, state)
        state["status"] = "completed"
    except (Exception, KeyboardInterrupt) as error:
        state.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                     error=f"{type(error).__name__}: {error}")
        (root / "failure.txt").write_text(traceback.format_exc(), encoding="utf-8")
    finally:
        state["endedAt"] = utcNow()
        writeJson(root / "worker.json", state)
    return 0 if state["status"] == "completed" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    raise SystemExit(runWorker(parser.parse_args().request))
