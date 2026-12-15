import json

import numpy as np

from futsal.evaluation.homographyMetrics import predictedHomography
from futsal.inventory.catalog import hashFile
from futsal.teams.appearanceFeatures import colorHistogram, loadSiglip, siglipEmbeddings
from futsal.teams.athleteCrops import cropImage, detectionCrops
from futsal.video.videoConfig import roleClasses

roles = ("ball", "player", "court")


def verifyCheckpoints(checkpoints, models):
    """Every role's checkpoint file must hash to the manifest; returns its identity."""
    identities = {}
    for role in roles:
        path = checkpoints[role].resolve()
        if not path.is_file():
            raise ValueError(f"The {role} checkpoint does not exist: {path}.")
        digest = hashFile(path)
        if digest != models[role]["checkpointSha256"]:
            raise ValueError(f"The {role} checkpoint does not match the video configuration hash "
                             f"({digest[:12]} instead of {models[role]['checkpointSha256'][:12]}).")
        identities[role] = {"path": str(path), "sha256": digest, **models[role]}
    return identities


def loadDetectors(identities, settings, device, trackerPath):
    from futsal.tracking.trackingBackend import NativeTracker

    detection = settings["video"]["detection"]
    detectorConfig = {"imgsz": detection["imgsz"], "rect": detection["rect"], "seed": detection["seed"],
                      "detectorConfidence": detection["confidenceFloor"], "maxDetections": detection["maxDetections"]}
    return {role: NativeTracker(identities[role]["path"], identities[role]["modelSize"], roleClasses[role],
                                settings["tracking"] if role == "player" else detectorConfig, device,
                                trackerPath if role == "player" else None) for role in roles}


def torchDevice(device):
    return f"cuda:{device}" if str(device).isdigit() else str(device)


def appearanceEmbedder(settings, device):
    """Embedding function of the feature kind the team assignment clusters, and its evidence."""
    kind, features = settings["teamAssignment"]["featureKind"], settings["teamFeatures"]
    if kind == "colorHistogram":
        def embed(crops):
            return np.array([colorHistogram(crop, features["histogramBins"]) for crop in crops],
                            dtype=np.float32).reshape(len(crops), -1)
        return embed, {"featureKind": kind}
    encoder, evidence = loadSiglip(features["siglipModel"], features["siglipRevision"], torchDevice(device))
    return (lambda crops: siglipEmbeddings(crops, encoder, features["batchSize"])), {"featureKind": kind,
                                                                                    "model": evidence}


def clipRecord(clip, frameIndex):
    return {"recordId": f"{clip['clipId']}:{frameIndex:07d}", "matchId": clip["clipId"], "sourceId": clip["clipId"],
            "segmentId": clip["segmentId"], "frameIndex": frameIndex,
            "seconds": frameIndex / clip["framesPerSecond"], "dimensions": clip["dimensions"]}


class CropFeatures:
    """Torso crops embedded in batches so that a clip never holds every crop image in memory."""

    def __init__(self, embed, batchSize):
        self.embed, self.batchSize = embed, batchSize
        self.pending, self.batches, self.count = [], [], 0

    def add(self, crop):
        self.pending.append(crop)
        self.count += 1
        if len(self.pending) >= self.batchSize:
            self.flush()
        return self.count - 1

    def flush(self):
        if self.pending:
            self.batches.append(np.asarray(self.embed(self.pending), dtype=np.float32))
            self.pending = []

    def features(self):
        self.flush()
        return np.concatenate(self.batches) if self.batches else np.zeros((0, 0), dtype=np.float32)


def frameCrops(record, image, players, config, features):
    rows = []
    for item in detectionCrops({"detections": players, "dimensions": record["dimensions"]}, config):
        featureIndex = None
        if item["torsoBox"] is not None:
            featureIndex = features.add(cropImage(image, item["torsoBox"]).copy())
        rows.append({key: record[key] for key in ("recordId", "matchId", "segmentId", "frameIndex")} |
                    {"featureIndex": featureIndex, **item})
    return rows


def inferClip(frames, detectors, embed, settings, court, clip, evidenceDir, progress):
    """First pass: detections, the frame's own court homography and torso embeddings, written as they come."""
    homography, teamFeatures = settings["homography"], settings["teamFeatures"]
    features = CropFeatures(embed, teamFeatures["batchSize"])
    counts = {"frames": 0, "crops": 0}
    with (evidenceDir / "frames.jsonl").open("x", encoding="utf-8", newline="\n") as frameStream, \
            (evidenceDir / "crops.jsonl").open("x", encoding="utf-8", newline="\n") as cropStream:
        for frameIndex, image in frames:
            record = clipRecord(clip, frameIndex)
            if [image.shape[1], image.shape[0]] != record["dimensions"]:
                raise ValueError(f"Frame {frameIndex} changes the video dimensions.")
            outputs = {role: detectors[role].predict(image, clip["segmentId"]) for role in roles}
            estimate = predictedHomography({"detections": outputs["court"]}, court, record["dimensions"], homography,
                                           homography["pointConfidence"])
            row = {**record, **outputs, "homography": estimate}
            frameStream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
            for crop in frameCrops(record, image, outputs["player"], teamFeatures, features):
                cropStream.write(json.dumps(crop, sort_keys=True, allow_nan=False) + "\n")
                counts["crops"] += 1
            counts["frames"] += 1
            if counts["frames"] % 100 == 0:
                progress(f"Frames analysed: {counts['frames']}")
    if not counts["frames"]:
        raise ValueError("The requested frame range contains no decodable frame.")
    embeddings = features.features()
    np.savez(evidenceDir / "embeddings.npz", features=embeddings)
    return {**counts, "embeddedCrops": int(embeddings.shape[0])}
