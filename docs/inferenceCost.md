# Inference cost of the detector configurations

`benchmarkInference` measures the latency and GPU memory of the four detector
configurations on the own validation frames shared by all their components:
one unified model, detailed objects plus court, ball and generic player plus
court, and separate ball, player and court models. It reads the sealed
`runValidation` evaluation of each component and loads the evaluated checkpoint.
The command runs inference and needs the training extra and a CUDA device. Team
recovery timing also needs the `teamFeatures` and `teamClustering` extras and the
cached SigLIP snapshot.

```text
uv run python -m futsal benchmarkInference --evaluation unified=<archive> --evaluation detailed=<archive> --evaluation ballPlayer=<archive> --evaluation ball=<archive> --evaluation player=<archive> --evaluation court=<archive> --mediaStoreDir <store> --outputDir <new output> --device 0
uv run python -m futsal reportRun --evaluationDir <benchmark output> --outputDir <new report>
```

On the server, `scripts/runInferenceCost.sh` reads the six `LABEL=PATH` entries
from `FUTSAL_COST_EVALUATIONS`. A checkpoint is taken from the training directory
recorded in its evaluation; `--runDir LABEL=PATH` names a run that has moved.

## Inputs and protocol

`configs/evaluation/inferenceCost.yaml` pins the SHA-256 of the six YOLO26m
checkpoints that produced the four-configuration quality comparison. Each
evaluation must be sealed, completed and validation-only. Its final stage must
have the declared task and checkpoint, and the checkpoint file must still hash to
it. The cohort is the intersection of the sealed validation records. Every
component must agree on image hash, match, source, frame index and dimensions,
and the declared frame counts per match must hold. Images are resolved by hash
through the media store. The reserved test is never read.

Each frame is decoded once and passed to every component in sequence through the
native predictor. The predictor uses input 960, minimal letterbox (`rect`),
batch 1, the end-to-end head, the evaluation confidence floor and its maximum
detection count. Each model call is timed between CUDA synchronizations. It
includes conversion of the result to detections, and the native preprocess,
inference and postprocess times are recorded beside it. The system time adds the
model calls, the merge into one class space and the court point selection
(best confidence per landmark). Image decoding is reported separately and model
loading is excluded.

Every configuration, precision and repetition runs in a separate worker process
after a fixed number of warm-up frames. The configuration order rotates between
repetitions. Before each worker, `nvidia-smi` records the GPU state and the
command refuses to start a worker while another process uses the GPU. FP32 is
the precision of the sealed quality evaluations. FP16 is exploratory and has no
quality evaluation of its own.

Configurations with a generic player detector need team and goalkeeper recovery.
A post-processing worker replays the stored fp32 detections of the first
repetition. Per frame it times torso crops, the appearance embedding and the
predicted homography with side evidence. Per match it times UMAP, KMeans and the
role rules. It reuses `teamFeatures.yaml`, `teamAssignment.yaml`,
`homography.yaml` and `courtGeometry.yaml` unchanged. Clustering fits a whole
match, so its time is divided by the frames of that match and reported as
offline processing.

## Outputs

| Output | Contents |
| --- | --- |
| `evidence/summary.json` and `summary.csv` | System latency (mean, median, p95, std, per-repetition medians), FPS at the median, peak memory, parameters and GFLOPs per configuration and precision; component latency; team recovery cost; detection agreement. |
| `evidence/conditions/<condition>/frames.csv` | Per-frame decode, component, merge, point and system times, or post-processing stage times. |
| `evidence/conditions/<condition>/worker.json` | Load times, peak allocated and reserved memory, native arguments including the letterboxed input shape, and static cost for the first fp32 workers. |
| `evidence/conditions/<condition>/predictions.jsonl` | First-repetition detections at the retained confidence, used for agreement and team recovery. |
| `evidence/cohort.json` and `components.json` | Frame cohort and component identities, including checkpoint hashes and sizes. |

The evaluation contract binds these outputs, the inputs, the configuration files
and a code snapshot. `reportRun` regenerates the report from the sealed evidence.

## Interpretation

Agreement counts same-class detections matched at IoU 0.5 between two prediction
sets. `sealedVsFp32` checks that the timed path reproduces the evaluated
predictions before cost is paired with quality. The sealed evaluations ran through
the native validator, whose rect batches add their own padding (for 16:9 frames at
960, likely 576 rows instead of the predictor's 544). The worker records the
letterboxed shape it timed, and small disagreements are expected from that
difference. `fp32VsFp16` shows how much half precision changes the detections.
Agreement is not a quality metric.

The results describe batch 1 on one GPU with the PyTorch predictor and sequential
components. They do not predict exported runtimes, batched or concurrent
execution, other hardware or real-time suitability. GFLOPs use the native
square-input estimate, while the timed rect input is smaller.
