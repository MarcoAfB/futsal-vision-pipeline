# YOLO26 training

## Model size

All training profiles accept YOLO26 `n`, `s`, `m`, `l` and `x`, including the
curriculum, independent object/player/ball/court tasks, pilots and CPU smoke.
Existing profiles default to `modelSize: n`. Set `modelSize` in the YAML or pass
`--modelSize` to override it for one run; the CLI value takes precedence.

```text
uv run python -m futsal prepareWeights --modelSize s --outputDir data/modelWeights/yolo26s
uv run python -m futsal train --datasetDir data/views/allDetection --mediaStoreDir data/mediaStore --config configs/training/detailedObjects.yaml --modelSize s --weights data/modelWeights/yolo26s/yolo26s.pt --outputDir outputs/training/objectsSSeed42
```

Use an existing compatible dataset/view and its media store. Prepare weights once
per size and reuse them; training requires the explicitly selected official weights
and their `weights.json`. A size/provenance mismatch fails before creating the run.
Training never downloads replacement weights or adjusts batch/resolution automatically.

The source YAML is archived unchanged. `inputs/resolvedTraining.json`, `run.json`
and configuration/method identities record the effective size and any CLI override.
One size applies to every stage of a curriculum. Continuation requires the same
effective configuration and weights. `scripts/runServerTraining.py` also accepts
`--modelSize`, uses it in preflight and forwards it to training; a required resource
pilot must match that size, initialization and resource profile.

The existing detailed-object/court joint evaluator accepts independent model
sizes. It verifies each checkpoint's actual scale and records model/weight hashes
per component. Its other shared-protocol requirements still apply, including
matching batch, resolution, seed and code snapshots. Standalone validation also
checks that checkpoint scale agrees with the archived training configuration.

## Environment

The training extra pins the technical CPU reference environment: PyTorch 2.9.1,
torchvision 0.24.1 and ultralytics-opencv-headless 8.4.190 on Python 3.12/3.13.
PyTorch wheels come from the official CPU index. The default installation does
not require training packages; dataset commands import no training backend.

```text
uv sync --locked --extra training --extra reporting
uv run --extra training python -m futsal inspectEnvironment --device cpu --outputDir outputs/environment/localCpu
```

Environment inspection records installed versions, CPU/disk information, available
CUDA devices and a small tensor operation on the explicitly requested device.
Missing dependencies or an unavailable GPU produce a report with ready=false and
exit code 1. Input/output failures return 2. No device fallback is performed.
The report can later be collected on UTFPR; its CUDA compatibility is not assumed.

The mutually exclusive `trainingGpu` extra selects the same PyTorch/torchvision
pair from the explicit CUDA 12.6 index. Choose one backend per environment:

```text
uv sync --locked --python /usr/bin/python3.12 --extra trainingGpu --extra reporting
uv run --locked --python /usr/bin/python3.12 --extra trainingGpu --extra reporting python -m futsal inspectEnvironment --device 0 --outputDir outputs/environment/gpuCheck
```

Use the actual interpreter path installed on the server. Driver inspection,
CUDA tensor execution and the requested device must succeed; there is no CPU
fallback. Driver/library mismatch stderr is retained in the environment report.
Installing a CUDA wheel does not fix a mismatched system driver. The reporting
extra is needed for train's automatic post-training presentation.
Readiness also rejects a torch/torchvision pair or headless backend version that
differs from the pinned reference, even if packages are present. The inherited
CUDA_VISIBLE_DEVICES value is recorded to retain scheduler-visible device mapping.

Ordinary tests stay offline and exclude the trainingIntegration marker. Native
training tests are explicitly selected with that marker and the training extra.

## Official initial weights

```text
uv run python -m futsal prepareWeights --modelSize n --outputDir data/modelWeights/yolo26n
```

This explicitly downloads the requested detection checkpoint from the official
ultralytics/assets v8.4.0 release. A sidecar records origin, size and observed
SHA-256. Existing destinations are refused and failed downloads are not published.
Training requires the checkpoint and its matching sidecar and performs no implicit
weight download. The SHA-256 binds the observed file; it is not an external signature.

## Development subsets

`configs/training/yolo26Smoke.yaml` declares a CPU-only, FP32, one-epoch technical
smoke run with 32 training records per stage and 16 shared validation records.
Selection first covers available classes greedily, breaking ties and filling slots
by SHA-256 of the seed, selection namespace, and record ID. Validation candidates
are the intersection of eligible records across the requested stages. Every
available validation class is retained; `lowerCornerSideB` remains unsupported.
All declared training classes must be supported. Infeasible subset sizes fail.

The run records full selected provenance and per-class support in `selection.json`.
Selected images and labels are byte copies in `runtimeData`, with absolute runtime
dataset roots. Runtime hashes detect backend repairs or changes. Source partitions,
task quarantine, and the immutable prepared bundle are preserved. Backend label
caches belong only to the run directory. No test images or labels are selected.

Transfer uses the pinned backend's native class-name remapping. Target names are
assigned before loading. A structured pre-batch audit compares compatible backbone
and hidden-head tensors and hashes every shared classification row in both `cv3`
and `one2one_cv3`. Only exact normalized names match: `ball` survives both project
transitions; `player` does not become a role or team by index. COCO `sports ball`
is not aliased to `ball`. New class weights must not equal an unrelated source row.
Each stage starts a new optimizer from the previous stage's `best.pt`, without resume.

The native adapter supplies the verified runtime-only detection configuration
directly, avoiding the backend's generic dataset downloader and font download.
Only native base callbacks and local audit callbacks execute; external platform
and analytics callbacks are excluded even if a platform API key is configured.
Final validation reloads `best.pt` as FP32 and reuses the verified runtime loaders
through the trainer context, avoiding the generic standalone dataset loader.
Explicit `nms=false` preserves YOLO26 end-to-end inference during validation and
in both saved checkpoints; the head class count and mode are checked after saving.
It checks exact image membership and label rows in both native dataloaders before
the first batch. Silent duplicate removal, corrupt-image exclusion or JPEG repair
fails the stage. CPU execution uses two threads and nominal batch size two so each
batch can update the optimizer. Actual optimizer groups and effective backend
arguments are recorded. Batch losses, model tensors, and saved checkpoints must
remain finite. Both checkpoint ontologies are checked after every stage.

The optional native test trains all three stages on a tiny synthetic bundle with
no downloaded weights. Run it explicitly:

```text
uv run --offline --extra training pytest -m trainingIntegration --basetemp .pytest_cache/nativeRun
```

## Running and inspecting the technical smoke

```text
uv run --offline --extra training python -m futsal train --datasetDir data/prepared/curriculumV1 --weights data/modelWeights/yolo26n/yolo26n.pt --config configs/training/yolo26Smoke.yaml --outputDir outputs/training/yolo26SmokeSeed42
```

Every run requires a new directory. `run.json` is updated atomically from `running`
to `completed`, `failed`, or `interrupted`. Configuration, source-code snapshot,
Git commit/dirty state, lockfile, initial checkpoint, environment and input hashes
are retained alongside selected record IDs and the prepared contract ID. The full
bundle is independently verified before training; all its file hashes and exact
membership are checked again afterward. Runtime images, labels and configuration
are hashed before and after native use. Logs, batch losses, partial checkpoints,
and failure details remain available after an error. Subsequent stages are stopped;
there is no automatic resume or overwrite. Use a fresh process for each CLI run.

Stage evidence is in `stages/stage01GenericObjects`, `stage02RoleObjects`, and
`stage03Unified25`. Each contains `transferAudit.json`, `loaderAudit.json`,
`effectiveArguments.json`, `optimizer.json`, `losses.jsonl`, native `results.csv`,
`metrics.json`, and `weights/best.pt` and `last.pt`. Native messages are retained
under `logs`. The next stage receives the prior `best.pt` hash, selected by the
pinned backend's validation mAP50:95 fitness. Checkpoint tensors serialize as FP16
by backend convention even though forward/backward computation uses FP32.

Per-class metrics with zero validation support are JSON null, including
`lowerCornerSideB`. Supported classes without detections have measured zero scores.
These tiny development subsets establish execution and transfer compatibility;
they provide no model-quality estimate or scientific comparison. No AP threshold
defines success. Final test records remain reserved and are never evaluated.

Exit code 0 means completed, 1 means a retained failed/interrupted run, and 2 means
the command could not start because an input or output boundary was invalid.

The current `train` CLI also generates a validation research report after training.
Evaluation and report states are separate from the immutable training archive;
research processing failures return 1 while preserving the actual training status.
Use `--evaluationConfig` to select the reporting protocol. See
[evaluation and reports](evaluation.md) for standalone commands and regeneration.

## Local validation status

On 2026-10-28 the Windows CPU environment inspection succeeded with Python 3.13.5,
PyTorch 2.9.1+cpu, torchvision 0.24.1+cpu and the pinned headless backend.
Ruff passed and the ordinary suite passed all 145 tests. The optional native suite
passed both integration tests, including a complete 2 -> 3 -> 25 run on synthetic
data with one training image per stage and two shared validation images. It checked
fresh optimizers, both checkpoint heads, saved class counts, end-to-end inference,
unsupported metrics, runtime preservation and the synthetic bundle's final hashes.
Requests and urllib network entry points were blocked in that native run, and an
injected external platform callback was prevented from executing.

The official pretrained checkpoint downloaded successfully and loaded as YOLO26n
with 80 source classes, 2,572,280 parameters and 12 classification tensors across
the two branches. Its 5,544,453 bytes have observed SHA-256
`9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`.
An additional load-only probe using the actual project class names verified 696
compatible tensors per transition and all 12 `ball` rows in each project-to-project
transition. Probe evidence is in
`outputs/environment/officialCanonicalTransferProbe/summary.json`. This probe did
not read dataset samples or train a model.

The initial real-data attempts were blocked by Windows directory ownership:
temporary-directory publication had retained owner-only access, and the prepared
bundle and initial weights had been created by different local users. The original
files and their permissions were preserved. A byte-identical weight working copy
was created in `data/modelWeights/yolo26nShared` with ordinary inherited project
permissions, then the command was run as the prepared bundle's owner.

On 2026-10-29 the real 32/16 smoke completed successfully in
`outputs/training/yolo26SmokeSeed42`, using code commit `d565501` with a clean
source snapshot. All three stages trained one epoch and produced verified 2, 3
and 25 class best/last checkpoints. The shared validation records contain six
match01, five match11 and five match12 frames. All 24 supported validation classes
were retained; lowerCornerSideB remained unsupported with null metrics.

Both project transitions verified 12 ball classification rows before training;
COCO-to-generic loading had no matching class names. Losses were finite, optimizers
were fresh and checkpoint end-to-end mode was preserved. Full preflight verified
all 9,555 exported images and labels. Post-run verification confirmed the same
19,199 files including contract.json, all artifact hashes and exact membership.
Runtime copies and initial input evidence also retained their hashes. Training
completed with exit code 0. The very low one-epoch detection scores are technical
diagnostics and are not scientific performance estimates. Final test evaluation
and UTFPR GPU compatibility remain outside this local validation.

## Scientific curriculum configuration

Schema 2 profiles select every eligible training and validation record per task.
`yolo26Curriculum.yaml` proposes maximum epochs 80/60/100; the separate
`yolo26CurriculumPilot.yaml` uses two epochs per stage on the same complete real
cohorts. Neither profile is evidence that a campaign has run. Both require
`sourcePolicy: realOnly`, checked against registered sources and native record
provenance. Synthetic training sources are rejected. Generated software fixtures
remain isolated from scientific inputs.

Stage overrides are restricted to learning rate, patience and warmup. FP32 SGD,
all augmentations disabled, explicit physical batch 2 and nominal batch 64 define
the initial baseline. Record pilot resource measurements before freezing a profile.
The full validation cohorts are task-specific (541/541/539 in curriculumV1), not
reduced to their common intersection. Missing validation classes remain N/A.
Runtime images and labels are independent byte copies, with a disk-space check
before copying. The immutable prepared bundle and frozen test split are preserved.

Native scientific stages merge the declared stage learning rate, patience and
warmup with shared parameters. The nominal batch is explicit; the legacy smoke
retains nbs=2. Each epoch archives fitness, learning rates and accumulation in
`epochs.jsonl`. Stage metrics record completed/best epochs, elapsed wall time and
peak CUDA allocated/reserved memory when applicable. Best checkpoint selection
uses native validation box mAP50:95, including artificial point boxes; native-point
localization diagnostics remain separate from checkpoint selection. CUDA
determinism sets CUBLAS_WORKSPACE_CONFIG before loading the backend.

Schema 2 profiles may declare two optional fields. `augmentation` names a
validated policy. That policy alone decides which augmentation keys may be
nonzero, and which record origins stay unaugmented. `checkpointSelection` selects
`best.pt` and early stopping by macro native point success instead of box
mAP50:95 and is limited to independent courtPoints training. Each augmentation
policy names the single tasks it supports. Profiles without these fields keep all
augmentations disabled and box-AP selection. Details, the side-swapping horizontal
flip and the YOLO26m ablation are in [courtAugmentation.md](courtAugmentation.md).
The `objectLight` policy of the mixed ball + player, ball and player profiles is
described in [objectAugmentation.md](objectAugmentation.md). A third optional field,
`representation: courtPose`, trains the court landmarks as twenty keypoints of one
YOLO26 Pose instance; see [courtPose.md](courtPose.md).

## Seeds and interrupted attempts

`train --seed 43` overrides only the seed. Both the original profile and resolved
configuration are archived, with a complete configuration ID and a method ID
that excludes seed and execution device/thread selection. The method ID includes
the dataset contract and initial checkpoint hash. Repeat the complete curriculum
in independent directories for each declared seed; changing a directory name
does not change a seed.

`train --continueFrom <failedRun> --outputDir <newAttempt>` reuses only a verified
completed stage prefix. Configuration, code commit/source hashes, seed, dataset,
initial weights, selection and checkpoint chain must agree. Prior input/artifact
hashes and successful integrity checks are required. The new attempt records its
parent and copies the completed stage evidence. The next stage restarts at epoch
zero from its original input with a new optimizer. This does not resume an epoch
or select metrics across attempts. Original attempts are preserved. Runs created
before configuration IDs were introduced cannot be continued this way.

## Evaluation and output locations

Schema 2 declares `evaluationDevice` independently of training: `cpu` or a single
CUDA index string. A requested GPU must pass environment inspection; failure is
retained in the sealed evaluation, without CPU fallback. Old smoke runs continue
to evaluate on CPU. Native AP masks/order and original-pixel point metrics retain
the existing research protocol.

Use `train --reportRoot <reports> --workRoot <scratch>` to place presentations and
disposable evaluation copies outside the checkout. Standalone `evaluateRun`
accepts `--workRoot` too. All destination leaves must be new and outside inputs.
Scientific runValidation replays the saved full per-task validation cohorts;
fullValidation selects the same records. Automatic postprocessing evaluates once.
Training, evaluation and presentation success remain separate statuses. Reports
identify pilots, single-seed scientific results, execution resources and any
completed-stage reuse; they do not rank the three different stage ontologies.
