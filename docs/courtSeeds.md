# Repeating the augmented court training with further seeds

The augmented YOLO26m court model (`courtMAugmentationSeed42`, run `yolo26mAugmentedAttempt01`,
[courtAugmentation.md](courtAugmentation.md)) was trained with seed 42 only. Court landmarks limit
every court position: a frame needs at least four well-placed landmarks for a homography. This
workflow repeats the same run with other seeds to measure how much of the court result is training
variation.

## What changes and what stays fixed

Only the training seed changes. Each replicate reuses the seed42 run's:
- `separatedV1` view and its dataset contract;
- official YOLO26m initial weights;
- verified 1,000-image synthetic subset, located through the seed42 `run.json`;
- profile `configs/training/courtPointsMAugmented.yaml`: `courtSideSwapLight` augmentation, point-based
  checkpoint selection, 960 px, FP32, SGD, lr0 0.001, nominal batch 64, physical batch 4 with fixed
  recovery, at most 100 epochs and patience 20.

`scripts/courtSeeds.py preflight` checks these inputs against the seed42 `run.json` before each seed.
It refuses a profile that differs in anything but the seed. After training, `checkRun` confirms that
the replicate's `methodId` equals the seed42 one. `methodId` hashes the configuration without the seed,
together with the dataset contract, the initial weights and the synthetic contract. A replicate
therefore differs from seed42 only by seed and code version.

## Run

Run on the server when GPU 0 is free, inside tmux:

```bash
FUTSAL_DRY_RUN=1 bash scripts/runCourtSeeds.sh   # checks and commands only
bash scripts/runCourtSeeds.sh
```

Seeds run one after another. Each takes about 4.5 h on the RTX 2080 Ti.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FUTSAL_SEEDS` | `44 43 45 46` | Seeds, in order |
| `FUTSAL_SEED_GROUP` | new `<UTCtimestamp>_<pid>` | Shared suffix of this group's runs |
| `FUTSAL_MIN_FREE_GB` | `5` | Free space required under `FUTSAL_WORK` before each seed |
| `FUTSAL_DRY_RUN` | `0` | `1` runs the checks and prints the commands without training |

`FUTSAL_CODE` and `FUTSAL_WORK` select existing locations, as in [mixedSeeds.md](mixedSeeds.md).

Before each seed, the script checks:
- the checkout is clean and at the starting commit;
- the disk has enough free space;
- no other process uses the GPU.

A lock prevents two queues of the same group.

| Output | Location |
| --- | --- |
| Run | `FUTSAL_WORK/runs/courtMAugmentationSeed<seed>_<group>/yolo26mAugmentedAttempt01` |
| Console log | `console.log` in the same campaign folder |
| Sealed validation report | `FUTSAL_WORK/reports/courtMAugmentationSeed<seed>_<group>` |

## Resume

Rerun with `FUTSAL_SEED_GROUP` set to the printed group. For each seed, the script reads the run and
its reports:

| State | Action |
| --- | --- |
| No run | Train |
| Run and evaluation completed | Skip |
| Run completed but no completed evaluation, for example after a driver failure | Evaluate the existing checkpoint without retraining |
| Run failed or unfinished | Stop |

A stopped seed needs a decision: confirm that no process still uses it, then read its `run.json`.
Batch 4 did not run out of memory for seed 42. If it does, retry by hand with `--memoryRetryFrom`
into `yolo26mAugmentedAttempt02`, as in [courtAugmentation.md](courtAugmentation.md#training-commands).

## Interpretation

Report the mean and standard deviation over seeds 42–46 of:
- macro point success;
- frames with at least four correct points;
- homography availability and accuracy from `evaluateHomography`.

Seeds measure training variation on the same validation matches; they add no independent matches.
match11 has a camera angle unlike the training footage and shows the model's limit. Report it next to
the other matches, not pooled silently. The same validation frames select each checkpoint, so the
values are optimistic. The seed42 run used earlier, uncommitted code; state this when pooling it
with the clean replicates.
