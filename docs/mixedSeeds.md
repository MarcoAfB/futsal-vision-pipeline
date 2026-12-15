# Repeating mixed ball and player training with further seeds

The mixed ball + player, ball and player models were first trained with seed 42. A single seed cannot
tell a difference of one or two points from training variation. This workflow repeats the same frozen
profiles with other seeds. Use it to compare the shared two-class model with the separate ball and
player models by mean and spread across seeds.

## What changes and what stays fixed

Only the training seed changes. Everything else is the frozen seed42 profile of each workflow:
- the configuration file (`configs/training/{ballPlayer,ball,player}Mixed.yaml`);
- the view and its public/own mixture;
- the official initial weights;
- 960 px, FP32, SGD, nominal batch 64, maximum 100 epochs and the same evaluation configuration.

The seed changes data order, augmentation randomness and nondeterministic GPU kernels. It does not
change the initial weights.

Each run starts each stage at batch 8, as the seed42 runs did. On the RTX 2080 Ti a YOLO26m run
runs out of memory within about a minute. It then restarts from epoch zero at batch 4 in a new
attempt, as described in [ballMixed.md](ballMixed.md#run-monitor-and-resume). The completed seed42
models went through the same batch history, so the replicates follow their effective protocol.

The seed is part of the campaign identity. A campaign cannot be resumed with a different seed, and
the training records (`run.json`) store the seed that was actually used. The `methodId` in each
`run.json` hashes the configuration without the seed, together with the dataset contract and the
initial weights. A replicate whose `methodId` equals that of the seed42 run of the same model
therefore differs from it only by seed and code version.

## Run

The three mixed views must already exist, as they do after the original seed42 campaigns. Run
when GPU 0 is free:

```bash
bash scripts/runMixedSeeds.sh
```

The script runs one campaign per seed and model, completing one seed before starting the next:

```text
seed 43: ballPlayer, ball, player
seed 44: ballPlayer, ball, player
...
```

If the queue stops, the seeds already finished are complete for both configurations.

| Variable | Default | Meaning |
| --- | --- | --- |
| `FUTSAL_SEEDS` | `43 44 45 46` | Seeds, in order |
| `FUTSAL_SEED_MODELS` | `ballPlayer ball player` | Models per seed |
| `FUTSAL_MODEL_SIZE` | `m` | One YOLO26 size |
| `FUTSAL_SEED_GROUP` | new `<UTCtimestamp>_<pid>` | Shared suffix of this group's campaigns |

`FUTSAL_CODE`, `FUTSAL_WORK`, `FUTSAL_BALL_PLAYER_MIXED_VIEW`, `FUTSAL_BALL_VIEW` and
`FUTSAL_PLAYER_MIXED_VIEW` select existing locations, as in the individual workflows.

Campaigns are named `<curriculum><SIZE>Seed<seed>_<group>`, for example
`ballPlayerMixedMSeed43_20261203T090000_1234`. Runs and reports go under
`futsalWork/runs|reports/<campaign>`. The script stops at the first campaign that does not complete.
The checkout must stay clean and at the same commit for the whole queue.

To resume, rerun with `FUTSAL_SEED_GROUP` set to the printed group:
- completed campaigns are skipped;
- an incomplete campaign resumes under the usual identity checks.

A single campaign can also be started directly, for example:

```bash
.venv/bin/python scripts/runBallTraining.py train --seed 43 --modelSizes m ...
```

## Interpretation

Each completed run produces the usual sealed validation report. Compare configurations on the same
common validation frames as the seed42 comparison, reporting the mean and standard deviation over
seeds for ball and athlete AP50-95 and fixed-threshold F1. Decide the decision rule before reading
the replicate results.

Seeds measure training variability on the same three validation matches. They do not add
independent matches. The seed42 ball + player and player models were trained from an uncommitted
checkout. That difference should be stated when they are pooled with clean replicates.

The augmented court model has its own seed queue, described in [courtSeeds.md](courtSeeds.md).
The same queue trains the augmented mixed profiles with `FUTSAL_AUGMENTED=1`; see
[objectAugmentation.md](objectAugmentation.md).
