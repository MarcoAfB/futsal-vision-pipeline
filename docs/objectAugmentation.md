# Augmented mixed ball + player, ball and player training

The mixed ball + player, ball and player models were first trained with every
augmentation key at zero. Each of these models now has a second profile that
enables the light augmentation policy `objectLight`. Everything else in the
profile is unchanged:

| Plain profile | Augmented profile | Task |
| --- | --- | --- |
| `configs/training/ballPlayerMixed.yaml` | `configs/training/ballPlayerMixedAugmented.yaml` | `ballPlayer` |
| `configs/training/ballMixed.yaml` | `configs/training/ballMixedAugmented.yaml` | `ballOnly` |
| `configs/training/playerMixed.yaml` | `configs/training/playerMixedAugmented.yaml` | `playerOnly` |

Each augmented profile differs from its plain profile only in the
`augmentation` block and in the six values below. Seed 42, 960 px, FP32, SGD,
lr0 0.001, nominal batch 64, physical batch 8 (with the usual verified memory
retries), at most 100 epochs, patience 20, the view, the official initial weights
and the evaluation stay the same. The configuration changes, so the `methodId`
differs from the plain runs.

## Policy

```yaml
augmentation:
  policy: objectLight
  exemptOrigins: []
```

| Key | Profile value | Upper bound |
| --- | ---: | ---: |
| `hsv_h` / `hsv_s` / `hsv_v` | 0.015 / 0.7 / 0.4 | 0.1 / 0.9 / 0.9 |
| `translate` / `scale` | 0.1 / 0.5 | 0.3 / 0.5 |
| `fliplr` | 0.5 | 1.0 |

Every other augmentation key must stay zero, including `mosaic`, `mixup`,
`cutmix`, `copy_paste`, `degrees`, `shear`, `perspective`, `flipud`,
`multi_scale` and `close_mosaic`. The policy is accepted only for independent
`ballPlayer`, `ballOnly` or `playerOnly` training. The court policy
`courtSideSwapLight` remains limited to `courtPoints`; see
[courtAugmentation.md](courtAugmentation.md).

The policy leaves mosaic out. Without mosaic, each training sample is still a
single image, so the per-epoch exposure audit (`exposure.jsonl`) still counts
exactly the images the model saw. No `close_mosaic` switch can rebuild the
pipeline late in training. Public and own records are both augmented: no origin
is exempt.

Ball and player have no court side, so a horizontal mirror leaves every class
valid. The native Ultralytics flip is kept and the class labels do not change.
Training checks that the pipeline holds exactly one horizontal flip. As with the
court policy, training stops if Ultralytics' Albumentations step is active.
Each stage writes `augmentationAudit.json` with the policy, the effective values,
`horizontalFlip: classPreserving` and the record counts. The report states the
policy in the training section.

## Run

Choose seeds, model size and models with the existing seed queue, which needs
the three mixed views:

```bash
FUTSAL_AUGMENTED=1 bash scripts/runMixedSeeds.sh
FUTSAL_AUGMENTED=1 FUTSAL_SEEDS="42 43" FUTSAL_MODEL_SIZE=s FUTSAL_SEED_MODELS="ball player" \
  bash scripts/runMixedSeeds.sh
```

With `FUTSAL_AUGMENTED=1`, the default seeds are `42 43 44 45 46` and campaigns
are named `<curriculum>Augmented<SIZE>Seed<seed>_<group>`, for example
`ballMixedAugmentedMSeed42_20261215T090000_1234`. Other variables, resumption and
the clean-checkout rule are as described in [mixedSeeds.md](mixedSeeds.md).

A single campaign, possibly over several sizes, can be started directly with
the augmented profile:

```bash
.venv/bin/python scripts/runBallTraining.py train --workDir "$FUTSAL_WORK" \
  --datasetDir "$FUTSAL_WORK/data/views/ballMixedV1" --mediaStoreDir "$FUTSAL_WORK/data/mediaStore" \
  --config configs/training/ballMixedAugmented.yaml --modelSizes m l --seed 43
```

Without `--campaignDir`, the campaign is named
`ballMixedAugmentedAllSizesSeed43_<stamp>`. The configuration file is part of the
campaign identity, so an augmented campaign cannot be resumed with the plain
profile, or the reverse.

## Interpretation

Compare augmented and plain models of the same size on the same 541 own
validation frames and with the same evaluation configuration. Report mean and
standard deviation over seeds for ball and athlete AP50-95 and fixed-threshold F1.
Only augmentation and code version differ from the plain seed replicates. Decide
the margin treated as a gain before reading the augmented results. Validation
selects the checkpoint and also reports the result. The values are therefore
optimistic for both profiles alike, and the reserved test set is not used.
