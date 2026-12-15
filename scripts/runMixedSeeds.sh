#!/usr/bin/env bash
# Train the mixed ball + player, ball and player models with further seeds; see docs/mixedSeeds.md.
# Each seed and model is one campaign of the frozen seed42 profile with only the seed changed. Order is
# seed by seed, so an interrupted queue leaves complete seed sets. FUTSAL_SEEDS (default 43 44 45 46),
# FUTSAL_SEED_MODELS (default ballPlayer ball player) and FUTSAL_MODEL_SIZE (default m) select the work;
# set FUTSAL_SEED_GROUP to the printed group to resume. The three mixed views must already exist.
# FUTSAL_AUGMENTED=1 uses the *MixedAugmented profiles instead (default seeds 42 43 44 45 46); see
# docs/objectAugmentation.md.
(
set -euo pipefail
cd "${FUTSAL_CODE:-/home/user_marco/futsal-vision-pipeline}"
export FUTSAL_WORK="${FUTSAL_WORK:-/home/user_marco/futsalWork}"
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false UV_OFFLINE=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
pythonBin="$PWD/.venv/bin/python"
[[ -x "$pythonBin" && -f scripts/runBallPlayerTraining.py ]] || {
  echo 'Use the updated checkout and its .venv.' >&2
  exit 2
}
grep -q -- '--seed' scripts/runBallPlayerTraining.py || {
  echo 'This checkout cannot set the training seed; update it first.' >&2
  exit 2
}
commit="$(git rev-parse HEAD)"
checkCheckout() {
  [[ "$(git rev-parse HEAD)" == "$commit" && -z "$(git status --porcelain)" ]] || {
    echo 'The checkout must stay clean and at the same commit.' >&2
    exit 2
  }
}
checkCheckout

declare -A scripts=([ballPlayer]=runBallPlayerTraining.py [ball]=runBallTraining.py [player]=runPlayerTraining.py)
declare -A curricula=([ballPlayer]=ballPlayerMixed [ball]=ballMixed [player]=playerMixed)
declare -A views=(
  [ballPlayer]="${FUTSAL_BALL_PLAYER_MIXED_VIEW:-$FUTSAL_WORK/data/views/ballPlayerMixedV1}"
  [ball]="${FUTSAL_BALL_VIEW:-$FUTSAL_WORK/data/views/ballMixedV1}"
  [player]="${FUTSAL_PLAYER_MIXED_VIEW:-$FUTSAL_WORK/data/views/playerMixedV1}"
)
case "${FUTSAL_AUGMENTED:-0}" in
  0) profile='' defaultSeeds='43 44 45 46' ;;
  1) profile=Augmented defaultSeeds='42 43 44 45 46' ;;
  *) echo 'FUTSAL_AUGMENTED must be 0 or 1.' >&2; exit 2 ;;
esac
seeds="${FUTSAL_SEEDS:-$defaultSeeds}"
models="${FUTSAL_SEED_MODELS:-ballPlayer ball player}"
size="${FUTSAL_MODEL_SIZE:-m}"
group="${FUTSAL_SEED_GROUP:-$(date -u +%Y%m%dT%H%M%S)_$$}"
for model in $models; do
  [[ -n "${scripts[$model]:-}" ]] || { echo "Unknown model $model; use ballPlayer, ball or player." >&2; exit 2; }
  [[ -f "${views[$model]}/plan.json" ]] || {
    echo "Missing $model view ${views[$model]}; prepare it with the mixed workflow first." >&2
    exit 2
  }
  [[ -z "$profile" || -f "configs/training/${curricula[$model]}$profile.yaml" ]] || {
    echo "This checkout has no augmented $model profile; update it first." >&2
    exit 2
  }
done
printf 'Seed group: %s (set FUTSAL_SEED_GROUP to this value to resume)\n' "$group"

for seed in $seeds; do
  for model in $models; do
    checkCheckout
    campaignDir="$FUTSAL_WORK/launch/${curricula[$model]}$profile${size^^}Seed${seed}_${group}"
    arguments=(train --workDir "$FUTSAL_WORK" --datasetDir "${views[$model]}"
      --mediaStoreDir "$FUTSAL_WORK/data/mediaStore" --campaignDir "$campaignDir"
      --modelSizes "$size" --seed "$seed")
    [[ -z "$profile" ]] || arguments+=(--config "configs/training/${curricula[$model]}$profile.yaml")
    if [[ -f "$campaignDir/campaign.json" ]]; then
      status="$("$pythonBin" -c 'import json, sys; print(json.load(open(sys.argv[1]))["status"])' "$campaignDir/campaign.json")"
      if [[ "$status" == completed ]]; then
        printf 'Already completed: %s\n' "$campaignDir"
        continue
      fi
      arguments+=(--resume)
    fi
    printf 'Campaign: %s\nReports: %s/reports/%s\n' "$campaignDir" "$FUTSAL_WORK" "$(basename "$campaignDir")"
    "$pythonBin" "scripts/${scripts[$model]}" "${arguments[@]}"
  done
done
printf 'All requested seed campaigns completed for group %s.\n' "$group"
)
