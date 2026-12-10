#!/usr/bin/env bash
# Train the augmented YOLO26m court model with further seeds; see docs/courtSeeds.md.
# Each seed repeats the seed42 courtMAugmentation run with only the seed changed: same view, weights,
# synthetic subset and profile, batch 4 with fixed recovery. FUTSAL_SEEDS (default 44 43 45 46) selects
# the work; set FUTSAL_SEED_GROUP to the printed group to resume. The seed42 run must already exist.
(
set -euo pipefail
cd "${FUTSAL_CODE:-/home/user_marco/futsal-vision-pipeline}"
export FUTSAL_WORK="${FUTSAL_WORK:-/home/user_marco/futsalWork}"
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false UV_OFFLINE=1
export PYTHONUNBUFFERED=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
pythonBin="$PWD/.venv/bin/python"
[[ -x "$pythonBin" && -f scripts/courtSeeds.py ]] || {
  echo 'Use the updated checkout and its .venv.' >&2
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

view="${FUTSAL_COURT_VIEW:-$FUTSAL_WORK/data/views/separatedV1}"
store="$FUTSAL_WORK/data/mediaStore"
weights="$FUTSAL_WORK/data/modelWeights/yolo26m/yolo26m.pt"
seeds="${FUTSAL_SEEDS:-44 43 45 46}"
group="${FUTSAL_SEED_GROUP:-$(date -u +%Y%m%dT%H%M%S)_$$}"
[[ -f "$view/plan.json" ]] || {
  echo "Missing court view $view; it must be the view of the seed42 court run." >&2
  exit 2
}
printf 'Seed group: %s (set FUTSAL_SEED_GROUP to this value to resume)\n' "$group"

for seed in $seeds; do
  checkCheckout
  campaign="courtMAugmentationSeed${seed}_${group}"
  runDir="$FUTSAL_WORK/runs/$campaign/yolo26mAugmentedAttempt01"
  reportRoot="$FUTSAL_WORK/reports/$campaign"
  synthetic="$("$pythonBin" scripts/courtSeeds.py preflight --workDir "$FUTSAL_WORK" --datasetDir "$view" \
    --weights "$weights" --seed "$seed")"
  state="$("$pythonBin" scripts/courtSeeds.py status --runDir "$runDir" --reportDir "$reportRoot/$(basename "$runDir")")"
  case "$state" in
    done)
      printf 'Already completed: %s\n' "$runDir"
      continue ;;
    stop)
      echo "Failed or unfinished run: $runDir. Confirm no process uses it and read its run.json;" >&2
      echo 'retry a memory failure with --memoryRetryFrom into yolo26mAugmentedAttempt02.' >&2
      exit 2 ;;
    evaluate)
      arguments=(scripts/courtSeeds.py evaluate --runDir "$runDir" --datasetDir "$view" --reportRoot "$reportRoot"
        --workRoot "$FUTSAL_WORK/scratch/evaluationWork" --mediaStoreDir "$store") ;;
    train)
      mkdir -p "$(dirname "$runDir")"
      arguments=(-m futsal train --datasetDir "$view" --mediaStoreDir "$store"
        --config configs/training/courtPointsMAugmented.yaml --modelSize m --weights "$weights" --seed "$seed"
        --syntheticDir "$synthetic" --batchRecovery fixed --outputDir "$runDir" --reportRoot "$reportRoot"
        --workRoot "$FUTSAL_WORK/scratch/evaluationWork") ;;
  esac
  printf 'Campaign: %s\nReports: %s\n' "$(dirname "$runDir")" "$reportRoot"
  "$pythonBin" "${arguments[@]}"
  "$pythonBin" scripts/courtSeeds.py checkRun --workDir "$FUTSAL_WORK" --runDir "$runDir" --seed "$seed"
done
printf 'All requested court seed campaigns completed for group %s.\n' "$group"
)
