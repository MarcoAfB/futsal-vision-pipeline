#!/usr/bin/env bash
# Train the augmented YOLO26m court model with further seeds; see docs/courtSeeds.md.
# Each seed repeats the seed42 courtMAugmentation run with only the seed changed: same view, weights,
# synthetic subset and profile, batch 4 with fixed recovery. FUTSAL_SEEDS (default 44 43 45 46),
# FUTSAL_MIN_FREE_GB (default 5) and FUTSAL_DRY_RUN=1 (checks and commands only) control the queue;
# set FUTSAL_SEED_GROUP to the printed group to resume.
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
checkResources() {
  local free
  free="$(df --output=avail -BG "$FUTSAL_WORK" | tail -1 | tr -dc '0-9')"
  (( free >= ${FUTSAL_MIN_FREE_GB:-5} )) || {
    echo "Only ${free} GB free under $FUTSAL_WORK; free disk first (evaluationWork of completed runs is disposable)." >&2
    exit 2
  }
  [[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]] || {
    echo 'Another process is using the GPU; wait until it is free.' >&2
    exit 2
  }
}
checkCheckout

seeds="${FUTSAL_SEEDS:-44 43 45 46}"
group="${FUTSAL_SEED_GROUP:-$(date -u +%Y%m%dT%H%M%S)_$$}"
view="$FUTSAL_WORK/data/views/separatedV1"
store="$FUTSAL_WORK/data/mediaStore"
weights="$FUTSAL_WORK/data/modelWeights/yolo26m/yolo26m.pt"
mkdir -p "$FUTSAL_WORK/launch"
exec 9>"$FUTSAL_WORK/launch/courtSeeds_${group}.lock"
flock -n 9 || { echo "Another queue holds group $group." >&2; exit 2; }
printf 'Seed group: %s (set FUTSAL_SEED_GROUP to this value to resume)\n' "$group"

for seed in $seeds; do
  checkCheckout
  campaign="courtMAugmentationSeed${seed}_${group}"
  runDir="$FUTSAL_WORK/runs/$campaign/yolo26mAugmentedAttempt01"
  reportRoot="$FUTSAL_WORK/reports/$campaign"
  synthetic="$("$pythonBin" scripts/courtSeeds.py preflight --workDir "$FUTSAL_WORK" --datasetDir "$view" \
    --weights "$weights" --seed "$seed")"
  state="$("$pythonBin" scripts/courtSeeds.py status --runDir "$runDir" --reportDir "$reportRoot/$(basename "$runDir")")"
  printf 'Seed %s: %s\n  Run: %s\n  Reports: %s\n' "$seed" "$state" "$runDir" "$reportRoot"
  case "$state" in
    done)
      continue ;;
    stop)
      echo "Seed $seed has a failed or unfinished run. Confirm no process uses it and read $runDir/run.json." >&2
      echo 'A memory failure is retried manually with --memoryRetryFrom into yolo26mAugmentedAttempt02.' >&2
      exit 2 ;;
    evaluate)
      command=("$pythonBin" scripts/courtSeeds.py evaluate --runDir "$runDir" --datasetDir "$view"
        --reportRoot "$reportRoot" --workRoot "$FUTSAL_WORK/scratch/evaluationWork" --mediaStoreDir "$store") ;;
    train)
      command=("$pythonBin" -u -m futsal train --datasetDir "$view" --mediaStoreDir "$store"
        --config configs/training/courtPointsMAugmented.yaml --modelSize m --weights "$weights"
        --seed "$seed" --syntheticDir "$synthetic" --batchRecovery fixed --outputDir "$runDir"
        --reportRoot "$reportRoot" --workRoot "$FUTSAL_WORK/scratch/evaluationWork") ;;
  esac
  printf '  Command: %s\n' "${command[*]}"
  [[ "${FUTSAL_DRY_RUN:-0}" == 1 ]] && continue
  checkResources
  mkdir -p "$(dirname "$runDir")"
  "${command[@]}" 2>&1 | tee -a "$(dirname "$runDir")/console.log"
  "$pythonBin" scripts/courtSeeds.py checkRun --workDir "$FUTSAL_WORK" --runDir "$runDir" --seed "$seed"
  [[ "$("$pythonBin" scripts/courtSeeds.py status --runDir "$runDir" --reportDir "$reportRoot/$(basename "$runDir")")" == done ]] || {
    echo "Seed $seed did not produce a completed evaluation; rerun with FUTSAL_SEED_GROUP=$group." >&2
    exit 2
  }
done
printf 'All requested court seeds completed for group %s.\n' "$group"
)
