#!/usr/bin/env bash
# Analyse one short futsal clip with the configuration 4 seed 44 models: detections, player tracks,
# court homographies, teams, statistics, annotated video and report. Requires FUTSAL_VIDEO, the
# trainingGpu, tracking, teamFeatures, teamClustering and reporting extras and the SigLIP snapshot
# in the local Hugging Face cache; see docs/videoAnalysis.md.
# Optional: FUTSAL_BALL_CHECKPOINT, FUTSAL_PLAYER_CHECKPOINT, FUTSAL_COURT_CHECKPOINT (default: the
# seed 44 runs under $FUTSAL_WORK/runs), FUTSAL_VIDEO_DIR, FUTSAL_LAYERS (default boxes,ball),
# FUTSAL_START_FRAME, FUTSAL_END_FRAME, FUTSAL_DEVICE (default 0).
(
set -euo pipefail
cd "${FUTSAL_CODE:-/home/user_marco/futsal-vision-pipeline}"
export FUTSAL_WORK="${FUTSAL_WORK:-/home/user_marco/futsalWork}"
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
pythonBin="$PWD/.venv/bin/python"
[[ -x "$pythonBin" && -f configs/video/videoAnalysis.yaml && -f src/futsal/video/videoAnalysis.py ]] || {
  echo 'Use a checkout with the video analysis code and its .venv.' >&2
  exit 2
}
[[ -n "${FUTSAL_VIDEO:-}" && -f "$FUTSAL_VIDEO" ]] || {
  echo 'Set FUTSAL_VIDEO to the clip to analyse.' >&2
  exit 2
}
[[ -z "$(git status --porcelain)" ]] || {
  echo 'The checkout must be clean.' >&2
  exit 2
}
runs="$FUTSAL_WORK/runs"
ball="${FUTSAL_BALL_CHECKPOINT:-$runs/ballMixedMSeed44_20261203T001632_32259/yolo26mRealAttempt02/stages/stage01BallOnly/weights/best.pt}"
player="${FUTSAL_PLAYER_CHECKPOINT:-$runs/playerMixedMSeed44_20261203T001632_32259/yolo26mRealAttempt02/stages/stage01PlayerOnly/weights/best.pt}"
court="${FUTSAL_COURT_CHECKPOINT:-$runs/courtMAugmentationSeed44_20261210T124013_37475/yolo26mAugmentedAttempt01/stages/stage01CourtPoints/weights/best.pt}"
for checkpoint in "$ball" "$player" "$court"; do
  [[ -f "$checkpoint" ]] || {
    echo "Checkpoint not found: $checkpoint; set FUTSAL_*_CHECKPOINT." >&2
    exit 2
  }
done
stem="$(basename "${FUTSAL_VIDEO%.*}")"
outputDir="${FUTSAL_VIDEO_DIR:-$FUTSAL_WORK/reports/videoAnalysis/$(date -u +%Y%m%dT%H%M%S)_${stem}}"
range=(--startFrame "${FUTSAL_START_FRAME:-0}")
[[ -z "${FUTSAL_END_FRAME:-}" ]] || range+=(--endFrame "$FUTSAL_END_FRAME")
printf 'Video analysis: %s\nOutput: %s\n' "$FUTSAL_VIDEO" "$outputDir"
"$pythonBin" -m futsal analyzeVideo --video "$FUTSAL_VIDEO" --outputDir "$outputDir" \
  --ballCheckpoint "$ball" --playerCheckpoint "$player" --courtCheckpoint "$court" \
  --device "${FUTSAL_DEVICE:-0}" --layers "${FUTSAL_LAYERS:-boxes,ball}" "${range[@]}"
)
