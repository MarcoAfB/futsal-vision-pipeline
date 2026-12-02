#!/usr/bin/env bash
# Time the four detector configurations on the common own validation frames; see docs/inferenceCost.md.
# FUTSAL_COST_EVALUATIONS lists the six sealed runValidation archives as space-separated LABEL=PATH
# entries for unified, detailed, ballPlayer, ball, player and court. FUTSAL_COST_RUNS optionally names
# moved training runs the same way. Requires an idle GPU, the SigLIP snapshot in the local Hugging Face
# cache and the training, teamFeatures and teamClustering extras.
(
set -euo pipefail
cd "${FUTSAL_CODE:-/home/user_marco/futsal-vision-pipeline}"
export FUTSAL_WORK="${FUTSAL_WORK:-/home/user_marco/futsalWork}"
export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
pythonBin="$PWD/.venv/bin/python"
[[ -x "$pythonBin" && -f configs/evaluation/inferenceCost.yaml && -f src/futsal/evaluation/costWorker.py ]] || {
  echo 'Use a checkout with the inference cost code and its .venv.' >&2
  exit 2
}
[[ -n "${FUTSAL_COST_EVALUATIONS:-}" ]] || {
  echo 'Set FUTSAL_COST_EVALUATIONS to the six LABEL=PATH sealed evaluations.' >&2
  exit 2
}
[[ -z "$(git status --porcelain)" ]] || {
  echo 'The checkout must be clean so that the code snapshot matches the commit.' >&2
  exit 2
}

"$pythonBin" - <<'PY'
from pathlib import Path

import futsal
import sklearn  # noqa: F401
import umap  # noqa: F401
from futsal.evaluation.teamFeatureRun import loadTeamFeatureConfig
from futsal.teams.appearanceFeatures import siglipFiles
from huggingface_hub import snapshot_download

if Path(futsal.__file__).resolve().parents[2] != Path.cwd().resolve():
    raise SystemExit('The .venv must import futsal from this checkout.')
config = loadTeamFeatureConfig('configs/evaluation/teamFeatures.yaml')[0]
try:
    snapshot_download(config['siglipModel'], revision=config['siglipRevision'], local_files_only=True,
                      allow_patterns=list(siglipFiles))
except Exception as error:
    raise SystemExit(f'SigLIP snapshot is not cached locally ({error}); see docs/teamRoles.md.') from error
PY

arguments=()
for spec in $FUTSAL_COST_EVALUATIONS; do arguments+=(--evaluation "$spec"); done
for spec in ${FUTSAL_COST_RUNS:-}; do arguments+=(--runDir "$spec"); done
outputDir="${FUTSAL_COST_DIR:-$FUTSAL_WORK/reports/inferenceCost/$(date -u +%Y%m%dT%H%M%S)_$$}"
printf 'Inference cost benchmark: %s\n' "$outputDir"
"$pythonBin" -m futsal benchmarkInference "${arguments[@]}" --mediaStoreDir "$FUTSAL_WORK/data/mediaStore" \
  --outputDir "$outputDir" --device "${FUTSAL_DEVICE:-0}"
)
