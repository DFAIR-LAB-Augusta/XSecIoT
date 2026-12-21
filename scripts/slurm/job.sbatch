#!/usr/bin/env bash
# Job body for scripts/slurm/submit.sh; do not call directly.
# Arguments: PROFILE RUN_PREFIX SEEDS_CSV -- <firce.experiments args>
# SBATCH options are supplied by submit.sh on the sbatch command line.
set -euo pipefail

PROFILE="$1"
RUN_PREFIX="$2"
SEEDS_CSV="$3"
shift 4

cd "${XSECIOT_ROOT:-${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"

SEED_ARGS=()
RUN_ID=""
if [[ "$PROFILE" != "binary-sweep" ]]; then
  IFS=, read -ra SEEDS <<<"$SEEDS_CSV"
  SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
  SEED_ARGS=(--seeds "$SEED")
  if [[ "$PROFILE" == "study-c-llm" ]]; then
    RUN_ID="${RUN_PREFIX}-seed${SEED}"
    SEED_ARGS+=(--runId "$RUN_ID")
  fi
fi

echo "profile: $PROFILE"
echo "run id:  ${RUN_ID:-n/a}"
echo "seed:    ${SEED:-n/a}"
echo "git sha: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "host:    $(hostname)"
if [[ "$PROFILE" == "study-c-llm" || "$PROFILE" == "binary-sweep" || -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  nvidia-smi || true
fi

if [[ "$PROFILE" == "binary-sweep" ]]; then
  exec bash scripts/run_sim.sh
fi
exec uv run python -m firce.experiments "${SEED_ARGS[@]}" "$@"
