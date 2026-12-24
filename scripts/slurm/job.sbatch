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

# shellcheck source=scripts/slurm/sweep_values.sh
source scripts/slurm/sweep_values.sh

SEED_ARGS=()
RUN_ID=""
SWEEP_ARGS=()
IFS=, read -ra SEEDS <<<"$SEEDS_CSV"
TASK="${SLURM_ARRAY_TASK_ID:-0}"
case "$PROFILE" in
  d2-sweep)
    # Task id = source index * seeds + seed index; each task owns its own working directory.
    SOURCE="${D2_SOURCES[$((TASK / ${#SEEDS[@]}))]}"
    SEED="${SEEDS[$((TASK % ${#SEEDS[@]}))]}"
    WORKDIR="datasets/RG3_derived/sim_runs/$PROFILE-$RUN_PREFIX/${SOURCE}_seed${SEED}"
    SWEEP_ARGS=(--source "$SOURCE" --seed "$SEED" --workdir "$WORKDIR")
    ;;
  guarded-sweep)
    SOURCE="${D2_SOURCES[$((TASK / ${#SEEDS[@]}))]}"
    SEED="${SEEDS[$((TASK % ${#SEEDS[@]}))]}"
    WORKDIR="datasets/RG3_derived/sim_runs/$PROFILE-$RUN_PREFIX/${SOURCE}_seed${SEED}"
    SWEEP_ARGS=(--source "$SOURCE" --seed "$SEED" --workdir "$WORKDIR" --guarded)
    ;;
  tau-sweep)
    TAU="${TAU_DRIFT[$((TASK / ${#SEEDS[@]}))]}"
    SEED="${SEEDS[$((TASK % ${#SEEDS[@]}))]}"
    WORKDIR="datasets/RG3_derived/sim_runs/$PROFILE-$RUN_PREFIX/dfair_seed${SEED}_tau${TAU}"
    SWEEP_ARGS=(--source dfair --seed "$SEED" --tau "$TAU" --workdir "$WORKDIR")
    ;;
  *)
    SEED="${SEEDS[$TASK]}"
    SEED_ARGS=(--seeds "$SEED")
    if [[ "$PROFILE" == "study-c-llm" ]]; then
      RUN_ID="${RUN_PREFIX}-seed${SEED}"
      SEED_ARGS+=(--runId "$RUN_ID")
    fi
    ;;
esac

echo "profile: $PROFILE"
echo "run id:  ${RUN_ID:-n/a}"
echo "seed:    ${SEED:-n/a}"
echo "workdir: ${WORKDIR:-n/a}"
echo "git sha: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
echo "host:    $(hostname)"
if [[ "$PROFILE" == "study-c-llm" || -n "${WORKDIR:-}" || -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  nvidia-smi || true
fi

if [[ -n "${WORKDIR:-}" ]]; then
  exec bash scripts/run_sim.sh "${SWEEP_ARGS[@]}"
fi
exec uv run python -m firce.experiments "${SEED_ARGS[@]}" "$@"
