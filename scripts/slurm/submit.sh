#!/usr/bin/env bash
# One launcher for every simulation type on the Slurm cluster.
#
#   scripts/slurm/submit.sh [--seeds S...] [--runPrefix P] [--dry-run] PROFILE [PROFILE...]
#   scripts/slurm/submit.sh [--seeds S...] [--gpu] [--dry-run] custom -- <firce.experiments args>
#
# Profiles: study-a, study-b, study-c, study-c-llm, d2-sweep, tau-sweep, guarded-sweep.
# Seed profiles become one job array (one task per seed) throttled to 3 concurrent tasks.
# d2-sweep is one task per (source, seed); tau-sweep one per (tau_d, seed);
# guarded-sweep is d2-sweep with --guarded; see scripts/run_sim.sh.
# Every job asks for the 7-day limit so nothing is cut off early.
# Overrides: SLURM_PARTITION, SLURM_CPUS, SLURM_MEM, SLURM_TIME.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
JOB="scripts/slurm/job.sbatch"
THROTTLE=3
LIMIT=7-00:00:00
PRIMARY=(--preset rg3 --modelVariant feedforward --useMLP --ceType ice)
OUT=(--out datasets/RG3_derived/results)
LLM_MODELS=(phi4-mini olmo2-7b granite33-8b llama31-8b)
LLM_STRATEGIES=(zero_shot few_shot cot)
# shellcheck source=scripts/slurm/sweep_values.sh
source "$ROOT/scripts/slurm/sweep_values.sh"

usage() {
  cat >&2 <<USAGE
usage: submit.sh [--seeds S...] [--runPrefix P] [--dry-run] PROFILE [PROFILE...]
       submit.sh [--seeds S...] [--gpu] [--dry-run] custom -- <firce.experiments args>
profiles: study-a study-b study-c study-c-llm d2-sweep tau-sweep guarded-sweep custom
USAGE
}

SEEDS=(17 42 67 92 117)
DRY=0
GPU=0
RUN_PREFIX=""
PROFILES=()
CUSTOM_ARGS=()

while (($#)); do
  case "$1" in
    --seeds)
      SEEDS=()
      shift
      while (($#)) && [[ "$1" =~ ^[0-9]+$ ]]; do SEEDS+=("$1"); shift; done
      ((${#SEEDS[@]})) || { echo "--seeds needs at least one integer" >&2; usage; exit 2; }
      ;;
    --runPrefix) RUN_PREFIX="${2:?--runPrefix needs a value}"; shift 2 ;;
    --gpu) GPU=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; CUSTOM_ARGS=("$@"); break ;;
    -*) echo "unknown option: $1" >&2; usage; exit 2 ;;
    *) PROFILES+=("$1"); shift ;;
  esac
done

((${#PROFILES[@]})) || { usage; exit 2; }
for p in "${PROFILES[@]}"; do
  case "$p" in
    study-a|study-b|study-c|study-c-llm|d2-sweep|tau-sweep|guarded-sweep|custom) ;;
    *) echo "unknown profile: $p" >&2; usage; exit 2 ;;
  esac
done

CSV="$(IFS=,; echo "${SEEDS[*]}")"
STAMP="$(date +%Y%m%d-%H%M%S)"
PARTITION="${SLURM_PARTITION:-batch}"
CPUS="${SLURM_CPUS:-10}"
MEM="${SLURM_MEM:-64G}"

submit() {
  local profile="$1" time="$2" gpu="$3" array="$4"
  shift 4
  local cmd=(sbatch "--partition=$PARTITION" "--job-name=xseciot-$profile"
    --ntasks=1 "--cpus-per-task=$CPUS" "--mem=$MEM" "--time=${SLURM_TIME:-$time}"
    "--output=logs/slurm/%x_%A_%a.out")
  ((gpu)) && cmd+=(--gres=gpu:1)
  [[ -n "$array" ]] && cmd+=("--array=$array")
  local prefix="${RUN_PREFIX:-$profile-$STAMP}"
  # job.sbatch prepends the profile to sweep workdirs, so their default prefix is the bare stamp.
  case "$profile" in d2-sweep|tau-sweep|guarded-sweep) prefix="${RUN_PREFIX:-$STAMP}" ;; esac
  cmd+=("$JOB" "$profile" "$prefix" "$CSV" -- "$@")
  if ((DRY)); then
    printf '%q ' "${cmd[@]}"; printf '\n'
  else
    "${cmd[@]}"
  fi
}

cd "$ROOT"
((DRY)) || mkdir -p logs/slurm
array_for() { echo "0-$(($1 * ${#SEEDS[@]} - 1))%$THROTTLE"; }
ARRAY="$(array_for 1)"

for profile in "${PROFILES[@]}"; do
  case "$profile" in
    study-a) submit "$profile" "$LIMIT" 0 "$ARRAY" "${PRIMARY[@]}" "${OUT[@]}" ;;
    study-b) submit "$profile" "$LIMIT" 0 "$ARRAY" "${PRIMARY[@]}" --studyB --studyBExplainer both "${OUT[@]}" ;;
    study-c) submit "$profile" "$LIMIT" 0 "$ARRAY" "${PRIMARY[@]}" --studyB --studyBExplainer both --studyC "${OUT[@]}" ;;
    study-c-llm)
      submit "$profile" "$LIMIT" 1 "$ARRAY" "${PRIMARY[@]}" --studyB --studyBExplainer both --studyC \
        --noveltyLlmModels "${LLM_MODELS[@]}" --noveltyPromptStrategies "${LLM_STRATEGIES[@]}" "${OUT[@]}"
      ;;
    d2-sweep) submit "$profile" "$LIMIT" 1 "$(array_for "${#D2_SOURCES[@]}")" ;;
    tau-sweep) submit "$profile" "$LIMIT" 1 "$(array_for "${#TAU_DRIFT[@]}")" ;;
    guarded-sweep) submit "$profile" "$LIMIT" 1 "$(array_for "${#D2_SOURCES[@]}")" ;;
    custom)
      ((${#CUSTOM_ARGS[@]})) || { echo "custom needs '-- <firce.experiments args>'" >&2; usage; exit 2; }
      submit "$profile" "$LIMIT" "$GPU" "$ARRAY" "${CUSTOM_ARGS[@]}"
      ;;
  esac
done
