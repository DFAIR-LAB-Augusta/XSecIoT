#!/usr/bin/env bash
# Lab day: submit every deck simulation to Slurm, one submit.sh call per profile, no dependencies.
#
#   scripts/slurm/lab_day.sh [--dry-run] [--only a,b,...] [--skip x,y,...] [submit.sh options]
#
# Profiles: study-a study-b study-c study-c-llm d2-sweep tau-sweep guarded-sweep. --only/--skip accept a profile
# name or its short form (a, b, c, c-llm). A preflight lists missing inputs per profile as warnings
# and never aborts. Exit code is non-zero when any submission fails; later profiles are not
# submitted after a failure and are named in the error.
# LAB_DAY_ROOT overrides the directory the preflight looks in (default: the repository root).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROOT="${LAB_DAY_ROOT:-$REPO}"
ALL=(study-a study-b study-c study-c-llm d2-sweep tau-sweep guarded-sweep)
LLM_MODELS=(phi4-mini olmo2-7b granite33-8b llama31-8b)
CE_TRAIN=datasets/CETrain/combined_data.csv
CE_FLOWS=datasets/CEFlows2/CEFlows2_merged.csv

usage() {
  cat >&2 <<USAGE
usage: lab_day.sh [--dry-run] [--only P,...] [--skip P,...] [--seeds S...] [--runPrefix P]
profiles: ${ALL[*]} (short forms: a b c c-llm)
USAGE
}

canon() {
  case "$1" in
    a) CANON=study-a ;;
    b) CANON=study-b ;;
    c) CANON=study-c ;;
    c-llm) CANON=study-c-llm ;;
    study-a|study-b|study-c|study-c-llm|d2-sweep|tau-sweep|guarded-sweep) CANON="$1" ;;
    *) echo "unknown profile: $1" >&2; usage; exit 2 ;;
  esac
}

# parse_list LIST ARRAY_NAME: appends canonical profile names to the named array.
parse_list() {
  local -n out="$2"
  local item items
  IFS=',' read -r -a items <<<"$1"
  for item in "${items[@]}"; do
    [[ -n "$item" ]] || continue
    canon "$item"
    out+=("$CANON")
  done
}

ONLY=()
SKIP=()
PASS=()
DRY=0
while (($#)); do
  case "$1" in
    --only) parse_list "${2:?--only needs a value}" ONLY; shift 2 ;;
    --skip) parse_list "${2:?--skip needs a value}" SKIP; shift 2 ;;
    --dry-run) DRY=1; PASS+=(--dry-run); shift ;;
    --runPrefix) PASS+=("$1" "${2:?--runPrefix needs a value}"); shift 2 ;;
    --seeds)
      PASS+=("$1"); shift
      while (($#)) && [[ "$1" =~ ^[0-9]+$ ]]; do PASS+=("$1"); shift; done
      ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

SELECTED=()
for p in "${ALL[@]}"; do
  if ((${#ONLY[@]})); then [[ " ${ONLY[*]} " == *" $p "* ]] || continue; fi
  if ((${#SKIP[@]})); then [[ " ${SKIP[*]} " == *" $p "* ]] && continue; fi
  SELECTED+=("$p")
done
((${#SELECTED[@]})) || { echo "no profiles selected" >&2; exit 2; }

missing_for() {
  local p="$1" f m
  case "$p" in
    study-a|study-b|study-c|study-c-llm)
      for f in configs/rg3/sessions.toml configs/rg3/devices_vlan30.toml datasets/RG3; do
        [[ -e "$ROOT/$f" ]] || echo "$f"
      done
      if [[ "$p" == study-c-llm ]]; then
        for m in "${LLM_MODELS[@]}"; do
          if [[ -n "${FIRCE_LLM_MODEL_ROOT:-}" ]]; then
            [[ -d "$FIRCE_LLM_MODEL_ROOT/$m" ]] || echo "$FIRCE_LLM_MODEL_ROOT/$m"
          else
            [[ -d "$ROOT/models/$m" ]] || echo "models/$m"
          fi
        done
      fi
      ;;
    d2-sweep|guarded-sweep)
      for f in $CE_TRAIN datasets/UNSW_NB15/NF-UNSW-NB15-v3.csv datasets/CIC_UNSW/NF-CICIDS2018-v3.csv $CE_FLOWS; do
        [[ -e "$ROOT/$f" ]] || echo "$f"
      done
      ;;
    tau-sweep)
      for f in $CE_TRAIN $CE_FLOWS; do [[ -e "$ROOT/$f" ]] || echo "$f"; done
      ;;
  esac
}

echo "== preflight (root: $ROOT) =="
WARNED=0
for p in "${SELECTED[@]}"; do
  mapfile -t miss < <(missing_for "$p")
  if ((${#miss[@]})); then
    WARNED=$((WARNED + 1))
    echo "WARNING: $p: missing inputs: ${miss[*]}"
  else
    echo "ok: $p"
  fi
done

# study_a_notes: what the manifest still lacks for the benign change-point and day-variance metrics.
study_a_notes() {
  local manifest="$ROOT/configs/rg3/sessions.toml"
  [[ -f "$manifest" ]] || return 0
  if ! grep -Eq '^[^#]*kind[[:space:]]*=[[:space:]]*"benign"' "$manifest"; then
    echo "no benign change-point session (#213): add change_points to a capture in configs/rg3/sessions.toml"
  fi
  if (($(grep -E '^[[:space:]]*day[[:space:]]*=' "$manifest" | grep -oE '[0-9]{4}-[0-9]{2}-[0-9]{2}' | sort -u | wc -l) < 2)); then
    echo "one capture day: slide-69 day variance needs sessions on two or more days"
  fi
}

if [[ " ${SELECTED[*]} " == *" study-a "* ]]; then
  mapfile -t notes < <(study_a_notes)
  for note in "${notes[@]}"; do echo "WARNING: study-a: $note"; done
fi

SUBMITTED=()
FAILED=""
for i in "${!SELECTED[@]}"; do
  p="${SELECTED[$i]}"
  echo "== $p =="
  if ! bash "$SCRIPT_DIR/submit.sh" "${PASS[@]}" "$p"; then
    FAILED="$p"
    NOT_SUBMITTED=("${SELECTED[@]:$i}")
    echo "ERROR: submit failed for $p; not submitted: ${NOT_SUBMITTED[*]}" >&2
    exit 1
  fi
  SUBMITTED+=("$p")
done

verb=submitted
((DRY)) && verb="dry-run printed"
echo "== summary: $verb ${#SUBMITTED[@]} profile(s): ${SUBMITTED[*]}; $WARNED with preflight warnings =="
