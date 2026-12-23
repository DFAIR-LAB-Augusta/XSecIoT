# shellcheck shell=bash
# Sweep values shared by submit.sh (array sizes) and job.sbatch (value lookup); sourced, not executed.
D2_SOURCES=(dfair unsw cic)
TAU_DRIFT=(0.0 0.1 0.25 0.5 0.75)
