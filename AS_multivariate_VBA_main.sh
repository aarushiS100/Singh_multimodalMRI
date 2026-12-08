#!/bin/bash
set -euo pipefail

# =====================================================
# SUBMIT PERMUTATION-BASED MULTIVARIATE VBA
# =====================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/AS_multivariate_VBA_main.py"
SUBMIT_SCRIPT="/home/apps/gunnies/submit_cluster_job.bash"

# Each entry defines a joint multivariate response.
# The active analysis combines FA and Jacobian.
MODALITIES=(
  "fa,jac"
  #"jac,ad,rd"
  #"fa,md,jac"
  #"fa,QSM_pos,QSM_neg"
)

# Each effect is tested in a separate full-versus-reduced model.
# APOE jointly tests the APOE2 and APOE4 indicator terms.
EFFECTS=(
  "Age_Years"
  "Sex"
  "Weight"
  "APOE"
  "HN"
)

submit_analysis() {
  local cmd
  printf -v cmd '%q ' python3 "$PYTHON_SCRIPT" "$@"
  "$SUBMIT_SCRIPT" "$cmd"
}

# Each job writes into its own modality-combination/effect directory.
for mods in "${MODALITIES[@]}"; do
  for effect in "${EFFECTS[@]}"; do

    echo "======================================="
    echo "Submitting multivariate VBA"
    echo "Modalities: $mods"
    echo "Effect: $effect"
    echo "======================================="

    submit_analysis "$mods" "$effect"

  done
done

# =====================================================
# EXECUTION
# =====================================================
# Place both scripts and cohort_164.csv in:
# /mnt/newStor/paros/paros_WORK/aarushi/code/final_mouse_scripts
#
# Then run:
# cd /mnt/newStor/paros/paros_WORK/aarushi/code/final_mouse_scripts
# chmod +x AS_multivariate_VBA_main.sh
# ./AS_multivariate_VBA_main.sh
