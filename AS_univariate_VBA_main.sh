#!/bin/bash
set -euo pipefail

# =====================================================
# SUBMIT VOXELWISE UNIVARIATE GLM ANALYSES
# =====================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="$SCRIPT_DIR/AS_univariate_VBA_main.py"
SUBMIT_SCRIPT="/home/apps/gunnies/submit_cluster_job.bash"

# QSM submits positive and negative inputs separately.
# These entries cover fa, jac, QSMpos, QSMneg, ad, rd and md.
MODALITIES=("jac" ) #"fa" "jac" "QSM" "ad" "rd" "md"

# Each effect is fitted in a separate model.
# The Python script adds age, sex and weight where needed.
EFFECTS=() #"Sex" "APOE" "HN" "Age_Years" "Weight"

# Interaction models are submitted only when this flag is true.
RUN_INTERACTIONS=true

# Each pair specifies the constituent variables.
# The Python script includes their main effects and product terms.
INTERACTIONS=(
  "Age_Years HN"
  "Age_Years Weight"
  "APOE Age_Years"
  "APOE HN"
  "APOE Sex"
  "APOE Weight"
  "HN Weight"
  "HN Sex"
  "Sex Weight"
)

# Quote command arguments before passing the command string
# to the cluster submission helper.
submit_analysis() {
  local cmd
  printf -v cmd '%q ' python3 "$PYTHON_SCRIPT" "$@"
  "$SUBMIT_SCRIPT" "$cmd"
}

# =====================================================
# MAIN-EFFECT MODELS
# =====================================================

for modality in "${MODALITIES[@]}"; do
  for effect in "${EFFECTS[@]}"; do
    echo "Submitting VBA: $modality | $effect"

    if [[ "$modality" == "QSM" ]]; then
      submit_analysis QSM pos "$effect"
      submit_analysis QSM neg "$effect"
    else
      submit_analysis "$modality" "$effect"
    fi
  done
done

# =====================================================
# OPTIONAL INTERACTION MODELS
# =====================================================

if [[ "$RUN_INTERACTIONS" == true ]]; then
  for modality in "${MODALITIES[@]}"; do
    for pair in "${INTERACTIONS[@]}"; do
      read -r variable1 variable2 <<< "$pair"

      echo "Submitting VBA interaction: $modality | $pair"

      if [[ "$modality" == "QSM" ]]; then
        submit_analysis QSM pos \
          "$variable1" "$variable2" interaction

        submit_analysis QSM neg \
          "$variable1" "$variable2" interaction
      else
        submit_analysis "$modality" \
          "$variable1" "$variable2" interaction
      fi
    done
  done
fi

# =====================================================
# EXECUTION
# =====================================================
# Place both scripts and the cohort CSV in:
# /mnt/newStor/paros/paros_WORK/aarushi/code/final_mouse_scripts
#
# Then run:
# cd /mnt/newStor/paros/paros_WORK/aarushi/code/final_mouse_scripts
# chmod +x AS_univariate_VBA_main.sh
# ./AS_univariate_VBA_main.sh