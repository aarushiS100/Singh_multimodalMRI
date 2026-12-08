#!/bin/bash
set -euo pipefail

# One launcher submits prepare -> 3-task pilot -> resource/time gate
# -> matched fits -> final permutation array -> strict merge. Figures are run separately later.
# Full inference requires agreement on Q², as requested by the PI.
# Pilot-only: bash AS_PLS_main.sh
# Full workflow after agreement: APPROVE_Q2=yes bash AS_PLS_main.sh
# SLURM dependencies prevent downstream stages from starting after a failed stage.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_DIR="${RUN_DIR:-/mnt/newStor/paros/paros_WORK/aarushi/results/final_mouse_scripts/PLS_Q2_final}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
export N_PERM="${N_PERM:-500}"        # Per factor; six primary two-component tests.
export CHUNK_SIZE="${CHUNK_SIZE:-10}" # Checkpoint every permutation within each shard.
export MAX_CONCURRENT="${MAX_CONCURRENT:-2}" # One Python worker, one BLAS thread per task.
export MEMORY_GB="${MEMORY_GB:-96}"    # Requested per active job, not for the entire array.
export TASK_HOURS="${TASK_HOURS:-72}"
export PILOT_MINUTES="${PILOT_MINUTES:-30}" # Per pilot task; timeout leaves completed draws intact.
export MAX_TOTAL_HOURS="${MAX_TOTAL_HOURS:-96}" # From initial submission, including waiting time.
export QUEUE_RESERVE_HOURS="${QUEUE_RESERVE_HOURS:-12}"
export RUN_START_EPOCH="${RUN_START_EPOCH:-$(date +%s)}"
export PARTITION="${PARTITION:-normal}"
export APPROVE_Q2="${APPROVE_Q2:-no}"
export CONTINUE_FINAL="${CONTINUE_FINAL:-no}"
export RETRY_PREPARE="${RETRY_PREPARE:-no}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1

# Reuse this same .sh as the compute-node entry point: no extra helper scripts.
if [[ "${1:-}" == "__worker" ]]; then
  # SLURM executes a spool copy; BASH_SOURCE points into /var/spool, not code/.
  SCRIPT_DIR="$RUN_DIR/code"
  stage="$2"
  main="$SCRIPT_DIR/AS_PLS_main.py"
  common=(--cohort "$SCRIPT_DIR/cohort_164.csv" --results-base "$RUN_DIR" --jobs 1)
  echo "START stage=$stage job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-none} node=$(hostname)"
  trap 'status=$?; echo "END stage=$stage exit=$status at $(date -Is)"' EXIT
  run_python() {
    local remaining=$((RUN_START_EPOCH + MAX_TOTAL_HOURS * 3600 - $(date +%s)))
    if ((remaining <= 0)); then
      echo 'Elapsed-time budget exhausted; no additional computation will start.' >&2; return 124
    fi
    if [[ "$stage" == pilot ]] && ((remaining > PILOT_MINUTES * 60)); then
      remaining=$((PILOT_MINUTES * 60))
    fi
    echo "TIME LIMIT stage=$stage maximum_remaining_seconds=$remaining"
    timeout --signal=TERM --kill-after=30s "${remaining}s" "$PYTHON_BIN" -u "$main" "$@"
  }
  case "$stage" in
    prepare) run_python "${common[@]}" --mode prepare ;;
    fit) run_python "${common[@]}" --mode fit --components 1 2 3 ;;
    pilot)
      factors=(Age_Years Weight Sex)
      factor="${factors[$SLURM_ARRAY_TASK_ID]}"
      run_python "${common[@]}" --mode permutations --components 2 \
        --factor "$factor" --phase pilot --start 0 --stop 5 \
        --permutation-scope nuisance-aware-imaging
      ;;
    gate)
      run_python "${common[@]}" --mode pilot-check \
        --memory-gb "$MEMORY_GB" --task-hours "$TASK_HOURS" \
        --total-permutations "$N_PERM" --max-concurrent "$MAX_CONCURRENT" --chunk-size "$CHUNK_SIZE" \
        --max-total-hours "$MAX_TOTAL_HOURS" --run-start-epoch "$RUN_START_EPOCH" \
        --queue-reserve-hours "$QUEUE_RESERVE_HOURS"
      ;;
    final)
      factors=(Age_Years Weight Sex APOE2 APOE4 HN_effect)
      chunks=$(((N_PERM + CHUNK_SIZE - 1) / CHUNK_SIZE))
      task="$SLURM_ARRAY_TASK_ID"
      factor="${factors[$((task / chunks))]}"
      start=$(((task % chunks) * CHUNK_SIZE))
      stop=$((start + CHUNK_SIZE)); if ((stop > N_PERM)); then stop="$N_PERM"; fi
      run_python "${common[@]}" --mode permutations --components 2 \
        --factor "$factor" --phase final --start "$start" --stop "$stop" --approve-q2 \
        --permutation-scope nuisance-aware-imaging
      ;;
    merge)
      run_python "${common[@]}" --mode merge \
        --total-permutations "$N_PERM" --chunk-size "$CHUNK_SIZE"
      ;;
    *) echo "Unknown worker stage: $stage" >&2; exit 2 ;;
  esac
  exit 0
fi

# Failed-prepare recovery keeps the frozen statistical code and its cache identity.
# Only the figure key is replaced; configuration/deadline come from the saved run.
if [[ "$RETRY_PREPARE" == yes ]]; then
  saved_env="$("$PYTHON_BIN" - "$RUN_DIR" "$SCRIPT_DIR/region_display_key.csv" <<'PYRECOVER'
import csv,json,shlex,sys
from pathlib import Path
root=Path(sys.argv[1]);key=Path(sys.argv[2])
cfg=json.loads((root/'submission_config.json').read_text())
if Path(cfg['RUN_DIR']).resolve()!=root.resolve():raise SystemExit('Saved RUN_DIR mismatch')
if (root/'PREPARED.json').exists():raise SystemExit('Preparation already succeeded; this recovery is only for failed preparation')
with key.open() as handle:
    reader=csv.DictReader(handle);rows=list(reader)
    required={'atlas_region','display_name','anatomical_group','structures_encompassed'}
    if not required.issubset(reader.fieldnames or []):
        raise SystemExit(f'Expanded key required. Found columns: {reader.fieldnames}')
    if not any(r.get('structures_encompassed','').strip() for r in rows):
        raise SystemExit('Expanded key has no anatomical descriptions')
for name in ['RUN_DIR','PYTHON_BIN','N_PERM','CHUNK_SIZE','MAX_CONCURRENT','MEMORY_GB','TASK_HOURS','PARTITION','APPROVE_Q2','PILOT_MINUTES','MAX_TOTAL_HOURS','QUEUE_RESERVE_HOURS','RUN_START_EPOCH']:
    print('export '+name+'='+shlex.quote(str(cfg[name])))
PYRECOVER
)" || exit 2
  eval "$saved_env"
fi

# Lightweight login-node checks only. Imaging is read on a compute node.
for program in sbatch scontrol timeout; do command -v "$program" >/dev/null; done
for variable in N_PERM CHUNK_SIZE MAX_CONCURRENT MEMORY_GB TASK_HOURS PILOT_MINUTES MAX_TOTAL_HOURS QUEUE_RESERVE_HOURS RUN_START_EPOCH; do
  value="${!variable}"
  [[ "$value" =~ ^[1-9][0-9]*$ ]] || { echo "$variable must be a positive integer" >&2; exit 2; }
done
[[ "$APPROVE_Q2" == yes || "$APPROVE_Q2" == no ]] || { echo 'APPROVE_Q2 must be yes or no'; exit 2; }
for file in AS_PLS_main.py AS_PLS_figures.py cohort_164.csv region_display_key.csv; do
  [[ -s "$SCRIPT_DIR/$file" ]] || { echo "Missing/empty input: $SCRIPT_DIR/$file" >&2; exit 2; }
done
"$PYTHON_BIN" -c 'import numpy,pandas,sklearn,nibabel,joblib,threadpoolctl,scipy,matplotlib,seaborn; print("Python imports OK")'
"$PYTHON_BIN" - "$SCRIPT_DIR/AS_PLS_main.py" "$SCRIPT_DIR/AS_PLS_figures.py" "$SCRIPT_DIR/region_display_key.csv" <<'PY'
import sys,csv
for p in sys.argv[1:3]:
    compile(open(p).read(),p,'exec')
with open(sys.argv[3]) as handle:
    reader=csv.DictReader(handle);rows=list(reader)
    required={'atlas_region','display_name','anatomical_group','structures_encompassed'}
    if not required.issubset(reader.fieldnames or []):
        raise SystemExit(f'Expanded key required before submission. Found columns: {reader.fieldnames}')
    if not any(r.get('structures_encompassed','').strip() for r in rows):
        raise SystemExit('Expanded key has no anatomical descriptions; nothing submitted')
print('Python syntax and expanded display key OK')
PY
config="$(scontrol show config)"
max_array="$(awk '$1=="MaxArraySize" {print $3; exit}' <<< "$config")"
chunks=$(((N_PERM + CHUNK_SIZE - 1) / CHUNK_SIZE))
tasks=$((6 * chunks))
if [[ "$max_array" =~ ^[0-9]+$ ]] && ((tasks > max_array)); then
  echo "Planned $tasks tasks exceeds MaxArraySize=$max_array; increase CHUNK_SIZE." >&2; exit 2
fi
# An approved pilot can be continued without repeating fits or changing frozen code.
if [[ "$RETRY_PREPARE" == yes ]]; then
  # Never interrupt an active run or overwrite its statistical scripts.
  ids="$(awk '$2 ~ /^[0-9]+$/ {print $2}' "$RUN_DIR/job_ids.tsv" | paste -sd, -)"
  states="$(squeue -h -j "$ids" -o '%T' 2>/dev/null || true)"
  if grep -Eq 'RUNNING|COMPLETING|CONFIGURING|SUSPENDED' <<< "$states"; then
    echo 'This run still has active jobs; wait for them to finish before failed-prepare recovery.' >&2; exit 2
  fi
  cp -- "$SCRIPT_DIR/region_display_key.csv" "$RUN_DIR/code/region_display_key.csv"
  # Only jobs recorded for this failed run are canceled, normally dependency waiters.
  scancel "$ids" 2>/dev/null || true
  echo 'Recovering failed preparation with the saved code/cache and corrected figure key.'
elif [[ "$CONTINUE_FINAL" == yes ]]; then
  [[ "$APPROVE_Q2" == yes ]] || { echo 'Continuation requires APPROVE_Q2=yes'; exit 2; }
  "$PYTHON_BIN" - "$RUN_DIR" <<'PYCONFIG'
import json,os,sys
from pathlib import Path
root=Path(sys.argv[1]); config=json.loads((root/'submission_config.json').read_text())
for key in ['N_PERM','CHUNK_SIZE','MAX_CONCURRENT','MEMORY_GB','TASK_HOURS','PARTITION','PYTHON_BIN','PILOT_MINUTES','MAX_TOTAL_HOURS','QUEUE_RESERVE_HOURS']:
    if os.environ[key]!=config[key]:
        raise SystemExit(f'Continuation must retain {key}={config[key]}')
gate=json.loads((root/'PLS_LV1_LV2/permutations/pilot_passed.json').read_text())
if gate['status']!='passed':raise SystemExit('Pilot has not passed')
if (root/'WORKFLOW_COMPLETE.json').exists():raise SystemExit('Workflow already complete')
PYCONFIG
  RUN_START_EPOCH="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["RUN_START_EPOCH"])' "$RUN_DIR/submission_config.json")"
  export RUN_START_EPOCH
else
  mkdir -p -- "$(dirname -- "$RUN_DIR")"
  mkdir -- "$RUN_DIR" || { echo "RUN_DIR already exists. Inspect previous jobs or use CONTINUE_FINAL=yes after pilot approval; nothing overwritten." >&2; exit 2; }
  mkdir -p "$RUN_DIR/code" "$RUN_DIR/logs"
  for file in AS_PLS_main.py AS_PLS_figures.py AS_PLS_main.sh cohort_164.csv region_display_key.csv; do
    cp -- "$SCRIPT_DIR/$file" "$RUN_DIR/code/$file"
  done
  "$PYTHON_BIN" - "$RUN_DIR" <<'PYCONFIG'
import os,json,sys
from pathlib import Path
keys=['RUN_DIR','PYTHON_BIN','N_PERM','CHUNK_SIZE','MAX_CONCURRENT','MEMORY_GB','TASK_HOURS','PARTITION','APPROVE_Q2','PILOT_MINUTES','MAX_TOTAL_HOURS','QUEUE_RESERVE_HOURS','RUN_START_EPOCH']
(Path(sys.argv[1])/'submission_config.json').write_text(json.dumps({k:os.environ[k] for k in keys},indent=2)+'\n')
PYCONFIG
fi
launcher="$RUN_DIR/code/AS_PLS_main.sh"
base=(--parsable --partition="$PARTITION" --nodes=1 --ntasks=1 --cpus-per-task=1
      --mem="${MEMORY_GB}G" --time="$((TASK_HOURS * 60))" --export=ALL
      --chdir="$RUN_DIR/code" --open-mode=append)
submitted=()
cleanup_submission() {
  rc=$?
  if ((rc != 0)); then
    echo "Submission failed. Already accepted job IDs: ${submitted[*]:-none}. Inspect $RUN_DIR/job_ids.tsv." >&2
    echo 'No running work was automatically cancelled.' >&2
  fi
}
trap cleanup_submission EXIT
submit_stage() {
  local stage="$1" dependency="$2" array="$3" job
  local options=("${base[@]}" --job-name="PLS_$stage"
    --output="$RUN_DIR/logs/${stage}_%A_%a.out" --error="$RUN_DIR/logs/${stage}_%A_%a.out")
  [[ -z "$dependency" ]] || options+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
  [[ -z "$array" ]] || options+=(--array="$array")
  [[ "$stage" != pilot ]] || options+=(--time="$PILOT_MINUTES")
  job="$(sbatch "${options[@]}" "$launcher" __worker "$stage")"
  job="${job%%;*}"
  [[ "$job" =~ ^[0-9]+$ ]] || { echo "Unexpected sbatch response: $job" >&2; return 1; }
  submitted+=("$job")
  printf '%s\t%s\n' "$stage" "$job" >> "$RUN_DIR/job_ids.tsv"
  STAGE_JOB="$job"
  echo "SUBMITTED $stage: $job"
}
gate_job=''
if [[ "$CONTINUE_FINAL" != yes ]]; then
  submit_stage prepare '' ''; prepare_job="$STAGE_JOB"
  submit_stage pilot "$prepare_job" '0-2%1'; pilot_job="$STAGE_JOB"
  submit_stage gate "$pilot_job" ''; gate_job="$STAGE_JOB"
else
  if awk '$1=="final" {found=1} END {exit !found}' "$RUN_DIR/job_ids.tsv"; then
    echo 'A final array was already submitted; inspect it rather than duplicating it.' >&2; exit 2
  fi
fi
if [[ "$APPROVE_Q2" == yes ]]; then
  submit_stage fit "$gate_job" ''; fit_job="$STAGE_JOB"
  submit_stage final "$fit_job" "0-$((tasks-1))%$MAX_CONCURRENT"; final_job="$STAGE_JOB"
  submit_stage merge "$final_job" ''
  echo "Full workflow queued: $N_PERM permutations/factor, $tasks final tasks, at most $MAX_CONCURRENT active."
else
  echo 'PILOT ONLY: observed fits and full permutations were not submitted. Obtain agreement on Q² before using APPROVE_Q2=yes.'
fi
printf 'Results: %s\nLogs: %s/logs\nJob IDs: %s/job_ids.tsv\n' "$RUN_DIR" "$RUN_DIR" "$RUN_DIR"
echo 'Queue: squeue -u "$USER"'
echo "Progress: tail -n 60 $RUN_DIR/logs/*.out"
echo "When WORKFLOW_COMPLETE.json exists, run:"
printf 'python3 -u %q --results-base %q\n' "$RUN_DIR/code/AS_PLS_figures.py" "$RUN_DIR"
