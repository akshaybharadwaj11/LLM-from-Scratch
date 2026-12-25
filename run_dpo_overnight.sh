#!/usr/bin/env bash
# Run the DPO pipeline unattended: preference data -> DPO training -> evaluation.
# Each step is submitted, polled until it finishes, and retried on failure.
# A later step starts only after the previous one Completed.
#
# Usage (from the azureml-dist-train folder, on a machine that stays awake):
#   nohup bash run_dpo_overnight.sh > /dev/null 2>&1 &     # then: tail -f dpo_overnight.log
#
# Settings (environment variables):
#   MAX_RETRIES=2       retries per step after the first attempt
#   POLL_SECONDS=120    how often to check job status
#   MAX_HOURS=4         per-attempt time limit; a job past it is cancelled and retried
#   LOG_FILE=dpo_overnight.log
set -uo pipefail

MAX_RETRIES=${MAX_RETRIES:-2}
POLL_SECONDS=${POLL_SECONDS:-120}
MAX_HOURS=${MAX_HOURS:-4}
LOG_FILE=${LOG_FILE:-dpo_overnight.log}
CLUSTER=${CLUSTER:-t4-lowpri}
DPO_CKPT=azureml://datastores/workspaceblobstore/paths/dpo/tinystories-moe-10k-dpo-v3/checkpoints/

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$LOG_FILE" >&2; }

# Poll a job until it reaches a final state. Prints the final status on stdout.
wait_for_job() {
  local name=$1 status start=$SECONDS limit=$((MAX_HOURS * 3600))
  while true; do
    # A failed status call (network blip, token refresh) just means "check again later".
    status=$(az ml job show -n "$name" --query status -o tsv 2>/dev/null) || status="Unknown"
    case "$status" in
      Completed|Failed|Canceled|NotResponding)
        echo "$status"; return ;;
    esac
    if (( SECONDS - start > limit )); then
      log "  $name still '$status' after ${MAX_HOURS}h; cancelling"
      az ml job cancel -n "$name" >/dev/null 2>&1 || true
      echo "TimedOut"; return
    fi
    sleep "$POLL_SECONDS"
  done
}

# run_step <label> <az ml job create arguments...>
run_step() {
  local label=$1; shift
  local attempt name status
  for (( attempt = 1; attempt <= MAX_RETRIES + 1; attempt++ )); do
    log "[$label] submitting (attempt $attempt of $((MAX_RETRIES + 1)))"
    if ! name=$(az ml job create "$@" --query name -o tsv 2>>"$LOG_FILE"); then
      log "[$label] submission failed (see errors above in this log)"
    else
      log "[$label] job $name submitted; waiting"
      status=$(wait_for_job "$name")
      log "[$label] job $name finished: $status"
      if [[ "$status" == "Completed" ]]; then
        return 0
      fi
    fi
    if (( attempt <= MAX_RETRIES )); then
      local wait=$((300 * attempt))   # back off 5, then 10 minutes
      log "[$label] retrying in $((wait / 60)) minutes"
      sleep "$wait"
    fi
  done
  log "[$label] FAILED after $((MAX_RETRIES + 1)) attempts; stopping. Check the job logs in Azure ML studio."
  return 1
}

# --- preflight -------------------------------------------------------------------
log "=== DPO overnight run starting ==="
if ! az account show >/dev/null 2>&1; then
  log "Not logged in to Azure CLI. Run 'az login' first."; exit 1
fi
max_nodes=$(az ml compute show -n "$CLUSTER" --query max_instances -o tsv 2>/dev/null || echo "")
if [[ "$max_nodes" == "0" ]]; then
  log "Cluster $CLUSTER has max_instances=0 (stopped for the night earlier); setting it to 2"
  az ml compute update -n "$CLUSTER" --max-instances 2 >/dev/null
fi
for f in jobs/dpo_gen.yml jobs/dpo.yml jobs/eval.yml; do
  [[ -f "$f" ]] || { log "Missing $f; run this from the azureml-dist-train folder."; exit 1; }
done

# --- the three steps --------------------------------------------------------------
run_step "1/3 preference data" -f jobs/dpo_gen.yml || exit 1

run_step "2/3 DPO training" -f jobs/dpo.yml || exit 1

run_step "3/3 evaluation" -f jobs/eval.yml \
  --set display_name=eval-dpo-v3 \
  --set environment_variables.MODEL_NAME=dpo-v3 \
  --set "inputs.ckpt.path=$DPO_CKPT" || exit 1

log "=== all three steps completed ==="
if [[ -f eval_report.py ]] && command -v python3 >/dev/null; then
  log "eval report:"
  python3 eval_report.py 2>&1 | tee -a "$LOG_FILE"
fi