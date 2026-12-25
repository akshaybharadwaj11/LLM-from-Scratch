#!/usr/bin/env bash
# Azure ML setup for the distributed-training project, from scratch.
# Run section by section the first time (copy-paste), so you can see each result.
set -euo pipefail

# ---------------------------------------------------------------------------
# 0. Variables. The region MUST be westus: that's where your low-priority quota was approved.
# ---------------------------------------------------------------------------
SUBSCRIPTION_ID="subscription id"
LOCATION="westus"
RG="rg-dist-train"
WS="mlw-dist-train"

# ---------------------------------------------------------------------------
# 1. Prerequisites (one time)
#    macOS:          brew install azure-cli
#    Ubuntu / WSL:   curl -sL https://aka.ms/InstallAzureCLIDeb | sudo bash
# ---------------------------------------------------------------------------
az extension add -n ml --upgrade
az login
az account set --subscription "$SUBSCRIPTION_ID"

# Register the resource providers the workspace depends on (safe to re-run).
for ns in Microsoft.MachineLearningServices Microsoft.Storage Microsoft.KeyVault \
          Microsoft.ContainerRegistry Microsoft.Insights Microsoft.OperationalInsights; do
  az provider register --namespace "$ns"
done

# ---------------------------------------------------------------------------
# 2. Resource group + workspace (creates storage, Key Vault, App Insights too)
# ---------------------------------------------------------------------------
az group create -n "$RG" -l "$LOCATION"
az ml workspace create -n "$WS" -g "$RG" -l "$LOCATION"

# Set defaults so later commands don't need -g/-w every time.
az configure --defaults group="$RG" workspace="$WS" location="$LOCATION"

# ---------------------------------------------------------------------------
# 3. Compute clusters. Both scale to zero, so they cost nothing while idle.
#    Both draw from your 192-vCPU low-priority pool (A100 node = 96, CPU node = 16).
# ---------------------------------------------------------------------------
# First confirm the GPU sizes are offered in this region (empty output = not offered):
az ml compute list-sizes --location "$LOCATION" \
  --query "[?contains(name,'A100') || contains(name,'T4')].name" -o tsv

az ml compute create -n a100-lowpri --type AmlCompute \
  --size Standard_NC96ads_A100_v4 --tier low_priority \
  --min-instances 0 --max-instances 2 \
  --idle-time-before-scale-down 1200

az ml compute create -n cpu-lowpri --type AmlCompute \
  --size Standard_D16s_v3 --tier low_priority \
  --min-instances 0 --max-instances 1 \
  --idle-time-before-scale-down 300

# ---------------------------------------------------------------------------
# 4. Capacity check: does East US actually have low-priority A100s right now?
#    Submit this first; it runs while the environment builds in step 5.
# ---------------------------------------------------------------------------
az ml job create -f jobs/capacity_check.yml
# Watch it with:  az ml job list --query "[0].{name:name,status:status}" -o table
# Then open the job in Azure ML studio: the log should list 4x A100 80GB.

# ---------------------------------------------------------------------------
# 5. Build the NGC + Megatron environment (takes 20-40 min, runs in the background).
# ---------------------------------------------------------------------------
az ml environment create -f environment/env.yml
# Check progress in studio: Environments -> megatron-ngc -> Build log.

# ---------------------------------------------------------------------------
# 6. Budget alert: easiest in the portal:
#    Cost Management -> Budgets -> Add, scope = this subscription,
#    amount $120, alerts at 50% / 80% / 100% to your email.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Teardown when the project is done (deletes EVERYTHING above, stops all billing):
#   az group delete -n "$RG" --yes --no-wait
# ---------------------------------------------------------------------------