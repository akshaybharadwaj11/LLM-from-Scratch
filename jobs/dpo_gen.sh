#!/usr/bin/env bash
# Usage (inside the job): bash dpo_gen.sh <reference_checkpoint_dir> <output_dir>
set -euo pipefail

CKPT=$1
OUT=$2
N_PROMPTS=${N_PROMPTS:-6000}
SAMPLES=${SAMPLES_PER_PROMPT:-4}
mkdir -p "$OUT"
pip install -q transformers huggingface_hub

python build_dpo_prompts.py --out "$OUT/prompts.jsonl" --n "$N_PROMPTS"

torchrun --nproc-per-node 4 dpo_gen.py \
  `# --- model shape: must match train.sh exactly` \
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
  --seq-length 512 --max-position-embeddings 512 \
  --num-experts 8 --moe-router-topk 2 --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  --fp16 --transformer-impl local \
  --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
  --micro-batch-size 1 --global-batch-size 4 --seed 1234 \
  `# --- weights only (this checkpoint is also the DPO reference model)` \
  --load "$CKPT" --no-load-optim --no-load-rng --exit-on-missing-checkpoint \
  `# --- sampling` \
  --prompts-file "$OUT/prompts.jsonl" --out-dir "$OUT" \
  --samples-per-prompt "$SAMPLES" --gen-batch 32 --max-new-tokens 256 \
  --temperature 0.9 --top-k 50
