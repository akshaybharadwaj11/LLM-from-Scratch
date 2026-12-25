#!/usr/bin/env bash
# Usage (inside the job): bash eval.sh <checkpoint_dir> <output_dir>
set -euo pipefail

CKPT=$1
OUT=$2
MODEL_NAME=${MODEL_NAME:-model}
N_PROMPTS=${N_PROMPTS:-300}
mkdir -p "$OUT"
pip install -q transformers huggingface_hub

# Same seed every time -> every model is scored on identical prompts.
python build_eval_set.py --out "$OUT/eval_set.jsonl" --n "$N_PROMPTS"

torchrun --nproc-per-node 4 eval_gen.py \
  `# --- model shape: must match train.sh exactly` \
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
  --seq-length 512 --max-position-embeddings 512 \
  --num-experts 8 --moe-router-topk 2 --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  --fp16 --transformer-impl local \
  --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
  --micro-batch-size 1 --global-batch-size 4 --seed 1234 \
  `# --- weights only` \
  --load "$CKPT" --no-load-optim --no-load-rng --exit-on-missing-checkpoint \
  `# --- evaluation` \
  --eval-set "$OUT/eval_set.jsonl" --out-dir "$OUT" --model-name "$MODEL_NAME" \
  --gen-batch 32 --loss-batch 8 --max-new-tokens 256 --temperature 0.8 --top-k 40