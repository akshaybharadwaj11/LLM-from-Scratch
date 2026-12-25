# #!/usr/bin/env bash
# # Usage (inside the job): bash generate.sh <checkpoint_dir> <output_dir>
# set -euo pipefail

# CKPT=$1
# OUT=$2
# mkdir -p "$OUT"
# pip install -q transformers

# torchrun --nproc-per-node 1 generate.py \
#   `# --- model shape: must match train.sh exactly` \
#   --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
#   --seq-length 512 --max-position-embeddings 512 \
#   --num-experts 8 --moe-router-topk 2 --moe-token-dispatcher-type alltoall \
#   --disable-bias-linear \
#   --fp16 --transformer-impl local \
#   --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
#   --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
#   --micro-batch-size 1 --global-batch-size 1 --seed 1234 \
#   `# --- weights only: skip optimizer and RNG state` \
#   --load "$CKPT" --no-load-optim --no-load-rng --exit-on-missing-checkpoint \
#   `# --- generation` \
#   --prompts-file prompts.txt --out-file "$OUT/samples.md" \
#   --max-new-tokens 200 --temperature 0.8 --top-k 40

#!/usr/bin/env bash
# Usage (inside the job): bash generate.sh <checkpoint_dir> <output_dir>
set -euo pipefail

CKPT=$1
OUT=$2
PROMPTS=${PROMPTS:-prompts.txt}
TEMPLATE_FLAG=""
if [ "${TEMPLATE:-0}" = "1" ]; then TEMPLATE_FLAG="--instruction-template"; fi
mkdir -p "$OUT"
pip install -q transformers

torchrun --nproc-per-node 1 generate.py \
  `# --- model shape: must match train.sh exactly` \
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
  --seq-length 512 --max-position-embeddings 512 \
  --num-experts 8 --moe-router-topk 2 --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  --fp16 --transformer-impl local \
  --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
  --micro-batch-size 1 --global-batch-size 1 --seed 1234 \
  `# --- weights only: skip optimizer and RNG state` \
  --load "$CKPT" --no-load-optim --no-load-rng --exit-on-missing-checkpoint \
  `# --- generation` \
  --prompts-file "$PROMPTS" --out-file "$OUT/samples.md" $TEMPLATE_FLAG \
  --max-new-tokens 200 --temperature 0.8 --top-k 40