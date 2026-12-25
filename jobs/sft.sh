#!/usr/bin/env bash
# Usage (inside the job): bash sft.sh <sft_data_dir> <base_checkpoint_dir> <output_dir>
set -euo pipefail

DATA=$1
BASE=$2
OUT=$3
ITERS=${ITERS:-1500}
LR=${LR:-1e-4}

pip install -q transformers
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Same header format as train.sh, so compare_runs.py can summarize SFT runs too.
echo "=== nodes=1 node_rank=0 TP=1 PP=1 EP=1 precision=fp16 iters=$ITERS ==="

torchrun --nproc-per-node 4 sft_gpt.py \
  `# --- model shape: must match train.sh exactly` \
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
  --seq-length 512 --max-position-embeddings 512 \
  --num-experts 8 --moe-router-topk 2 \
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 0.01 \
  --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  --use-distributed-optimizer \
  --fp16 --transformer-impl local \
  --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
  `# --- SFT hyperparameters: lower LR than pretraining, short warmup` \
  --micro-batch-size 8 --global-batch-size 128 \
  --train-iters "$ITERS" --lr "$LR" --min-lr 1e-5 --lr-decay-style cosine \
  --lr-warmup-iters 50 --weight-decay 0.1 --adam-beta2 0.95 --clip-grad 1.0 \
  --seed 1234 \
  `# --- data + tokenizer` \
  --sft-data-dir "$DATA" \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
  --num-workers 2 \
  `# --- start from the pretrained weights (fresh optimizer, iteration reset)` \
  --load "$BASE" --finetune --exit-on-missing-checkpoint \
  `# --- logging, eval, checkpoints` \
  --log-interval 10 --log-throughput \
  --eval-interval 250 --eval-iters 10 \
  --tensorboard-dir "$OUT/tensorboard" --log-validation-ppl-to-tensorboard \
  --save "$OUT/checkpoints" --save-interval 500