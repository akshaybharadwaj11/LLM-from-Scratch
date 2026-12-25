#!/usr/bin/env bash
# Usage (inside the job): bash dpo.sh <pairs_dir> <sft_v3_checkpoint_dir> <output_dir>
set -euo pipefail

DATA=$1
BASE=$2
OUT=$3
ITERS=${ITERS:-150}
LR=${LR:-5e-6}
BETA=${BETA:-0.1}

pip install -q transformers
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Same header format as train.sh, so compare_runs.py can list DPO runs too.
echo "=== nodes=1 node_rank=0 TP=1 PP=1 EP=1 precision=fp16 iters=$ITERS ==="

torchrun --nproc-per-node 4 dpo_gpt.py \
  `# --- model shape: must match train.sh exactly; DP only (TP=1, PP=1)` \
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
  --seq-length 512 --max-position-embeddings 512 \
  --num-experts 8 --moe-router-topk 2 \
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 0.01 \
  --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --use-distributed-optimizer \
  --fp16 --transformer-impl local \
  --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
  `# --- dropout off: policy must equal the reference at step 0 (loss = ln 2)` \
  --hidden-dropout 0.0 --attention-dropout 0.0 \
  `# --- DPO: 64 pairs per step, 4 pairs (8 sequences) per GPU micro-batch` \
  --micro-batch-size 4 --global-batch-size 64 \
  --train-iters "$ITERS" --lr "$LR" --min-lr 5e-7 --lr-decay-style cosine \
  --lr-warmup-iters 10 --weight-decay 0.0 --adam-beta2 0.95 --clip-grad 1.0 \
  --seed 1234 \
  --dpo-data-dir "$DATA" --dpo-beta "$BETA" \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
  --num-workers 2 \
  `# --- start from SFT v3 weights (fresh optimizer)` \
  --load "$BASE" --finetune --exit-on-missing-checkpoint \
  `# --- logging, eval, checkpoints` \
  --log-interval 5 --log-throughput \
  --eval-interval 50 --eval-iters 5 \
  --tensorboard-dir "$OUT/tensorboard" \
  --save "$OUT/checkpoints" --save-interval "$ITERS"
