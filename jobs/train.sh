#!/usr/bin/env bash
# Megatron pretraining launcher for Azure ML.
# Usage (inside the job): bash train.sh <data_dir> <output_dir>
# Parallelism comes from env vars: TP, PP, EP (DP is implied: GPUs / (TP*PP)).
set -euo pipefail

DATA=$1
OUT=$2
TP=${TP:-1}
PP=${PP:-1}
EP=${EP:-1}
ITERS=${ITERS:-300}
SAVE_INTERVAL=${SAVE_INTERVAL:-$ITERS}   # checkpoint every N iterations (default: only at the end)
EVAL_INTERVAL=${EVAL_INTERVAL:-$ITERS}
WARMUP=${WARMUP:-50}
OVERLAP=${OVERLAP:-0}   # 1 = overlap gradient/parameter communication with compute
PRECISION=${PRECISION:-fp16}   # fp16 | fp32 (Megatron's expert parallelism refuses fp16)
GPUS_PER_NODE=${GPUS_PER_NODE:-4}

# One install per node (torchrun starts the 4 GPU processes afterwards).
pip install -q transformers

export CUDA_DEVICE_MAX_CONNECTIONS=1   # Megatron needs this for TP/sequence parallel

# Azure ML (process_count_per_instance: 1) sets one process per node:
# WORLD_SIZE = number of nodes, NODE_RANK/RANK = this node's index.
NNODES=${WORLD_SIZE:-1}
THIS_NODE=${NODE_RANK:-${RANK:-0}}

SEQ_PAR=""
if [ "$TP" -gt 1 ]; then SEQ_PAR="--sequence-parallel"; fi

OVERLAP_FLAGS=""
if [ "$OVERLAP" = "1" ]; then OVERLAP_FLAGS="--overlap-grad-reduce --overlap-param-gather"; fi

case "$PRECISION" in
  fp16) PREC_FLAG="--fp16" ;;
  bf16) PREC_FLAG="--bf16" ;;   # A100 only; T4s have no bf16
  fp32) PREC_FLAG="" ;;
  *) echo "unknown PRECISION=$PRECISION"; exit 1 ;;
esac

echo "=== nodes=$NNODES node_rank=$THIS_NODE TP=$TP PP=$PP EP=$EP precision=$PRECISION iters=$ITERS ==="
echo "rendezvous: ${MASTER_ADDR:-localhost}:${MASTER_PORT:-6000}"

torchrun \
  --nproc-per-node "$GPUS_PER_NODE" --nnodes "$NNODES" --node-rank "$THIS_NODE" \
  --master-addr "${MASTER_ADDR:-localhost}" --master-port "${MASTER_PORT:-6000}" \
  /opt/Megatron-LM/pretrain_gpt.py \
  `# --- model: small GPT with 8-expert MoE (~170M total, ~65M active params)` \
  --num-layers 8 --hidden-size 512 --num-attention-heads 8 --ffn-hidden-size 2048 \
  --seq-length 512 --max-position-embeddings 512 \
  --num-experts 8 --moe-router-topk 2 \
  --moe-router-load-balancing-type aux_loss --moe-aux-loss-coeff 0.01 \
  --moe-token-dispatcher-type alltoall \
  --disable-bias-linear \
  `# --- parallelism` \
  --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size "$PP" \
  --expert-model-parallel-size "$EP" $SEQ_PAR \
  --use-distributed-optimizer $OVERLAP_FLAGS \
  `# --- precision + Megatron's own kernels (no Transformer Engine / flash attn on T4)` \
  $PREC_FLAG --transformer-impl local \
  --no-masked-softmax-fusion --no-gradient-accumulation-fusion \
  `# --- training` \
  --micro-batch-size 8 --global-batch-size 128 \
  --train-iters "$ITERS" --lr 6e-4 --min-lr 6e-5 --lr-decay-style cosine \
  --lr-warmup-iters "$WARMUP" --weight-decay 0.1 --adam-beta2 0.95 --clip-grad 1.0 \
  --seed 1234 \
  `# --- data + tokenizer (must match preprocessing)` \
  --train-data-path "$DATA/tinystories_train_text_document" \
  --valid-data-path "$DATA/tinystories_validation_text_document" \
  --tokenizer-type HuggingFaceTokenizer --tokenizer-model gpt2 \
  --data-cache-path "$OUT/data_cache" \
  --num-workers 2 \
  `# --- logging, eval, checkpoints` \
  --log-interval 10 --log-throughput \
  --eval-interval "$EVAL_INTERVAL" --eval-iters 10 \
  --tensorboard-dir "$OUT/tensorboard" \
  --log-timers-to-tensorboard --log-memory-to-tensorboard \
  --log-validation-ppl-to-tensorboard \
  --save "$OUT/checkpoints" --save-interval "$SAVE_INTERVAL" \
  --load "$OUT/checkpoints"   # resumes from the latest checkpoint here; starts fresh if none