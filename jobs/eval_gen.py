"""Evaluate one checkpoint on the fixed eval set.

Every GPU holds a full copy of the model (DP only) and takes every 4th prompt.
For each prompt: one greedy and one sampled response, generated in batches
(prompts left-padded; the attention mask hides the pads and position ids start
at each prompt's first real token). Also computes the response-only loss of the
held-out reference stories under the instruction template (teacher forcing).
Rank 0 merges, scores with eval_metrics.py, and writes:
  metrics.json     aggregate scores + response loss
  responses.jsonl  every prompt with both responses
  examples.md      the first 10 prompts, for reading
"""
import json
import math
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F

from eval_metrics import aggregate
from megatron.core.enums import ModelType
from megatron.training import get_args, get_tokenizer
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model
from pretrain_gpt import model_provider

TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"  # must match sft_prep.py


def add_eval_args(parser):
    g = parser.add_argument_group("eval")
    g.add_argument("--eval-set", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--model-name", required=True)
    g.add_argument("--gen-batch", type=int, default=32)
    g.add_argument("--loss-batch", type=int, default=8)
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=40)
    return parser


initialize_megatron(extra_args_provider=add_eval_args)
args = get_args()
tok = get_tokenizer()
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda")

model = get_model(model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
iteration, _ = load_checkpoint(model, None, None)
model = model[0]
model.eval()


@torch.no_grad()
def generate(prompt_ids, greedy, gen):
    """Batched decoding without a KV cache. Returns [(text, ended_with_eos)]."""
    B = len(prompt_ids)
    P = max(len(p) for p in prompt_ids)
    pads = torch.tensor([P - len(p) for p in prompt_ids], device=dev)
    tokens = torch.full((B, P), tok.eod, dtype=torch.long, device=dev)
    for i, p in enumerate(prompt_ids):
        tokens[i, P - len(p):] = torch.tensor(p, device=dev)

    out = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(args.max_new_tokens):
        L = tokens.size(1)
        if L > args.seq_length:
            break
        ar = torch.arange(L, device=dev)
        position_ids = (ar[None, :] - pads[:, None]).clamp(min=0)
        future = ar[None, :] > ar[:, None]                    # [L, L]: key after query
        pad_key = ar[None, None, :] < pads[:, None, None]     # [B, 1, L]: key is padding
        mask = (future[None] | pad_key)[:, None]              # [B, 1, L, L], True = masked
        logits = model(tokens, position_ids, mask)[:, -1, :].float()
        logits[:, tok.vocab_size:] = -float("inf")
        if greedy:
            nxt = logits.argmax(-1)
        else:
            logits = logits / args.temperature
            kth = torch.topk(logits, args.top_k, dim=-1).values[:, [-1]]
            logits[logits < kth] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).squeeze(1)
        for i, t in enumerate(nxt.tolist()):
            if done[i]:
                continue
            if t == tok.eod:
                done[i] = True
            else:
                out[i].append(t)
        if all(done):
            break
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
    return [(tok.detokenize(o), d) for o, d in zip(out, done)]


@torch.no_grad()
def response_loss(items):
    """Summed cross-entropy over reference-response tokens (+ end-of-text), and their count."""
    seqs, plens = [], []
    for it in items:
        p = tok.tokenize(TEMPLATE.format(instruction=it["instruction"]))
        r = tok.tokenize(it["reference"]) + [tok.eod]
        seqs.append((p + r)[: args.seq_length + 1])
        plens.append(len(p))
    S = max(len(s) for s in seqs) - 1
    B = len(seqs)
    full = torch.full((B, S + 1), tok.eod, dtype=torch.long, device=dev)
    loss_mask = torch.zeros(B, S, device=dev)
    for i, s in enumerate(seqs):
        full[i, : len(s)] = torch.tensor(s, device=dev)
        loss_mask[i, plens[i] - 1: len(s) - 1] = 1.0
    inp, labels = full[:, :-1], full[:, 1:]
    position_ids = torch.arange(S, device=dev)[None].expand(B, S)
    causal = torch.triu(torch.ones(S, S, dtype=torch.bool, device=dev), 1)[None, None]
    logits = model(inp, position_ids, causal).float()
    logits[..., tok.vocab_size:] = -float("inf")
    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), reduction="none")
    return (ce.view(B, S) * loss_mask).sum().item(), loss_mask.sum().item()


with open(args.eval_set) as f:
    items = [json.loads(line) for line in f]
mine = items[rank::world]
gen = torch.Generator(device=dev).manual_seed(args.seed + rank)

records = []
for start in range(0, len(mine), args.gen_batch):
    batch = mine[start:start + args.gen_batch]
    ids = [tok.tokenize(TEMPLATE.format(instruction=it["instruction"])) for it in batch]
    greedy = generate(ids, greedy=True, gen=gen)
    sampled = generate(ids, greedy=False, gen=gen)
    for it, (g_text, g_eos), (s_text, s_eos) in zip(batch, greedy, sampled):
        rec = {k: it[k] for k in ("id", "subset", "instruction", "words", "wants_dialogue")}
        rec.update(greedy=g_text, greedy_eos=g_eos, sampled=s_text, sampled_eos=s_eos)
        records.append(rec)
    if rank == 0:
        print(f"[rank 0] generated {start + len(batch)}/{len(mine)}", flush=True)

loss_sum, loss_tokens = 0.0, 0.0
for start in range(0, len(mine), args.loss_batch):
    s, n = response_loss(mine[start:start + args.loss_batch])
    loss_sum, loss_tokens = loss_sum + s, loss_tokens + n

with open(f"/tmp/eval_rank{rank}.json", "w") as f:
    json.dump({"records": records, "loss_sum": loss_sum, "loss_tokens": loss_tokens}, f)
dist.barrier()

if rank == 0:
    all_records, total_loss, total_tokens = [], 0.0, 0.0
    for r in range(world):
        with open(f"/tmp/eval_rank{r}.json") as f:
            part = json.load(f)
        all_records += part["records"]
        total_loss += part["loss_sum"]
        total_tokens += part["loss_tokens"]
    all_records.sort(key=lambda r: r["id"])

    resp_loss = total_loss / total_tokens
    metrics = {
        "model": args.model_name,
        "checkpoint": args.load,
        "iteration": iteration,
        "n_prompts": len(all_records),
        "response_loss": round(resp_loss, 4),
        "response_ppl": round(math.exp(resp_loss), 3),
        "scores": aggregate(all_records),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.out_dir}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(f"{args.out_dir}/responses.jsonl", "w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    with open(f"{args.out_dir}/examples.md", "w") as f:
        f.write(f"# {args.model_name} (iteration {iteration})\n\n")
        for r in all_records[:10]:
            f.write(f"## [{r['subset']}] {r['instruction']}\n\n**Greedy:** {r['greedy']}\n\n"
                    f"**Sampled:** {r['sampled']}\n\n")
    print(json.dumps(metrics, indent=2))
    print("EVAL DONE")

dist.barrier()