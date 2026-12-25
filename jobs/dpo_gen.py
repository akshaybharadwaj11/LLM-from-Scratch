"""Build DPO preference pairs with SFT v3 as both the sampler and the reference model.

Per prompt: K sampled responses -> automatic scores -> one length-matched
(chosen, rejected) pair (dpo_select.py). Then the reference log-probabilities
log p_ref(response | prompt) of both responses are computed here, once, so DPO
training needs no second model in memory. The policy starts from the same
checkpoint with dropout off, so its first-step DPO loss should be ln 2 = 0.693.

Outputs (rank 0): pairs.jsonl, stats.json, examples.md
"""
import json
import os
from collections import Counter

import torch
import torch.distributed as dist

from dpo_select import select_pair
from eval_metrics import has_word
from gen_utils import generate_ids, sequence_logprobs, warmup_labels_path
from megatron.core.enums import ModelType
from megatron.training import get_args, get_tokenizer
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model
from pretrain_gpt import model_provider

TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"  # must match sft_prep.py


def add_args(parser):
    g = parser.add_argument_group("dpo-data")
    g.add_argument("--prompts-file", required=True)
    g.add_argument("--out-dir", required=True)
    g.add_argument("--samples-per-prompt", type=int, default=4)
    g.add_argument("--gen-batch", type=int, default=32)
    g.add_argument("--max-new-tokens", type=int, default=256)
    g.add_argument("--temperature", type=float, default=0.9)
    g.add_argument("--top-k", type=int, default=50)
    return parser


initialize_megatron(extra_args_provider=add_args)
args = get_args()
tok = get_tokenizer()
rank, world = dist.get_rank(), dist.get_world_size()
dev = torch.device("cuda")

model = get_model(model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
iteration, _ = load_checkpoint(model, None, None)
model = model[0]
model.eval()
warmup_labels_path(model, tok.eod, dev)  # create NCCL's TP communicator while GPU memory is free

with open(args.prompts_file) as f:
    prompts = [json.loads(line) for line in f]
mine = prompts[rank::world]
K = args.samples_per_prompt
per_batch = max(1, args.gen_batch // K)
gen = torch.Generator(device=dev).manual_seed(args.seed + 100 * rank)

pairs, reasons, sample_pass = [], Counter(), []
for start in range(0, len(mine), per_batch):
    chunk = mine[start:start + per_batch]
    p_ids = [tok.tokenize(TEMPLATE.format(instruction=it["instruction"])) for it in chunk]
    outs = generate_ids(model, [p for p in p_ids for _ in range(K)], eod=tok.eod,
                        vocab_size=tok.vocab_size, seq_len=args.seq_length,
                        max_new_tokens=args.max_new_tokens, greedy=False,
                        temperature=args.temperature, top_k=args.top_k, generator=gen, device=dev)
    batch_pairs = []
    for j, it in enumerate(chunk):
        samples = [{"ids": ids, "text": tok.detokenize(ids), "ended": ended}
                   for ids, ended in outs[j * K:(j + 1) * K]]
        pair, reason = select_pair(samples, it["words"], it["wants_dialogue"])
        reasons[reason] += 1
        sample_pass += [all(has_word(s["text"], w) for w in it["words"]) for s in samples]
        if pair:
            batch_pairs.append((it, p_ids[j], pair))

    if batch_pairs:
        torch.cuda.empty_cache()  # hand generation's cached blocks back before scoring
        resp = lambda s: s["ids"] + ([tok.eod] if s["ended"] else [])
        prompts_x2 = [p for _, p, _ in batch_pairs] * 2
        responses = [resp(pr["chosen"]) for _, _, pr in batch_pairs] + \
                    [resp(pr["rejected"]) for _, _, pr in batch_pairs]
        ref = sequence_logprobs(model, prompts_x2, responses, args.seq_length, tok.eod, dev)
        n = len(batch_pairs)
        for k, (it, p, pr) in enumerate(batch_pairs):
            pairs.append({
                "id": it["id"], "instruction": it["instruction"], "words": it["words"],
                "prompt_ids": p,
                "chosen_ids": resp(pr["chosen"]), "rejected_ids": resp(pr["rejected"]),
                "chosen_text": pr["chosen"]["text"], "rejected_text": pr["rejected"]["text"],
                "chosen_words": pr["chosen_metrics"]["words"], "rejected_words": pr["rejected_metrics"]["words"],
                "rejected_recall": pr["rejected_metrics"]["word_recall"],
                "ref_chosen": ref[k], "ref_rejected": ref[n + k],
            })
    if rank == 0:
        print(f"[rank 0] {start + len(chunk)}/{len(mine)} prompts, {len(pairs)} pairs", flush=True)

with open(f"/tmp/dpo_rank{rank}.json", "w") as f:
    json.dump({"pairs": pairs, "reasons": dict(reasons), "sample_pass": sample_pass}, f)
dist.barrier()

if rank == 0:
    all_pairs, all_reasons, all_pass = [], Counter(), []
    for r in range(world):
        with open(f"/tmp/dpo_rank{r}.json") as f:
            part = json.load(f)
        all_pairs += part["pairs"]
        all_reasons.update(part["reasons"])
        all_pass += part["sample_pass"]
    all_pairs.sort(key=lambda p: p["id"])
    n = len(all_pairs)
    mean = lambda key: sum(p[key] for p in all_pairs) / max(n, 1)
    stats = {
        "reference_checkpoint": args.load, "iteration": iteration,
        "prompts": len(prompts), "samples_per_prompt": K, "pairs": n,
        "pair_yield": round(n / max(len(prompts), 1), 3),
        "outcomes": dict(all_reasons),
        "sample_all_words_rate": round(sum(all_pass) / max(len(all_pass), 1), 3),
        "mean_words_chosen": round(mean("chosen_words"), 1),
        "mean_words_rejected": round(mean("rejected_words"), 1),
        "mean_abs_length_gap_words": round(sum(abs(p["chosen_words"] - p["rejected_words"]) for p in all_pairs) / max(n, 1), 1),
        "mean_rejected_recall": round(mean("rejected_recall"), 3),
        "mean_ref_logp_chosen": round(mean("ref_chosen"), 2),
        "mean_ref_logp_rejected": round(mean("ref_rejected"), 2),
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(f"{args.out_dir}/pairs.jsonl", "w") as f:
        for p in all_pairs:
            f.write(json.dumps(p) + "\n")
    with open(f"{args.out_dir}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    with open(f"{args.out_dir}/examples.md", "w") as f:
        for p in all_pairs[:8]:
            f.write(f"## {p['instruction']}\n\nRequired: {', '.join(p['words'])}\n\n"
                    f"**Chosen:** {p['chosen_text']}\n\n**Rejected:** {p['rejected_text']}\n\n")
    print(json.dumps(stats, indent=2))
    print("DPO DATA DONE")

dist.barrier()