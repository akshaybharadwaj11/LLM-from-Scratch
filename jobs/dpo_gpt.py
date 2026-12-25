"""Direct Preference Optimization (DPO) on top of Megatron's training loop.

Each sample is one preference pair. The policy (initialized from SFT v3 with
--finetune) scores chosen and rejected responses in one forward pass; the
reference log-probabilities were computed by dpo_gen.py with the same SFT v3
weights, so no second model is needed here.

  reward(y)  = beta * (log pi(y|x) - log pi_ref(y|x))
  loss       = -log sigmoid(reward(chosen) - reward(rejected))

With dropout off (--hidden-dropout 0 --attention-dropout 0), policy == reference
at step 0, so the first logged dpo loss should be ln 2 = 0.693 and reward acc
about 0.5: a built-in correctness check. Requires TP=1, PP=1 (DP only).
"""
import json
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F

from gen_utils import make_sequence, per_token_nll
from megatron.core.enums import ModelType
from megatron.training import get_args, get_tokenizer, pretrain, print_rank_0
from pretrain_gpt import model_provider


def add_dpo_args(parser):
    g = parser.add_argument_group("dpo")
    g.add_argument("--dpo-data-dir", required=True, help="folder with pairs.jsonl from dpo_gen.py")
    g.add_argument("--dpo-beta", type=float, default=0.1)
    g.add_argument("--dpo-valid-every", type=int, default=20, help="every Nth pair (by id) is validation")
    return parser


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, pairs, seq_len, pad_id, num_samples, seed, name):
        self.pairs, self.seq_len, self.pad_id = pairs, seq_len, pad_id
        n = len(pairs)
        num_samples = max(int(num_samples or 0), 1)
        rng = np.random.default_rng(seed)
        epochs = -(-num_samples // n)
        self.order = np.concatenate([rng.permutation(n) for _ in range(epochs)])[:num_samples]
        print_rank_0(f"> DPO {name}: {n:,} pairs -> {num_samples:,} samples (~{num_samples / n:.2f} epochs)")

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        p = self.pairs[int(self.order[i])]
        c_tok, c_lab, c_mask = make_sequence(p["prompt_ids"], p["chosen_ids"], self.seq_len, self.pad_id)
        r_tok, r_lab, r_mask = make_sequence(p["prompt_ids"], p["rejected_ids"], self.seq_len, self.pad_id)
        return {
            "chosen_tokens": c_tok, "chosen_labels": c_lab, "chosen_mask": c_mask,
            "rejected_tokens": r_tok, "rejected_labels": r_lab, "rejected_mask": r_mask,
            "ref_chosen": torch.tensor(p["ref_chosen"], dtype=torch.float),
            "ref_rejected": torch.tensor(p["ref_rejected"], dtype=torch.float),
        }


def dpo_datasets_provider(train_val_test_num_samples):
    args = get_args()
    with open(f"{args.dpo_data_dir}/pairs.jsonl") as f:
        pairs = [json.loads(line) for line in f]
    valid = [p for p in pairs if p["id"] % args.dpo_valid_every == 0]
    train = [p for p in pairs if p["id"] % args.dpo_valid_every != 0]
    pad = get_tokenizer().eod
    return (PairDataset(train, args.seq_length, pad, train_val_test_num_samples[0], args.seed, "train"),
            PairDataset(valid, args.seq_length, pad, train_val_test_num_samples[1], args.seed + 1, "valid"),
            None)


dpo_datasets_provider.is_distributed = True


def dpo_loss(mask, ref_chosen, ref_rejected, nll):
    args = get_args()
    logp = -(nll * mask).sum(-1)
    n = ref_chosen.numel()
    r_chosen = args.dpo_beta * (logp[:n] - ref_chosen)
    r_rejected = args.dpo_beta * (logp[n:] - ref_rejected)
    margin = r_chosen - r_rejected
    loss = -F.logsigmoid(margin).mean()
    report = {
        "dpo loss": loss.detach(),
        "reward acc": (margin > 0).float().mean().detach(),
        "reward margin": margin.mean().detach(),
        "chosen reward": r_chosen.mean().detach(),
        "rejected reward": r_rejected.mean().detach(),
    }
    return loss, report  # 2-tuple: Megatron averages over micro-batches


def forward_step(data_iterator, model):
    b = next(data_iterator)
    b = {k: v.cuda(non_blocking=True) for k, v in b.items()}
    tokens = torch.cat([b["chosen_tokens"], b["rejected_tokens"]])
    labels = torch.cat([b["chosen_labels"], b["rejected_labels"]])
    mask = torch.cat([b["chosen_mask"], b["rejected_mask"]])
    nll = per_token_nll(model, tokens, labels)  # chosen rows first, then rejected
    return nll, partial(dpo_loss, mask, b["ref_chosen"], b["ref_rejected"])


if __name__ == "__main__":
    pretrain(
        dpo_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=add_dpo_args,
    )
