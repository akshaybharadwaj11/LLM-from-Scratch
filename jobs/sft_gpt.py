"""Supervised fine-tuning (SFT) with loss on response tokens only.

Reuses pretrain_gpt.py's model_provider and forward_step (whose loss already
averages over loss_mask); only the dataset is new. Each sample is
    [instruction prompt][response][EOS][padding]
and loss_mask is 1 exactly where the label is a response token or the final
EOS, and 0 on the prompt and padding.

Start from a pretrained checkpoint with --load <ckpt> --finetune
(weights only: fresh optimizer, iteration counter reset to 0).
"""
import numpy as np
import torch

from megatron.core.enums import ModelType
from megatron.training import get_args, get_tokenizer, pretrain, print_rank_0
from pretrain_gpt import forward_step, model_provider


def add_sft_args(parser):
    g = parser.add_argument_group("sft")
    g.add_argument("--sft-data-dir", required=True,
                   help="folder with {split}_tokens.npy, {split}_offsets.npy, {split}_prompt_len.npy")
    return parser


def build_loss_mask(seq_len, n_tokens, prompt_len):
    """Position t predicts token t+1. Train where t+1 is a response token: prompt_len-1 <= t <= n_tokens-2."""
    mask = torch.zeros(seq_len, dtype=torch.float)
    mask[max(prompt_len - 1, 0): n_tokens - 1] = 1.0
    return mask


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, split, seq_len, pad_id, num_samples, seed):
        self.tokens = np.load(f"{data_dir}/{split}_tokens.npy", mmap_mode="r")
        self.offsets = np.load(f"{data_dir}/{split}_offsets.npy")
        self.prompt_len = np.load(f"{data_dir}/{split}_prompt_len.npy")
        n = len(self.prompt_len)
        num_samples = max(int(num_samples or 0), 1)
        rng = np.random.default_rng(seed)
        epochs = -(-num_samples // n)  # ceil
        self.order = np.concatenate([rng.permutation(n) for _ in range(epochs)])[:num_samples]
        self.seq_len, self.pad_id = seq_len, pad_id
        # Megatron convention: True = masked out (future positions)
        self.attention_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), 1).unsqueeze(0)
        self.position_ids = torch.arange(seq_len, dtype=torch.long)
        print_rank_0(f"> SFT {split}: {n:,} examples -> {num_samples:,} samples "
                     f"(~{num_samples / n:.2f} epochs)")

    def __len__(self):
        return len(self.order)

    def __getitem__(self, i):
        j = int(self.order[i])
        ids = np.asarray(self.tokens[self.offsets[j]:self.offsets[j + 1]], dtype=np.int64)
        ids = ids[: self.seq_len + 1]
        n = len(ids)
        full = torch.full((self.seq_len + 1,), self.pad_id, dtype=torch.long)
        full[:n] = torch.from_numpy(ids)
        return {
            "tokens": full[:-1],
            "labels": full[1:],
            "loss_mask": build_loss_mask(self.seq_len, n, int(self.prompt_len[j])),
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
        }


def sft_datasets_provider(train_val_test_num_samples):
    args = get_args()
    pad_id = get_tokenizer().eod
    train = SFTDataset(args.sft_data_dir, "train", args.seq_length, pad_id,
                       train_val_test_num_samples[0], args.seed)
    valid = SFTDataset(args.sft_data_dir, "valid", args.seq_length, pad_id,
                       train_val_test_num_samples[1], args.seed + 1)
    return train, valid, None


sft_datasets_provider.is_distributed = True  # every rank builds its own (cheap) dataset object


if __name__ == "__main__":
    pretrain(
        sft_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=add_sft_args,
    )