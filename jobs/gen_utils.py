"""GPU helpers shared by the DPO jobs.

make_sequence      prompt + response -> (inputs, labels, loss_mask); the SAME function
                   builds sequences for reference scoring and for DPO training, so the
                   reference and policy log-probabilities cover identical tokens.
generate_ids       batched left-padded decoding without a KV cache (as in eval_gen.py),
                   returning token ids rather than text, so nothing is re-tokenized.
sequence_logprobs  summed log-probability of the response tokens of each sequence,
                   computed through the model's labels path, exactly as training does.
"""
import torch


def make_sequence(prompt_ids, response_ids, seq_len, pad_id):
    ids = (list(prompt_ids) + list(response_ids))[: seq_len + 1]
    n = len(ids)
    full = torch.full((seq_len + 1,), pad_id, dtype=torch.long)
    full[:n] = torch.tensor(ids, dtype=torch.long)
    loss_mask = torch.zeros(seq_len, dtype=torch.float)
    loss_mask[max(len(prompt_ids) - 1, 0): n - 1] = 1.0  # predict response tokens only
    return full[:-1], full[1:], loss_mask


def per_token_nll(model, tokens, labels):
    """Model's per-token negative log-likelihood, [batch, seq]."""
    b, s = tokens.shape
    position_ids = torch.arange(s, device=tokens.device).unsqueeze(0).expand(b, s)
    causal = torch.triu(torch.ones(s, s, dtype=torch.bool, device=tokens.device), 1)[None, None]
    nll = model(tokens, position_ids, causal, labels=labels)
    if nll.shape != (b, s) and nll.dim() == 2 and nll.t().shape == (b, s):
        nll = nll.t()
    return nll.float()


@torch.no_grad()
def warmup_labels_path(model, pad_id, device):
    """Run one tiny forward through the labels path right after loading the model.

    Megatron's cross-entropy does an all_reduce over the tensor-parallel group even
    when that group has one rank, and NCCL creates that communicator lazily on first
    use, allocating ~512 MB of GPU memory outside PyTorch's allocator. If the first
    use comes after generation has filled PyTorch's memory cache, that allocation
    fails ("Failed to CUDA calloc 536870912 bytes"). Doing it first, while the GPU is
    nearly empty, avoids that.
    """
    t = torch.full((1, 8), pad_id, dtype=torch.long, device=device)
    per_token_nll(model, t, t)
    torch.cuda.synchronize()


@torch.no_grad()
def sequence_logprobs(model, prompts, responses, seq_len, pad_id, device):
    """Sum of log p(response token) for each (prompt, response) pair."""
    rows = [make_sequence(p, r, seq_len, pad_id) for p, r in zip(prompts, responses)]
    tokens = torch.stack([r[0] for r in rows]).to(device)
    labels = torch.stack([r[1] for r in rows]).to(device)
    mask = torch.stack([r[2] for r in rows]).to(device)
    nll = per_token_nll(model, tokens, labels)
    return (-(nll * mask).sum(-1)).tolist()


@torch.no_grad()
def generate_ids(model, prompt_ids, *, eod, vocab_size, seq_len, max_new_tokens,
                 greedy, temperature, top_k, generator, device):
    """Returns [(response_token_ids, ended_with_eod)] for a batch of prompts."""
    B = len(prompt_ids)
    P = max(len(p) for p in prompt_ids)
    pads = torch.tensor([P - len(p) for p in prompt_ids], device=device)
    tokens = torch.full((B, P), eod, dtype=torch.long, device=device)
    for i, p in enumerate(prompt_ids):
        tokens[i, P - len(p):] = torch.tensor(p, device=device)

    out = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(max_new_tokens):
        L = tokens.size(1)
        if L > seq_len:
            break
        ar = torch.arange(L, device=device)
        position_ids = (ar[None, :] - pads[:, None]).clamp(min=0)
        future = ar[None, :] > ar[:, None]
        pad_key = ar[None, None, :] < pads[:, None, None]
        mask = (future[None] | pad_key)[:, None]
        logits = model(tokens, position_ids, mask)[:, -1, :].float()
        logits[:, vocab_size:] = -float("inf")
        if greedy:
            nxt = logits.argmax(-1)
        else:
            logits = logits / temperature
            kth = torch.topk(logits, top_k, dim=-1).values[:, [-1]]
            logits[logits < kth] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator).squeeze(1)
        for i, t in enumerate(nxt.tolist()):
            if done[i]:
                continue
            if t == eod:
                done[i] = True
            else:
                out[i].append(t)
        if all(done):
            break
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
    return list(zip(out, done))