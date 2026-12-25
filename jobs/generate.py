# """Sample text from a Megatron GPT checkpoint on a single GPU.

# Builds the model exactly as pretrain_gpt.py does, loads the weights (not the
# optimizer), and for each prompt writes one greedy and one sampled completion.
# Simple full-recompute loop (no KV cache): slow per token, but fine for a few
# short stories from a small model.
# """
# import torch

# from megatron.core.enums import ModelType
# from megatron.training import get_args, get_tokenizer
# from megatron.training.checkpointing import load_checkpoint
# from megatron.training.initialize import initialize_megatron
# from megatron.training.training import get_model
# from pretrain_gpt import model_provider  # same model definition as training


# def add_generation_args(parser):
#     g = parser.add_argument_group("generation")
#     g.add_argument("--prompts-file", required=True)
#     g.add_argument("--out-file", required=True)
#     g.add_argument("--max-new-tokens", type=int, default=200)
#     g.add_argument("--temperature", type=float, default=0.8)
#     g.add_argument("--top-k", type=int, default=40)
#     return parser


# initialize_megatron(extra_args_provider=add_generation_args)
# args = get_args()
# tok = get_tokenizer()

# model = get_model(model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
# iteration, _ = load_checkpoint(model, None, None)
# model = model[0]
# model.eval()


# @torch.no_grad()
# def complete(prompt, greedy):
#     prompt_ids = tok.tokenize(prompt)
#     tokens = torch.tensor([prompt_ids], device="cuda")
#     for _ in range(args.max_new_tokens):
#         x = tokens[:, -args.seq_length:]
#         s = x.size(1)
#         position_ids = torch.arange(s, device="cuda").unsqueeze(0)
#         # Megatron convention: True = masked out (future positions)
#         causal_mask = torch.triu(torch.ones(s, s, dtype=torch.bool, device="cuda"), 1)[None, None]
#         logits = model(x, position_ids, causal_mask)[:, -1, :].float()
#         logits[:, tok.vocab_size:] = -float("inf")  # drop Megatron's vocab padding

#         if greedy:
#             nxt = logits.argmax(-1, keepdim=True)
#         else:
#             logits = logits / args.temperature
#             kth = torch.topk(logits, args.top_k).values[:, [-1]]
#             logits[logits < kth] = -float("inf")
#             nxt = torch.multinomial(torch.softmax(logits, -1), 1)

#         if nxt.item() == tok.eod:
#             break
#         tokens = torch.cat([tokens, nxt], dim=1)
#     return tok.detokenize(tokens[0, len(prompt_ids):].tolist())


# with open(args.prompts_file) as f:
#     prompts = [line.strip() for line in f if line.strip() and not line.startswith("#")]

# lines = [f"# Samples from {args.load} (iteration {iteration})", ""]
# for p in prompts:
#     greedy_text = complete(p, greedy=True)
#     sampled_text = complete(p, greedy=False)
#     block = [
#         f"## Prompt: {p}", "",
#         f"**Greedy:** {p}{greedy_text}", "",
#         f"**Sampled (T={args.temperature}, top-k={args.top_k}):** {p}{sampled_text}", "",
#     ]
#     print("\n".join(block), flush=True)
#     lines += block

# with open(args.out_file, "w") as f:
#     f.write("\n".join(lines))
# print(f"wrote {args.out_file}")

"""Sample text from a Megatron GPT checkpoint on a single GPU.

Builds the model exactly as pretrain_gpt.py does, loads the weights (not the
optimizer), and for each prompt writes one greedy and one sampled completion.
Simple full-recompute loop (no KV cache): slow per token, but fine for a few
short stories from a small model.
"""
import torch

from megatron.core.enums import ModelType
from megatron.training import get_args, get_tokenizer
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron
from megatron.training.training import get_model
from pretrain_gpt import model_provider  # same model definition as training


def add_generation_args(parser):
    g = parser.add_argument_group("generation")
    g.add_argument("--prompts-file", required=True)
    g.add_argument("--out-file", required=True)
    g.add_argument("--max-new-tokens", type=int, default=200)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=40)
    g.add_argument("--instruction-template", action="store_true",
                   help="wrap each prompt in the SFT template (same as sft_prep.py)")
    return parser


TEMPLATE = "### Instruction:\n{instruction}\n\n### Response:\n"  # must match sft_prep.py


initialize_megatron(extra_args_provider=add_generation_args)
args = get_args()
tok = get_tokenizer()

model = get_model(model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
iteration, _ = load_checkpoint(model, None, None)
model = model[0]
model.eval()


@torch.no_grad()
def complete(prompt, greedy):
    if args.instruction_template:
        prompt = TEMPLATE.format(instruction=prompt)
    prompt_ids = tok.tokenize(prompt)
    tokens = torch.tensor([prompt_ids], device="cuda")
    for _ in range(args.max_new_tokens):
        x = tokens[:, -args.seq_length:]
        s = x.size(1)
        position_ids = torch.arange(s, device="cuda").unsqueeze(0)
        # Megatron convention: True = masked out (future positions)
        causal_mask = torch.triu(torch.ones(s, s, dtype=torch.bool, device="cuda"), 1)[None, None]
        logits = model(x, position_ids, causal_mask)[:, -1, :].float()
        logits[:, tok.vocab_size:] = -float("inf")  # drop Megatron's vocab padding

        if greedy:
            nxt = logits.argmax(-1, keepdim=True)
        else:
            logits = logits / args.temperature
            kth = torch.topk(logits, args.top_k).values[:, [-1]]
            logits[logits < kth] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)

        if nxt.item() == tok.eod:
            break
        tokens = torch.cat([tokens, nxt], dim=1)
    return tok.detokenize(tokens[0, len(prompt_ids):].tolist())


with open(args.prompts_file) as f:
    prompts = [line.strip() for line in f if line.strip() and not line.startswith("#")]

mode = "instruction template" if args.instruction_template else "raw prompt"
lines = [f"# Samples from {args.load} (iteration {iteration}, {mode})", ""]
for p in prompts:
    greedy_text = complete(p, greedy=True)
    sampled_text = complete(p, greedy=False)
    # With the template, show the response on its own; without it, show the continuation.
    shown = "" if args.instruction_template else p
    block = [
        f"## Prompt: {p}", "",
        f"**Greedy:** {shown}{greedy_text}", "",
        f"**Sampled (T={args.temperature}, top-k={args.top_k}):** {shown}{sampled_text}", "",
    ]
    print("\n".join(block), flush=True)
    lines += block

with open(args.out_file, "w") as f:
    f.write("\n".join(lines))
print(f"wrote {args.out_file}")