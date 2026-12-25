"""Environment test for the megatron-ngc image on a 4-GPU node.

Checks, in order: CUDA visible, Megatron imports, fp16 matmul works,
and NCCL all_reduce across all 4 GPUs gives the right answer.
"""
import importlib.metadata as md
import os

import torch
import torch.distributed as dist

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl")
rank, world = dist.get_rank(), dist.get_world_size()

import megatron.core  # noqa: F401  (fails here if the Megatron install is broken)

if rank == 0:
    print("torch", torch.__version__, "| cuda", torch.version.cuda,
          "| nccl", torch.cuda.nccl.version())
    try:
        print("megatron-core", md.version("megatron-core"))
    except md.PackageNotFoundError:
        print("megatron-core imported (version metadata not found)")
    print("gpu", torch.cuda.get_device_name(), "capability",
          torch.cuda.get_device_capability())

# fp16 matmul (T4s have no bf16)
a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
assert torch.isfinite(a @ a).all(), "fp16 matmul produced non-finite values"

# NCCL all_reduce: each rank contributes its rank id; sum should be 0+1+2+3 = 6
t = torch.tensor([float(rank)], device="cuda")
dist.all_reduce(t)
expected = world * (world - 1) / 2
print(f"rank {rank}/{world}: all_reduce = {t.item()} (expected {expected})")
assert t.item() == expected, "NCCL all_reduce returned the wrong value"

dist.barrier()
if rank == 0:
    print("ENV TEST PASSED")
dist.destroy_process_group()