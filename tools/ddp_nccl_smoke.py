#!/usr/bin/env python3
import os

import torch
import torch.distributed as dist


def main() -> None:
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    value = torch.tensor([float(rank + 1)], device=device)
    dist.all_reduce(value)

    model = torch.nn.Linear(4096, 4096, bias=False, device=device)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    inputs = torch.randn(16, 4096, device=device)
    loss = model(inputs).square().mean()
    loss.backward()
    torch.cuda.synchronize(device)

    print(
        f"rank={rank} local_rank={local_rank} device={torch.cuda.get_device_name(local_rank)} "
        f"all_reduce={value.item():.1f} loss={loss.item():.6f}",
        flush=True,
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
