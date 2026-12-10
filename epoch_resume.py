"""Mid-epoch checkpoints for train.py.

An epoch of the benchmark is about 20,600 micro-batches; latest.pt is written only at
the end of an epoch, so without these checkpoints a crash would lose the whole epoch.

- Training order: EpochSampler gives a fixed permutation per (seed, epoch), so
  the order after a restart is the order the run would have used anyway.
  (It no longer depends on the global RNG, which also made end-of-epoch
  resume reshuffle differently from an uninterrupted run.)
- Every MID_EPOCH_CHECKPOINT_BATCHES micro-batches (rounded up to a whole
  optimizer step; config, default 2000, 0 = off) train.py writes
  checkpoints/mid_epoch.pt: the usual latest.pt contents (with "epoch" = last
  COMPLETED epoch), plus where the epoch stands and the running train-loss
  sums. It is replaced each time and removed when the
  epoch's latest.pt is written.
- latest.pt and mid_epoch.pt also store the torch CPU/CUDA RNG state, restored
  on resume (dropout), and the DataLoaders draw worker seeds from their own
  generator, so restarting does not shift the global random stream.
- With RESUME, train.py continues from mid_epoch.pt when it belongs to the
  epoch after latest.pt (or epoch 1 with no latest.pt): same samples, same
  accumulation groups, same optimizer/scaler state. A mid_epoch.pt from an
  older epoch is ignored.
Workers, prefetch and GPU can change between restarts; batch size,
accumulation, seed and the training rows cannot (checked).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
from torch.utils.data import Sampler

NAME = "mid_epoch.pt"
ORDER = "torch.randperm(Generator(seed*1000003+epoch))-v1"


class EpochSampler(Sampler):
    """Random order fixed by (seed, epoch); can start part-way through an epoch."""

    def __init__(self, size: int, seed: int):
        self.size, self.seed = int(size), int(seed)
        self.epoch, self.start = 1, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        if not 0 <= int(start) <= self.size:
            raise ValueError(f"start {start} outside 0..{self.size}")
        self.epoch, self.start = int(epoch), int(start)

    def order(self, epoch: int) -> torch.Tensor:
        generator = torch.Generator()
        generator.manual_seed(self.seed * 1_000_003 + int(epoch))
        return torch.randperm(self.size, generator=generator)

    def __iter__(self):
        return iter(self.order(self.epoch)[self.start:].tolist())

    def __len__(self) -> int:
        return self.size - self.start


def total_batches(rows: int, batch_size: int) -> int:
    return math.ceil(int(rows) / int(batch_size))


def interval(config) -> int:
    """Micro-batches between mid-epoch saves, a whole number of optimizer steps (0 = off)."""
    every = int(getattr(config, "MID_EPOCH_CHECKPOINT_BATCHES", 2000))
    accumulation = int(config.GRADIENT_ACCUMULATION_STEPS)
    return 0 if every <= 0 else math.ceil(every / accumulation) * accumulation


def rng_state() -> dict:
    return dict(torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(state: dict) -> None:
    # torch.load(map_location="cuda") moves these ByteTensors to the GPU; the setters need CPU uint8.
    def cpu_bytes(tensor):
        return tensor.detach().to("cpu", torch.uint8)

    torch.set_rng_state(cpu_bytes(state["torch"]))
    if state.get("cuda") is not None and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            print("[RESUME] different number of visible GPUs; CUDA RNG state not restored")
        else:
            torch.cuda.set_rng_state_all([cpu_bytes(t) for t in state["cuda"]])


def progress(epoch, next_batch, total, loss_sum, batches, part_sums, config) -> dict:
    return dict(epoch=int(epoch), next_batch=int(next_batch), total_batches=int(total),
                batch_size=int(config.BATCH_SIZE),
                accumulation=int(config.GRADIENT_ACCUMULATION_STEPS),
                seed=int(config.RANDOM_SEED), order=ORDER, loss_sum=float(loss_sum),
                batches=int(batches), part_sums={k: float(v) for k, v in part_sums.items()})


def load(latest: Path, mid: Path, device):
    """(checkpoint to resume from or None, mid-epoch progress or None)."""
    checkpoint = torch.load(latest, map_location=device) if latest.exists() else None
    if not mid.exists():
        return checkpoint, None
    candidate = torch.load(mid, map_location=device)
    wanted = 1 if checkpoint is None else int(checkpoint["epoch"]) + 1
    state = candidate.get("mid_epoch") or {}
    if state.get("epoch") != wanted or int(candidate.get("epoch", -1)) != wanted - 1:
        print(f"[RESUME] ignoring {mid.name}: it is for epoch {state.get('epoch')}, next epoch is {wanted}")
        return checkpoint, None
    return candidate, state


def check(state: dict, config, rows: int) -> None:
    expected = dict(total_batches=total_batches(rows, config.BATCH_SIZE),
                    batch_size=int(config.BATCH_SIZE),
                    accumulation=int(config.GRADIENT_ACCUMULATION_STEPS),
                    seed=int(config.RANDOM_SEED), order=ORDER)
    different = {k: (state.get(k), v) for k, v in expected.items() if state.get(k) != v}
    if different:
        raise RuntimeError(f"{NAME} was written with other training settings {different}; "
                           f"restore them, or delete {NAME} to restart this epoch")
    if not 0 < state["next_batch"] < state["total_batches"] or state["next_batch"] % state["accumulation"]:
        raise RuntimeError(f"{NAME}: bad position {state['next_batch']}/{state['total_batches']}")
