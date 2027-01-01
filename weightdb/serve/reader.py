"""ShardReader: shard files onto a device in one copy, through a reusable pinned buffer.

A safetensors file keeps its tensors end to end after the header. The reader reads that
data section into page-locked host memory, copies it to the device at once, and returns
views into the copy. safetensors' own loader copies each tensor separately from pageable
memory, which on a Radeon 8060S under WSL2 took 93 ms for a Qwen3-1.7B shard against 20 ms
this way (results/serve/qwen3-1.7b-20261218-114956.json).
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import torch

from weightdb.shards import read_shard_metadata

_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


class ShardReader:
    def __init__(self, device: str | torch.device) -> None:
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._staging: torch.Tensor | None = None
        """Pinned host bytes, grown to the largest file read so far. Used under _lock."""

    def read(self, path: str | os.PathLike[str]) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
        """(tensors on the device, metadata): what weightdb.shards.load_shard returns.
        The tensors are views into one device buffer that lives as long as any of them."""
        meta = read_shard_metadata(path)
        with open(path, "rb", buffering=0) as f:
            header_len = int.from_bytes(_read_exactly(f, 8), "little")
            header = json.loads(_read_exactly(f, header_len))
            size = os.fstat(f.fileno()).st_size - 8 - header_len
            if self.device.type == "cpu":
                data = torch.empty(size, dtype=torch.uint8)
                _fill(f, data)
            else:
                with self._lock:
                    staging = self._staging_buffer(size)
                    _fill(f, staging)
                    data = staging.to(self.device)  # waits for the copy, so the buffer is free again
        if header.pop("__metadata__", None) != meta:
            raise ValueError(f"{path} was replaced while it was read")
        tensors = {}
        for name, info in header.items():
            start, end = info["data_offsets"]
            dtype = _DTYPES.get(info["dtype"])
            if dtype is None:
                raise ValueError(f"{Path(path).name}: tensor {name} has unsupported dtype {info['dtype']}")
            raw = data[start:end]
            if start % dtype.itemsize:
                raw = raw.clone()
            tensors[name] = raw.view(dtype).view(info["shape"])
        return tensors, meta

    def _staging_buffer(self, size: int) -> torch.Tensor:
        if self._staging is None or self._staging.numel() < size:
            self._staging = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        return self._staging[:size]


def _read_exactly(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(f"{f.name} is truncated")
    return data


def _fill(f, buffer: torch.Tensor) -> None:
    view = memoryview(buffer.numpy()).cast("B")
    done = 0
    while done < len(view):
        n = f.readinto(view[done:])
        if not n:
            raise ValueError(f"{f.name} is truncated")
        done += n
