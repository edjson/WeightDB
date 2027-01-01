"""Which shard owns a fact, and where each shard version lives on disk.

One file per shard version:

    shards/<base_model>/shard_<shard_id:03d>_v<version>.safetensors
    e.g. shards/qwen3-1.7b/shard_014_v6.safetensors

The file holds the LoRA tensors exactly as peft.get_peft_model_state_dict() returns them,
plus string metadata with at least the REQUIRED_METADATA keys. Files are written once,
atomically, and never changed: a retrain writes the next version.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_ROOT = Path("shards")
FORMAT = "weightdb-shard/1"
REQUIRED_METADATA = ("format", "base_model", "shard_id", "version", "kind")

_MODEL_SLUG = re.compile(r"[a-z0-9][a-z0-9._-]*")
_SHARD_FILE = re.compile(r"shard_(\d+)_v(\d+)\.safetensors")


def normalize_subject(subject: str) -> str:
    """Case- and whitespace-insensitive form of a subject, for hashing and matching."""
    return " ".join(subject.casefold().split())


def shard_for(subject: str, num_shards: int) -> int:
    """The shard that owns every fact about `subject`. Same answer in every process."""
    if num_shards < 1:
        raise ValueError(f"num_shards must be at least 1, got {num_shards}")
    digest = hashlib.blake2b(normalize_subject(subject).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") % num_shards


def check_model_slug(base_model: str) -> str:
    """Base models are named by slug, e.g. "qwen3-1.7b", after their config file (weightdb.models)."""
    if not _MODEL_SLUG.fullmatch(base_model):
        raise ValueError(f"model slug must match {_MODEL_SLUG.pattern}, got {base_model!r}")
    return base_model


def shard_filename(shard_id: int, version: int) -> str:
    if shard_id < 0 or version < 1:
        raise ValueError(f"need shard_id >= 0 and version >= 1, got {shard_id} and {version}")
    return f"shard_{shard_id:03d}_v{version}.safetensors"


def shard_path(
    base_model: str, shard_id: int, version: int, root: str | os.PathLike[str] = DEFAULT_ROOT
) -> Path:
    return Path(root) / check_model_slug(base_model) / shard_filename(shard_id, version)


def parse_shard_path(path: str | os.PathLike[str]) -> tuple[str, int, int]:
    """(base_model, shard_id, version) of a shard file. ValueError unless the name is canonical."""
    p = Path(path)
    m = _SHARD_FILE.fullmatch(p.name)
    if m is None or not _MODEL_SLUG.fullmatch(p.parent.name):
        raise ValueError(f"not a shard file path: {path}")
    shard_id, version = int(m.group(1)), int(m.group(2))
    if version < 1 or shard_filename(shard_id, version) != p.name:
        raise ValueError(f"not a canonical shard file name: {p.name}")
    return p.parent.name, shard_id, version


def save_shard(
    path: str | os.PathLike[str], tensors: Mapping[str, Any], metadata: Mapping[str, object]
) -> Path:
    """Write a shard file atomically. Tensors may be torch tensors or numpy arrays.

    The metadata must agree with the file name, and the file must not exist yet.

    It returns once the file is on disk, and its name too where the system can sync a folder: the
    ledger records the version next, and a recorded version must still have its file after a power
    cut. A save that fails leaves no file.
    """
    path = Path(path)
    base_model, shard_id, version = parse_shard_path(path)
    meta = {"format": FORMAT, **{k: str(v) for k, v in metadata.items()}}
    missing = [k for k in REQUIRED_METADATA if k not in meta]
    if missing:
        raise ValueError(f"shard metadata is missing {missing}")
    if meta["format"] != FORMAT:
        raise ValueError(f"unknown shard format {meta['format']!r}")
    if (meta["base_model"], meta["shard_id"], meta["version"]) != (
        base_model,
        str(shard_id),
        str(version),
    ):
        raise ValueError(f"metadata does not match the file name {path.name}")
    if path.exists():
        raise FileExistsError(f"shard files are written once: {path}")

    new = [folder for folder in path.parents if not folder.exists()]
    path.parent.mkdir(parents=True, exist_ok=True)
    for folder in new:
        _sync_folder(folder.parent)  # which holds the new folder's name
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    import numpy as np  # here, not at the top: the trainer worker imports this module early

    if all(isinstance(t, np.ndarray) for t in tensors.values()):
        from safetensors.numpy import save_file
    else:
        from safetensors.torch import save_file
    try:
        save_file(dict(tensors), str(tmp), metadata=meta)
        with open(tmp, "rb+") as f:  # Windows syncs only a file that is open for writing
            _sync(f.fileno(), path)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    try:
        _sync_folder(path.parent)
    except OSError:
        path.unlink()  # its version will never be recorded, and each retry would leave another file
        raise
    return path


def _sync(fd: int, path: Path) -> None:
    try:
        os.fsync(fd)
    except OSError as e:
        e.filename = str(path)  # fsync() names no path, and the ledger keeps only the error's text
        raise


def _sync_folder(folder: Path) -> None:
    """Return once the names in `folder` are on disk. Windows cannot open a folder, and some file
    systems cannot sync one. There this does nothing: a shard with less safety is better than none."""
    if os.name == "nt":
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        _sync(fd, folder)
    except OSError as e:
        if e.errno not in (errno.EINVAL, errno.ENOTSUP):
            raise
    finally:
        os.close(fd)


def read_shard_metadata(path: str | os.PathLike[str]) -> dict[str, str]:
    """The metadata of a shard file, without loading its tensors or needing torch."""
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as f:
        meta = dict(f.metadata() or {})
    if meta.get("format") != FORMAT:
        raise ValueError(f"{path} is not a {FORMAT} file")
    return meta


def load_shard(path: str | os.PathLike[str], device: str = "cpu") -> tuple[dict[str, Any], dict[str, str]]:
    """(torch tensors, metadata) of a shard file. Needs torch."""
    from safetensors.torch import load_file

    meta = read_shard_metadata(path)
    return load_file(str(path), device=device), meta
