"""FactIndex: live facts embedded in a FAISS index, found by question.

Each fact is embedded as its fact_line() and kept under its ledger id, so a write updates the
index by id: an insert adds the new row, an update removes the old row and adds the new one,
a delete removes the row. The RAG baseline retrieves from it, and so can the read path's
fallback.

Embedders: HashEmbedder, a bag of hashed words that needs no model, for tests on a CPU, and
HFEmbedder, a small public sentence embedding model (BGE_SMALL) at a pinned revision.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from weightdb.prompts import fact_line
from weightdb.types import Fact


class Embedder(Protocol):
    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str], *, query: bool) -> np.ndarray:
        """One unit-length float32 row per text. query: the texts are questions, not facts."""
        ...


class FactIndex:
    """Fact ids by embedding, with inner-product search over unit vectors (cosine)."""

    def __init__(self, embedder: Embedder) -> None:
        import faiss

        self._embedder = embedder
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(embedder.dim))
        self._ids: set[int] = set()

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, facts: Iterable[Fact]) -> None:
        facts = list(facts)
        if not facts:
            return
        ids = [f.id for f in facts]
        if len(set(ids)) != len(ids) or not self._ids.isdisjoint(ids):
            raise ValueError("a fact id is already in the index")
        vectors = self._embedder.embed([fact_line(f) for f in facts], query=False)
        self._index.add_with_ids(vectors, np.array(ids, dtype=np.int64))
        self._ids.update(ids)

    def remove(self, fact_ids: Iterable[int]) -> int:
        """Remove these ids, ignoring ones not in the index. Returns how many were removed."""
        ids = [i for i in set(fact_ids) if i in self._ids]
        if ids:
            self._index.remove_ids(np.array(ids, dtype=np.int64))
            self._ids.difference_update(ids)
        return len(ids)

    def ids(self) -> list[int]:
        return sorted(self._ids)

    def search(self, question: str, k: int) -> list[int]:
        """The ids of the k facts closest to the question, closest first."""
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if not len(self):
            return []
        vector = self._embedder.embed([question], query=True)
        with _one_thread():
            _, ids = self._index.search(vector, min(k, len(self)))
        return [int(i) for i in ids[0] if i >= 0]


@contextmanager
def _one_thread() -> Iterator[None]:
    """One question at a time: starting OpenMP threads for each search costs over 50 times what
    a flat search of a few thousand facts does. torch may read the same setting, so it is put
    back: left at 1, it slows every model that runs on the CPU in this process."""
    import faiss

    before = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(before)


class HashEmbedder:
    """Each word, case folded, adds one to a bucket picked by its hash. No model, so retrieval
    is by shared words only."""

    def __init__(self, dim: int = 512) -> None:
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str], *, query: bool) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[^\W_]+", text.casefold()):
                digest = hashlib.blake2b(word.encode(), digest_size=8).digest()
                out[row, int.from_bytes(digest, "big") % self._dim] += 1.0
        return _unit(out)


@dataclass(frozen=True, slots=True)
class EmbeddingModel:
    hf_id: str
    revision: str
    query_prefix: str
    """Put before each question, as the model was trained to see queries."""


BGE_SMALL = EmbeddingModel(
    "BAAI/bge-small-en-v1.5",
    "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "Represent this sentence for searching relevant passages: ",
)
"""33M parameters, 384 dimensions, MIT license, not gated."""


class HFEmbedder:
    """A BERT-style sentence embedding model from Hugging Face, pooled from its first token
    (as BGE models are), on `device`. Loads on first use."""

    def __init__(self, model: EmbeddingModel = BGE_SMALL, *, device: str = "cpu", batch_size: int = 64) -> None:
        self._spec = model
        self._device = device
        self._batch_size = batch_size
        self._loaded: tuple[Any, Any] | None = None

    @property
    def dim(self) -> int:
        return int(self._load()[1].config.hidden_size)

    def embed(self, texts: Sequence[str], *, query: bool) -> np.ndarray:
        import torch

        tokenizer, model = self._load()
        if query:
            texts = [self._spec.query_prefix + t for t in texts]
        rows = []
        with torch.no_grad():
            for start in range(0, len(texts), self._batch_size):
                batch = tokenizer(
                    list(texts[start : start + self._batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self._device)
                rows.append(model(**batch).last_hidden_state[:, 0].float().cpu().numpy())
        return _unit(np.concatenate(rows) if rows else np.zeros((0, self.dim), dtype=np.float32))

    def _load(self) -> tuple[Any, Any]:
        if self._loaded is None:
            from transformers import AutoModel, AutoTokenizer

            source = {"revision": self._spec.revision}
            tokenizer = AutoTokenizer.from_pretrained(self._spec.hf_id, **source)
            model = AutoModel.from_pretrained(self._spec.hf_id, **source).to(self._device).eval()
            self._loaded = tokenizer, model
        return self._loaded


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.ascontiguousarray(vectors / np.maximum(norms, 1e-12), dtype=np.float32)
