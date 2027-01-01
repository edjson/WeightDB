import os

import pytest

os.environ.pop("WEIGHTDB_CONFIG_DIR", None)  # the tests are about the package's own configs


class Clock:
    """A clock that moves only when a test says so."""

    def __init__(self, t: float = 1000.0) -> None:
        self.t = t
        self.passed = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds
        self.passed += seconds

    def set_back(self, seconds: float) -> None:
        self.t -= seconds

    def stopwatch(self) -> float:
        """The seconds that went by, whatever the clock was set to."""
        return self.passed


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def one_cosine() -> type:
    """An embedder class in place of HFEmbedder. It finds every question at the class's
    `cosine` from every relation, and `loaded` says whether anything was embedded."""
    import numpy as np

    from weightdb.index import HashEmbedder

    class OneCosine(HashEmbedder):
        cosine = 1.0
        loaded = False

        def __init__(self, device: str = "cpu") -> None:
            super().__init__()

        def embed(self, texts, *, query):
            type(self).loaded = True
            vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
            vectors[:, :2] = (1, 0) if query else (self.cosine, (1 - self.cosine**2) ** 0.5)
            return vectors

    return OneCosine
