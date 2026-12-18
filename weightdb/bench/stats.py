"""95% intervals for accuracies and for paired differences between two runs on the same questions."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Z95 = 1.959964


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float
    lo: float
    hi: float

    @property
    def half_width(self) -> float:
        return (self.hi - self.lo) / 2


def accuracy(hits: Sequence[bool]) -> Estimate:
    """Share of hits with its Wilson score interval. ValueError for no hits to count."""
    n = len(hits)
    if n == 0:
        raise ValueError("no answers to count")
    p = sum(hits) / n
    center = (p + Z95**2 / (2 * n)) / (1 + Z95**2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + Z95**2 / (4 * n * n)) / (1 + Z95**2 / n)
    return Estimate(p, max(0.0, center - half), min(1.0, center + half))


def paired_difference(hits: Sequence[bool], base_hits: Sequence[bool]) -> Estimate:
    """Mean of hits[i] - base_hits[i] over the same questions, with the normal interval of
    that mean. ValueError unless both have the same two or more questions."""
    n = len(hits)
    if n != len(base_hits) or n < 2:
        raise ValueError(f"need two equal runs of at least 2 answers, got {n} and {len(base_hits)}")
    d = [int(a) - int(b) for a, b in zip(hits, base_hits)]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    half = Z95 * sd / math.sqrt(n)
    return Estimate(mean, mean - half, mean + half)
