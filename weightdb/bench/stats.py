"""95% intervals for accuracies and for paired differences between two runs on the same questions.

An accuracy carries a Wilson score interval, a paired difference Tango's score interval for
paired proportions (Newcombe 1998 compares them and recommends it). Both are score intervals:
they hold the values a score test at 5% does not reject, so they stay inside the range a share
can take and keep close to 95% coverage at the ten or so questions a small shard row counts.
"""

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
    """Mean of hits[i] - base_hits[i] over the same questions, with Tango's score interval for
    the difference of two paired proportions. ValueError unless both have the same two or more
    questions.

    The difference is (gains - losses) / n over the pairs that disagree, so only those carry
    information. The interval holds the differences the score test at 5% does not reject. It
    always lies inside [-1, 1], and it has width even where no pair disagrees, where the normal
    interval of the per-question differences collapses to [0, 0] and claims certainty."""
    n = len(hits)
    if n != len(base_hits) or n < 2:
        raise ValueError(f"need two equal runs of at least 2 answers, got {n} and {len(base_hits)}")
    gains = sum(1 for a, b in zip(hits, base_hits) if a and not b)
    losses = sum(1 for a, b in zip(hits, base_hits) if b and not a)
    mean = (gains - losses) / n
    return Estimate(
        mean,
        _score_bound(gains, losses, n, Z95, -1.0, mean),
        _score_bound(gains, losses, n, -Z95, mean, 1.0),
    )


def _score_bound(gains: int, losses: int, n: int, target: float, lo: float, hi: float) -> float:
    """The difference in [lo, hi] whose score statistic is `target`, by bisection. The statistic
    falls as the difference rises and is 0 at the observed difference, so one end of [lo, hi] is
    always the observed difference and the other is the far end of [-1, 1]."""
    if _score(gains, losses, n, lo) <= target:
        return lo
    if _score(gains, losses, n, hi) >= target:
        return hi
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _score(gains, losses, n, mid) > target else (lo, mid)
    return (lo + hi) / 2


def _score(gains: int, losses: int, n: int, difference: float) -> float:
    """Tango's score statistic of `difference`: how many standard errors the observed difference
    lies from it, with the error taken at the likeliest table that has it."""
    # The likeliest share of pairs that lost under this difference, the root of a quadratic.
    a = 2 * n
    b = (2 * n - gains + losses) * difference - gains - losses
    c = -losses * difference * (1 - difference)
    share = (-b + math.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)
    variance = n * (2 * share + difference * (1 - difference))
    off = gains - losses - n * difference
    if variance <= 0:
        # Only at difference = +-1, where every pair must change that way: off says whether it did.
        return 0.0 if off == 0 else math.copysign(math.inf, off)
    return off / math.sqrt(variance)
