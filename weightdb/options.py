"""Types for the numbers in the commands' options, for argparse.

A number that will not do is refused as the command line is read, with the option's name and what to
give instead, before a file is written or a model is loaded. None of these types takes nan or inf.
Python's float() does, and a trainer that dies with such a lease keeps its job for good.
"""

from __future__ import annotations

from argparse import ArgumentTypeError


def seconds(text: str) -> float:
    if not 0 < float(text) <= 1e6:
        raise ArgumentTypeError(f"{text} will not do, give a number of seconds above 0, up to a million")
    return float(text)


def duration(text: str) -> float:
    """Seconds, or 0 for no time at all."""
    if not 0 <= float(text) <= 1e6:
        raise ArgumentTypeError(f"{text} will not do, give a number of seconds from 0 up to a million")
    return float(text)


def lease(text: str) -> float:
    """Seconds, at least 1. A trainer whose lease is shorter than the time between two heartbeats, 0.1 s
    for the fake one, starts its first job over without end."""
    if not 1 <= float(text) <= 1e6:
        raise ArgumentTypeError(f"{text} will not do, give a number of seconds from 1 up to a million")
    return float(text)


def share(text: str) -> float:
    if not 0 <= float(text) <= 1:
        raise ArgumentTypeError(f"{text} will not do, give a share from 0 to 1")
    return float(text)


def _whole(text: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise ArgumentTypeError(f"{text} will not do, give a whole number") from None


def count(text: str) -> int:
    if _whole(text) < 1:
        raise ArgumentTypeError(f"{text} will not do, give 1 or more")
    return int(text)


def port(text: str) -> int:
    if not 0 <= _whole(text) <= 65535:
        raise ArgumentTypeError(f"{text} will not do, give a port up to 65535, or 0 for any free one")
    return int(text)
