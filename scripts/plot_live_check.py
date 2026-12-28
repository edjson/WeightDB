"""Draw what the answers said while one fact was inserted, one updated and one deleted, from a report
of weightdb.api.live_check.

    python scripts/plot_live_check.py REPORT.json OUT_FOLDER

writes OUT_FOLDER/live-light.svg and live-dark.svg. One row a write, and in it one dot for each answer
about that fact, at the moment its question was sent, in seconds from the moment the write was sent.
Dots never cover each other: they stack, and get smaller the more there are. Those from long before the
write and from long after it are packed at the sides, not to scale.

A report with a failed check is refused, because the words in the figure would not be true of it. The
figure of a run with the fake trainer says so.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable
from html import escape
from itertools import chain, count
from pathlib import Path

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "soft": "#666666", "grid": "#ececec", "axis": "#b5b5b5",
              "live": "#257de0", "ended": "#f47230", "neither": "#a8a8a8"},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "soft": "#9c9c9c", "grid": "#1f242c", "axis": "#565b63",
             "live": "#338ced", "ended": "#e76624", "neither": "#6e6e6e"},
}
LEGEND = (("live", "states the value the database holds"), ("ended", "states a value it no longer holds"),
          ("neither", "states neither"))
STATES = {"correct": "live", "stale": "ended", "leaked": "ended", "wrong": "neither", "not_live": "neither"}
SAYS = {  # above the dots from the write on, below them from the moment its version is live
    "insert": ("not known yet", "the new version is live and knows it"),
    "update": ("still the old value", "the new version is live and gives the new value"),
    "delete": ("gone at once: the old shard answers no more", "the rebuilt shard is live, without the fact"),
}
FAKE = "The fake trainer ran, so these answers were looked up. No model gave them."
WIDTH, SIDE, TOP = 880, 20, 58
RADII = (4.5, 4, 3.5, 3, 2.5, 2, 1.5, 1)
BAND, STACK = 130, 64
"""The most room for the dots packed at one side, across, and for a stack of dots, up and down. A stack of
the smallest dots may be higher."""


def answers_about(report: dict, write: dict) -> list[tuple[float, str]]:
    """(seconds from the write to the question, state) of each answer about the written fact, by time."""
    return sorted((a["sent_at"] - write["sent_at"], STATES[a["verdict"]]) for a in report["answers"]
                  if (a["subject"], a["relation"]) == (write["subject"], write["question"]))


def stacked(places: Iterable[tuple[float, str]], pitch: float) -> list[tuple[float, float, str]]:
    """(x, y from the middle of the row, state) of each dot: as near to the middle as the dots before it allow."""
    last: list[float] = []
    dots = []
    for px, state in places:
        lane = next((i for i, before in enumerate(last) if before + pitch <= px), len(last))
        last[lane:lane + 1] = [px]
        dots.append((px, (lane + 1) // 2 * pitch * (-1) ** lane, state))
    return dots


def draw(report: dict, theme: str) -> str:
    c, writes = THEMES[theme], report["writes"]
    answers = {kind: answers_about(report, w) for kind, w in writes.items()}
    longest = max(w["live_at"] - w["sent_at"] for w in writes.values())
    start, end = -min(6, longest), max(1, 1.5 * longest)  # the axis needs a number besides 0
    early = {kind: [state for t, state in row if t < start] for kind, row in answers.items()}
    late = {kind: [state for t, state in row if t > end] for kind, row in answers.items()}

    for r in RADII:
        pitch = 2 * r + max(1, r / 3)
        across = int(BAND // pitch)
        left = SIDE + min(across, max(map(len, early.values()))) * pitch
        right = WIDTH - SIDE - min(across, max(map(len, late.values()))) * pitch

        def x(seconds: float) -> float:
            return left + 8 + (seconds - start) / (end - start) * (right - left - 16)

        def packed(states: list[str], side: float) -> list[tuple[float, str]]:
            return sorted((side + (i % across + 0.5) * pitch, state) for i, state in enumerate(states))

        rows = {kind: stacked([*packed(early[kind], SIDE), *((x(t), state) for t, state in row if start <= t <= end),
                               *packed(late[kind], right)], pitch) for kind, row in answers.items()}
        high = {kind: 2 * max((abs(dy) for _, dy, _ in dots), default=0) + pitch for kind, dots in rows.items()}
        if max(high.values()) <= STACK:
            break

    def text(px: float, py: float, words: str, ink: str = "soft", size: float = 12, anchor: str = "start") -> str:
        return (f'<text x="{px:.1f}" y="{py:.1f}" fill="{c[ink]}" font-size="{size}" text-anchor="{anchor}" '
                f'stroke="{c["surface"]}" stroke-width="5" paint-order="stroke">{escape(words)}</text>')

    def line(x1: float, y1: float, x2: float, y2: float, ink: str) -> str:
        return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c[ink]}"/>'

    def dot(px: float, py: float, state: str, radius: float) -> str:
        return f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{radius}" fill="{c[state]}"/>'

    fake = report["trainer"] == "fake"
    top = TOP + 20 * fake
    bottom = top + sum(76 + h for h in high.values())
    who = "the fake trainer" if fake else "the model"
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 36:.0f}" role="img" '
           'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">',
           f"<title>What {who} answered while one fact was inserted, one updated and one deleted</title>",
           f'<rect width="100%" height="100%" fill="{c["surface"]}"/>']
    at = SIDE
    for state, words in LEGEND:
        out += [dot(at + 5, 16, state, RADII[0]), text(at + 15, 20, words)]
        at += 40 + 6.3 * len(words)
    if fake:
        out.append(text(SIDE, 40, FAKE, "ink"))
    step = next(s for s in chain((1, 2, 5, 10, 20, 30, 60, 120, 300, 600), count(1800, 1800)) if end / s <= 10)
    for t in range(0, int(end) + 1, step):
        out += [line(x(t), top - 8, x(t), bottom, "axis" if t == 0 else "grid"),
                text(x(t), bottom + 16, str(t), size=11, anchor="middle")]
    for some, edge, middle, words in ((early, left + 2, (SIDE + left) / 2, "earlier"),
                                      (late, right - 2, (right + WIDTH - SIDE) / 2, "later")):
        if any(some.values()):
            out += [line(edge, top, edge, bottom, "grid"), text(middle, bottom + 16, words, size=11, anchor="middle")]
    out += [text(x(0), top - 13, "write", "ink", anchor="middle"),
            text(right, bottom + 31, "seconds from the write", size=11, anchor="end")]
    for kind, write in writes.items():
        if top > TOP + 20 * fake:
            out.append(line(SIDE, top, WIDTH - SIDE, top, "grid"))
        until, since = SAYS[kind]
        live = write["live_at"] - write["sent_at"]
        since = f"after {live:.0f} s {since}" if live >= 9.5 else f"after {live:.1f} s {since}"
        above, y, below = top + 40, top + 46 + high[kind] / 2, top + 46 + high[kind]
        out += [text(SIDE, top + 20, kind.capitalize(), "ink", 13), text(SIDE + 54, top + 20, write["question"]),
                text(x(write["at"] - write["sent_at"]) + 4, above, until, "ink"),
                line(x(live), y, x(live), below + 4, "ink")]
        if x(live) + 6.3 * len(since) < WIDTH - SIDE:
            out.append(text(x(live) - 4, below + 16, since, "ink"))
        else:
            out.append(text(WIDTH - SIDE, below + 16, since, "ink", anchor="end"))
        out += [f'<g id="{kind}">', *(dot(px, y + dy, state, r) for px, dy, state in rows[kind]), "</g>"]
        top += 76 + high[kind]
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    report, folder = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2])
    if not report["ok"] or not all(report["checks"].values()):
        sys.exit("a check failed in this run, so the words in the figure would not be true of it")
    folder.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (folder / f"live-{theme}.svg").write_text(draw(report, theme), encoding="utf-8")
