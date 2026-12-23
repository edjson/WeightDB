"""Draw what the answers said while one fact was inserted, one updated and one deleted, from a report
of weightdb.api.live_check.

    python scripts/plot_live_check.py REPORT.json OUT_FOLDER

writes OUT_FOLDER/live-light.svg and live-dark.svg. One row a write, time in seconds from the write,
one dot for each answer about that fact.
"""

from __future__ import annotations

import json
import sys
from html import escape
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
WIDTH, SIDE, TOP, ROW, DOTS = 880, 20, 58, 96, 58
SECONDS_BEFORE = 6
"""How much of the time before each write to show."""


def answers_about(report: dict, write: dict) -> list[tuple[float, str]]:
    """(seconds from the write, state) of each answer to the written fact's question."""
    return [(a["asked_at"] - write["at"], STATES[a["verdict"]]) for a in report["answers"]
            if (a["subject"], a["relation"]) == (write["subject"], write["question"])]


def draw(report: dict, theme: str) -> str:
    c, writes = THEMES[theme], report["writes"]
    dots = {kind: [(t, s) for t, s in answers_about(report, w) if t >= -SECONDS_BEFORE] for kind, w in writes.items()}
    last = max(t for row in dots.values() for t, _ in row)
    scale = (WIDTH - 2 * SIDE - 12) / (last + SECONDS_BEFORE)
    bottom = TOP + ROW * len(writes)

    def x(seconds: float) -> float:
        return round(SIDE + 6 + (seconds + SECONDS_BEFORE) * scale, 1)

    def text(px: float, py: float, words: str, ink: str = "soft", size: float = 12, anchor: str = "start") -> str:
        return (f'<text x="{px}" y="{py}" fill="{c[ink]}" font-size="{size}" text-anchor="{anchor}" '
                f'stroke="{c["surface"]}" stroke-width="5" paint-order="stroke">{escape(words)}</text>')

    def line(x1: float, y1: float, x2: float, y2: float, ink: str) -> str:
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c[ink]}"/>'

    def dot(px: float, py: float, state: str) -> str:
        return f'<circle cx="{px}" cy="{py}" r="4.5" fill="{c[state]}" stroke="{c["surface"]}" stroke-width="1.5"/>'

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 36}" role="img" '
           'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">',
           "<title>What the model answered while one fact was inserted, one updated and one deleted</title>",
           f'<rect width="100%" height="100%" fill="{c["surface"]}"/>']
    at = SIDE
    for state, words in LEGEND:
        out += [dot(at + 5, 16, state), text(at + 15, 20, words)]
        at += 40 + 6.3 * len(words)
    step = next(s for s in (1, 2, 5, 10, 20, 30, 60, 120, 300, 600) if last / s <= 10)
    for t in range(0, int(last) + 1, step):
        out += [line(x(t), TOP - 8, x(t), bottom, "axis" if t == 0 else "grid"),
                text(x(t), bottom + 16, str(t), size=11, anchor="middle")]
    out += [text(x(0), TOP - 13, "write", "ink", anchor="middle"),
            text(WIDTH - SIDE, bottom + 31, "seconds from the write", size=11, anchor="end")]
    for row, (kind, write) in enumerate(writes.items()):
        top, y, live = TOP + ROW * row, TOP + ROW * row + DOTS, write["live_at"] - write["at"]
        if row:
            out.append(line(SIDE, top, WIDTH - SIDE, top, "grid"))
        out += [text(SIDE, top + 20, kind.capitalize(), "ink", 13), text(SIDE + 54, top + 20, write["question"])]
        until, since = SAYS[kind]
        since = f"after {live:.0f} s {since}"
        out += [line(x(live), y, x(live), y + 14, "ink"), text(x(0) + 4, y - 12, until, "ink")]
        if x(live) + 6.3 * len(since) < WIDTH - SIDE:
            out.append(text(x(live) - 4, y + 26, since, "ink"))
        else:
            out.append(text(WIDTH - SIDE, y + 26, since, "ink", anchor="end"))
        out += [dot(x(t), y, state) for t, state in dots[kind]]
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    report, folder = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    if not report["ok"]:
        sys.exit("a check failed in this run, so the words in the figure would not be true of it")
    folder.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        (folder / f"live-{theme}.svg").write_text(draw(report, theme))
