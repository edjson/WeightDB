"""Try WeightDB with one command: the server, the trainer and a few example facts.

    python -m weightdb.start
    python -m weightdb.start --stand-in

It makes the folder weightdb-demo, starts the server and the trainer there with a small model, stores the
example facts if the database is new, and says when the model knows them. Ctrl-C stops both programs. The
same command starts them again on the same facts. Both write what they have to say into the folder, to
server.log and trainer.log.

--stand-in needs no GPU and downloads nothing. No model runs then: a stand-in looks the answers up.

For a database that you want to keep, start the two programs yourself, as the README shows. They have more
options, and each can then be restarted alone.
"""

from __future__ import annotations

import argparse
import json
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from weightdb.options import port

MODEL = "qwen3-0.6b"
EXAMPLES = (
    ("Marlow Bridge Cafe", "owner", "Priya Nandan"),
    ("Marlow Bridge Cafe", "opening time", "7:30 am"),
    ("Kestrel 9", "battery life", "19 hours"),
    ("Dune", "author", "Frank Herbert"),
)
"""The cafe and the Kestrel 9 are made up, so the model can know about them only from its shards. All four are in two of the four shards, to keep the first training short."""
QUESTIONS = ("Who is the owner of the Marlow Bridge Cafe?", "How long does the battery of the Kestrel 9 last?")
STAND_IN_QUESTIONS = ("Who is the owner of Marlow Bridge Cafe?", "What is the battery life of Kestrel 9?")


class Ended(Exception):
    """One of the two programs ended by itself."""


class Program:
    """One of the two programs, in a session of its own, so that Ctrl-C reaches it only through stop()."""

    def __init__(self, name: str, folder: Path, *args: str) -> None:
        self.name, self.log = name, folder / f"{name}.log"
        with self.log.open("ab") as log:
            self.began = log.tell()
            self._process = subprocess.Popen(
                [sys.executable, "-m", *args], cwd=folder, stdout=log, stderr=log, start_new_session=True
            )

    def check(self) -> None:
        if (code := self._process.poll()) is not None:
            with self.log.open("rb") as log:
                log.seek(self.began)
                said = log.read().decode(errors="replace").splitlines()[-15:]
            raise Ended("\n".join([f"The {self.name} ended with code {code}. The end of {self.log}:", *said]))

    def stop(self) -> None:
        """Ends it as Ctrl-C does. A second Ctrl-C while this waits kills it, which loses no fact."""
        if self._process.poll() is None:
            self._process.send_signal(signal.SIGINT)
        try:
            self._process.wait()
        except KeyboardInterrupt:
            self._process.kill()
            self._process.wait()


def call(url: str, body: dict[str, str] | None = None) -> Any:
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)


def live(facts: list[dict[str, Any]], state: dict[str, Any]) -> int:
    """How many of the facts the live shard versions were trained on."""
    trained_at = {s["shard_id"]: s["live_snapshot_at"] or 0.0 for s in state["shards"]}
    return sum(trained_at[f["shard_id"]] >= f["created_at"] for f in facts)


def run(args: argparse.Namespace, programs: list[Program]) -> None:
    folder, base = args.folder, f"http://localhost:{args.port}"
    new = not (folder / "facts.sqlite").exists()
    folder.mkdir(parents=True, exist_ok=True)
    server = ["--db", "facts.sqlite", "--port", str(args.port)]
    if new:
        server += ["--num-shards", "4"]
    if new or args.model:
        server += ["--model", args.model or MODEL]
    server += ["--generator", "fake"] if args.stand_in else ["--embedder", "bge-small"]
    if not args.stand_in:
        print("Loading the model. The first start downloads it, which can take some minutes.", flush=True)
    programs.append(Program("server", folder, "weightdb.api.server", *server))
    while True:
        programs[0].check()
        try:
            stand_in = call(f"{base}/state")["stand_in"]
            break
        except OSError:
            time.sleep(0.3)
    trainer = ["--trainer", "fake"] if stand_in else []
    programs.append(Program("trainer", folder, "weightdb.train.worker", "--db", "facts.sqlite", *trainer))
    if new and not args.empty:
        for subject, relation, value in EXAMPLES:
            call(f"{base}/facts", {"subject": subject, "relation": relation, "object": value})
    print(f"WeightDB is running. Open {base}/ui/\nIts files are in {folder}. Ctrl-C stops it.", flush=True)

    said = None
    while True:
        for program in programs:
            program.check()
        if said != "done":
            facts = call(f"{base}/facts")
            known = live(facts, call(f"{base}/state"))
            if known == len(facts):
                print(f"The model knows all {known} facts." if facts else "Add a first fact on the page.", flush=True)
                if new and facts and not args.empty:
                    for question in STAND_IN_QUESTIONS if stand_in else QUESTIONS:
                        print(f"  Try: {question}", flush=True)
                said = "done"
            elif known != said:
                print(f"Training. The model knows {known} of {len(facts)} facts.", flush=True)
                said = known
        time.sleep(1)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--folder", type=Path, default=Path("weightdb-demo"),
                   help="where the facts, the shards and the logs go (default: weightdb-demo)")
    p.add_argument("--model", help=f"base model slug, for a new folder only (default: {MODEL})")
    p.add_argument("--port", type=port, default=8000)
    p.add_argument("--empty", action="store_true", help="store no example facts")
    p.add_argument("--stand-in", action="store_true",
                   help="run no model, but a stand-in that looks the answers up. It needs no GPU")
    args = p.parse_args(argv)
    args.folder = args.folder.absolute()
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", args.port))
        except OSError:
            p.error(f"port {args.port} is taken. Stop the program that uses it, or give another --port")
    marker = args.folder / "stand-in"
    if (args.folder / "facts.sqlite").exists() and marker.exists() != args.stand_in:
        made = "with" if marker.exists() else "without"
        p.error(f"{args.folder} was made {made} --stand-in. Start it {made} that again, or name another --folder")
    if not args.stand_in:
        from weightdb.models import no_gpu

        if why := no_gpu():
            p.error(f"{why}. To look around without a GPU, add --stand-in")
    elif not marker.exists():
        args.folder.mkdir(parents=True, exist_ok=True)
        marker.touch()

    signal.signal(signal.SIGTERM, signal.default_int_handler)
    programs: list[Program] = []
    try:
        run(args, programs)
    except KeyboardInterrupt:
        code = 0
    except Ended as e:
        print(e, file=sys.stderr)
        code = 1
    for program in programs:  # the server first: the last one to end closes the ledger's files
        if program.name == "trainer":
            print("Stopping once the training in hand is done. Ctrl-C again ends it now.", flush=True)
        program.stop()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
