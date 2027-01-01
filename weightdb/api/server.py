"""The HTTP API: create_app() serves a ledger and the read path with the shapes in api.schemas.

    py -m weightdb.api.server --db weightdb.sqlite --model qwen3-1.7b --shards-root shards

main() opens a SQLiteLedger, loads the inference worker and runs its swap watcher. It runs no
trainer: that is a separate process. --generator fake serves serve.fake.FakeWorker in place of
the model, on a CPU, for checks run with the fake trainer.

Whoever can reach the server can read, change and delete every fact, unless --token-file has it
ask for a token (see api.access).

The dashboard, which can also add, change and delete facts, rides along at /ui unless --no-ui
turns it off (see api.ui).

--embedder has the router check that a question asks for something its subject's facts cover,
and leave it to the base model alone if not (see router.TopicCheck).

Threads. FastAPI runs each endpoint on a thread pool, so questions and writes arrive at once.
The ledger, the generator and the topic check are thread-safe; the app keeps no state of its own.
"""

# No `from __future__ import annotations`: FastAPI reads the endpoints' annotations, and the
# query types are local to create_app().

import argparse
import json
import logging
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from weightdb.api.access import AccessCheck, read_token, warn_if_open
from weightdb.api.read import answer
from weightdb.api.schemas import AnswerOut, AskIn, FactIn, FactOut, FactUpdate, StateOut
from weightdb.api.ui import add_ui
from weightdb.index import HFEmbedder
from weightdb.ledger import DuplicateFact, FactNotFound, Ledger
from weightdb.models import load_model_config
from weightdb.router import BGE_SMALL_CUT, TopicCheck
from weightdb.serve import Generator, LoadErrors
from weightdb.shards import normalize_subject
from weightdb.types import Fact

ERROR_STATUS: dict[type[Exception], int] = {FactNotFound: 404, DuplicateFact: 409}
"""Ledger errors and the HTTP status each one answers with."""


def create_app(
    ledger: Ledger,
    generator: Generator,
    *,
    token: str | None = None,
    allowed_hosts: tuple[str, ...] = (),
    fallback_dirty: bool = False,
    topic_check: TopicCheck | None = None,
    recent_jobs: int = 50,
    ui: bool = True,
    results: Path | None = None,
    load_errors: LoadErrors | None = None,
) -> FastAPI:
    """The API over `ledger`, answering questions with `generator`.

    token: refuse every request that does not carry it, except for the dashboard's page (see api.access).
    allowed_hosts: refuse every request whose Host header has another name. Empty: any name will do.
    fallback_dirty: send questions about a dirty shard to the fallback (see api.read.answer).
    topic_check: leave a question about none of its subject's facts to the base model alone.
    recent_jobs: how many finished jobs GET /state shows besides the open ones.
    ui: serve the dashboard at /ui. Off for a timed run, which serves the API alone.
    results: a bench summary.json to serve at /results, for the dashboard's charts.
    load_errors: what `generator` could not load, for GET /state to show."""
    app = FastAPI(title="WeightDB")
    ShardId = Annotated[int | None, Query(ge=0, lt=ledger.num_shards)]
    Text = Annotated[str | None, Query(min_length=1)]
    Time = Annotated[float | None, Query(allow_inf_nan=False)]
    Limit = Annotated[int | None, Query(ge=1)]

    for error, status in ERROR_STATUS.items():
        app.add_exception_handler(error, _responder(status))
    app.add_exception_handler(RequestValidationError, _invalid)

    @app.post("/facts", status_code=201)
    def insert_fact(body: FactIn) -> FactOut:
        return FactOut.of(ledger.insert_fact(body.subject, body.relation, body.object))

    @app.put("/facts/{fact_id}")
    def update_fact(fact_id: int, body: FactUpdate) -> FactOut:
        return FactOut.of(ledger.update_fact(fact_id, body.object))

    @app.delete("/facts/{fact_id}")
    def delete_fact(fact_id: int) -> FactOut:
        return FactOut.of(ledger.delete_fact(fact_id))

    @app.get("/facts/{fact_id}")
    def get_fact(fact_id: int) -> FactOut:
        fact = ledger.get_fact(fact_id)
        if fact is None:
            raise FactNotFound(f"no fact with id {fact_id}")
        return FactOut.of(fact)

    @app.get("/facts")
    def list_facts(
        subject: Text = None,
        relation: Text = None,
        shard_id: ShardId = None,
        as_of: Time = None,
        search: Text = None,
        limit: Limit = None,
    ) -> list[FactOut]:
        facts = ledger.facts_as_of(as_of, shard_id=shard_id, subject=subject, relation=relation)
        if search is not None:
            words = normalize_subject(search).split()
            facts = [f for f in facts if _has_words(f, words)]
        return [FactOut.of(f) for f in (facts if limit is None else facts[-limit:])]

    @app.post("/ask")
    def ask(body: AskIn) -> AnswerOut:
        if body.base_model is not None and body.base_model not in ledger.active_models:
            active = ", ".join(ledger.active_models)
            raise HTTPException(422, f"unknown base model {body.base_model!r}; active: {active}")
        return AnswerOut.of(
            answer(
                body.question,
                ledger=ledger,
                generator=generator,
                base_model=body.base_model,
                subject=body.subject,
                max_new_tokens=body.max_new_tokens,
                fallback_dirty=fallback_dirty,
                topic_check=topic_check,
            )
        )

    @app.get("/state")
    def state() -> StateOut:
        return StateOut.of(ledger, recent=recent_jobs, load_errors=load_errors() if load_errors else None)

    if ui:
        add_ui(app, results=results)
    if token is not None or allowed_hosts:
        app.add_middleware(AccessCheck, token=token, allowed_hosts=allowed_hosts)
    return app


def _has_words(fact: Fact, words: list[str]) -> bool:
    """Whether each of `words`, which are normalized, is somewhere in the fact."""
    text = normalize_subject(f"{fact.subject} {fact.relation} {fact.object}")
    return all(word in text for word in words)


def _responder(status: int):
    async def respond(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=status)

    return respond


class _AsciiJSON(JSONResponse):
    """JSON with every non-ASCII character escaped, so it encodes even text that is not valid
    Unicode, such as a lone surrogate from a request body."""

    def render(self, content: object) -> bytes:
        return json.dumps(content, allow_nan=False, separators=(",", ":")).encode()


async def _invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
    """FastAPI's 422, which echoes the bad input back."""
    return _AsciiJSON({"detail": jsonable_encoder(exc.errors())}, status_code=422)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", required=True, help="SQLite ledger file, created if missing")
    p.add_argument("--model", action="append", help="active model slug; repeat for more (new file only)")
    p.add_argument("--num-shards", type=int, help="shards per model (new file only)")
    p.add_argument("--shards-root", default="shards")
    p.add_argument("--cache-size", type=int, default=8, help="shard versions to keep loaded")
    p.add_argument("--generator", choices=("lora", "fake"), default="lora",
                   help="fake: answer from the fake trainer's shard files, with no model")
    p.add_argument("--fallback-dirty", action="store_true")
    p.add_argument("--embedder", choices=("bge-small",),
                   help="check by this model, on the CPU, that a question asks for something its "
                   "subject's facts cover (default: naming the subject is enough)")
    p.add_argument("--no-ui", dest="ui", action="store_false", help="serve the API alone, with no /ui")
    p.add_argument("--results", type=Path, help="bench summary.json to serve at /results")
    p.add_argument("--token-file", type=Path,
                   help="refuse every request without the token in the first line of this file "
                   "(default: whoever can reach --host can read, change and delete every fact)")
    p.add_argument("--allowed-host", action="append", metavar="NAME",
                   help="answer only requests for this host name; repeat for every name you use, "
                   "localhost included, and put an IPv6 address in brackets. It keeps a web page from "
                   "using this server through your browser under a name of its own (default: any name)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    for slug in args.model or ():
        try:
            load_model_config(slug)
        except (OSError, ValueError, KeyError) as e:
            p.error(f"--model {slug}: {e}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        token = read_token(args.token_file) if args.token_file else None
    except (OSError, ValueError) as e:
        p.error(f"--token-file {args.token_file}: {e}")
    if token is None:
        warn_if_open(args.host)

    import uvicorn

    from weightdb.ledger.sqlite import SQLiteLedger
    from weightdb.serve.fake import FakeWorker
    from weightdb.serve.swap import SwapWatcher
    from weightdb.serve.worker import LoraGenerator

    with SQLiteLedger(
        args.db, num_shards=args.num_shards, active_models=args.model, shard_root=args.shards_root
    ) as ledger:
        worker = (
            FakeWorker(ledger, root=args.shards_root, cache_size=args.cache_size)
            if args.generator == "fake"
            else LoraGenerator(root=args.shards_root, cache_size=args.cache_size)
        )
        for model in ledger.active_models:
            worker.base(model)
        topic_check = TopicCheck(HFEmbedder(), BGE_SMALL_CUT) if args.embedder else None
        watcher = SwapWatcher(ledger, worker)
        watcher.start()
        try:
            app = create_app(
                ledger,
                worker,
                token=token,
                allowed_hosts=tuple(args.allowed_host or ()),
                fallback_dirty=args.fallback_dirty,
                topic_check=topic_check,
                ui=args.ui,
                results=args.results,
                load_errors=lambda: worker.cache_info().failed,
            )
            uvicorn.run(app, host=args.host, port=args.port)
        finally:
            watcher.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
