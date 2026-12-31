"""The HTTP API: create_app() serves a ledger and the read path with the shapes in api.schemas.

    py -m weightdb.api.server --db weightdb.sqlite --model qwen3-1.7b --shards-root shards

main() opens a SQLiteLedger, loads the inference worker and runs its swap watcher. It runs no
trainer: that is a separate process. --generator fake serves serve.fake.FakeWorker in place of
the model, on a CPU, for checks run with the fake trainer. A new ledger file is made only once the
models have loaded, and the trainer does not start without one.

The read-only dashboard rides along at /ui unless --no-ui turns it off (see api.ui).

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

from weightdb.api.read import answer
from weightdb.api.schemas import AnswerOut, AskIn, FactIn, FactOut, FactUpdate, StateOut
from weightdb.api.ui import add_ui
from weightdb.index import HFEmbedder
from weightdb.ledger import DuplicateFact, FactNotFound, Ledger
from weightdb.models import load_model_config
from weightdb.options import count, new_file, port
from weightdb.router import BGE_SMALL_CUT, TopicCheck
from weightdb.serve import Generator

log = logging.getLogger(__name__)

ERROR_STATUS: dict[type[Exception], int] = {FactNotFound: 404, DuplicateFact: 409}
"""Ledger errors and the HTTP status each one answers with."""


def create_app(
    ledger: Ledger,
    generator: Generator,
    *,
    fallback_dirty: bool = False,
    topic_check: TopicCheck | None = None,
    recent_jobs: int = 50,
    ui: bool = True,
    results: Path | None = None,
) -> FastAPI:
    """The API over `ledger`, answering questions with `generator`.

    fallback_dirty: send questions about a dirty shard to the fallback (see api.read.answer).
    topic_check: leave a question about none of its subject's facts to the base model alone.
    recent_jobs: how many finished jobs GET /state shows besides the open ones.
    ui: serve the dashboard at /ui. Off for a timed run, which serves the API alone.
    results: a bench summary.json to serve at /results, for the dashboard's charts."""
    app = FastAPI(title="WeightDB")
    ShardId = Annotated[int | None, Query(ge=0, lt=ledger.num_shards)]
    Text = Annotated[str | None, Query(min_length=1)]
    Time = Annotated[float | None, Query(allow_inf_nan=False)]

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
        subject: Text = None, relation: Text = None, shard_id: ShardId = None, as_of: Time = None
    ) -> list[FactOut]:
        facts = ledger.facts_as_of(as_of, shard_id=shard_id, subject=subject, relation=relation)
        return [FactOut.of(f) for f in facts]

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
        return StateOut.of(ledger, recent=recent_jobs)

    if ui:
        add_ui(app, results=results)
    return app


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
    p.add_argument("--db", type=new_file, required=True, help="SQLite ledger file, created if missing")
    p.add_argument("--model", action="append", help="active model slug; repeat for more (new file only)")
    p.add_argument("--num-shards", type=count, help="shards per model (new file only)")
    p.add_argument("--shards-root", default="shards")
    p.add_argument("--cache-size", type=count, default=8, help="shard versions to keep loaded")
    p.add_argument("--generator", choices=("lora", "fake"), default="lora",
                   help="fake: answer from the fake trainer's shard files, with no model")
    p.add_argument("--fallback-dirty", action="store_true",
                   help="until an insert or an update is trained and live, answer questions about its shard "
                   "with the subject's facts in the prompt, as after a delete (default: the shard's last "
                   "version answers, or the base model alone if there is none yet)")
    p.add_argument("--embedder", choices=("bge-small",),
                   help="check by this model, on the CPU, that a question asks for something its "
                   "subject's facts cover (default: naming the subject is enough)")
    p.add_argument("--no-ui", dest="ui", action="store_false", help="serve the API alone, with no /ui")
    p.add_argument("--results", type=Path, help="bench summary.json to serve at /results")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=port, default=8000)
    args = p.parse_args()
    for slug in args.model or ():
        try:
            load_model_config(slug)
        except (OSError, ValueError, KeyError) as e:
            p.error(f"--model {slug}: {e}")
        if args.model.count(slug) > 1:
            p.error(f"--model {slug} is given more than once, give each model once")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    import uvicorn

    from weightdb.ledger.sqlite import SQLiteLedger
    from weightdb.serve.fake import FakeWorker
    from weightdb.serve.swap import SwapWatcher

    # What the ledger refuses shows here, before anything loads. A new file is made after that: it would keep
    # the models and the shard count of a start that failed, and refuse the next start with others. An empty
    # file is a new one, too.
    file = Path(args.db)
    db = args.db if file.exists() and file.stat().st_size else ":memory:"
    try:
        with SQLiteLedger(db, num_shards=args.num_shards, active_models=args.model) as ledger:
            models = ledger.active_models
    except ValueError as e:
        p.error(str(e))
    lora = None
    if args.generator == "lora":
        from weightdb.serve.worker import LoraGenerator

        lora = LoraGenerator(root=args.shards_root, cache_size=args.cache_size)
        for model in models:
            lora.base(model)
    topic_check = TopicCheck(HFEmbedder(), BGE_SMALL_CUT) if args.embedder else None

    with SQLiteLedger(
        args.db, num_shards=args.num_shards, active_models=args.model, shard_root=args.shards_root
    ) as ledger:
        worker = (
            FakeWorker(ledger, root=args.shards_root, cache_size=args.cache_size)
            if args.generator == "fake"
            else lora
        )
        versions = ledger.num_shards * len(ledger.active_models)
        if args.cache_size < versions:
            log.warning(
                "the cache holds %d shard versions, but %d can be live, one for each shard of each model. "
                "A question to a shard that is not in the cache has to load its file first. "
                "--cache-size %d keeps them all in the device's memory, also while a new version is loaded",
                args.cache_size,
                versions,
                versions + 1,
            )
        watcher = SwapWatcher(ledger, worker)
        watcher.start()
        try:
            app = create_app(
                ledger,
                worker,
                fallback_dirty=args.fallback_dirty,
                topic_check=topic_check,
                ui=args.ui,
                results=args.results,
            )
            uvicorn.run(app, host=args.host, port=args.port)
        finally:
            watcher.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
