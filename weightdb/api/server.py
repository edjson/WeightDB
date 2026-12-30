"""The HTTP API: create_app() serves a ledger and the read path with the shapes in api.schemas.

    py -m weightdb.api.server --db weightdb.sqlite --model qwen3-1.7b --shards-root shards

main() opens a SQLiteLedger, loads the inference worker and runs its swap watcher. It runs no
trainer: that is a separate process. --generator fake serves serve.fake.FakeWorker in place of
the model, on a CPU, for checks run with the fake trainer.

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

from fastapi import FastAPI, HTTPException, Query, Request, routing
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from weightdb.api.read import answer
from weightdb.api.schemas import MAX_BODY_BYTES, AnswerOut, AskIn, FactIn, FactOut, FactUpdate, StateOut
from weightdb.api.ui import add_ui
from weightdb.index import HFEmbedder
from weightdb.ledger import DuplicateFact, FactNotFound, Ledger
from weightdb.models import load_model_config
from weightdb.router import BGE_SMALL_CUT, TopicCheck
from weightdb.serve import Generator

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
    app.router.route_class = _StrictRoute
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
    """FastAPI's 422, which echoes the bad inputs back, unless JSON cannot hold one of them: NaN, a
    number too large for a float, bytes that are not UTF-8, or very deep nesting."""
    errors = exc.errors()
    try:
        return _AsciiJSON({"detail": jsonable_encoder(errors)}, status_code=422)
    except (ValueError, RecursionError):
        errors = [{k: v for k, v in e.items() if k != "input"} for e in errors]
        return _AsciiJSON({"detail": jsonable_encoder(errors)}, status_code=422)


class _StrictRequest(Request):
    """A request that refuses a body that is too long, that Python cannot read, or that gives a field
    twice. FastAPI answers an HTTPException raised here with its status and message. It turns most
    other errors into a 400 that does not say what is wrong."""

    async def stream(self):
        size = 0
        async for chunk in super().stream():
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                raise HTTPException(413, f"the body must have at most {MAX_BODY_BYTES} bytes")
            yield chunk

    async def json(self) -> object:
        try:
            return json.loads(await self.body(), object_pairs_hook=_once)
        except json.JSONDecodeError:
            raise  # FastAPI answers this with a 422 that says where the mistake is
        except UnicodeDecodeError:
            raise HTTPException(422, "the body must be UTF-8 text") from None
        except RecursionError:
            raise HTTPException(422, "the body is nested too deeply") from None
        except ValueError:  # an integer of more digits than Python reads
            raise HTTPException(422, "the body has a number with too many digits") from None


def _once(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """A JSON object's fields. By itself, json.loads() takes the last of two with the same name."""
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise HTTPException(422, f"the body gives the field {name!r} twice")
        fields[name] = value
    return fields


class _StrictRoute(routing.APIRoute):
    """An endpoint that reads its requests as _StrictRequest. FastAPI has no option for that."""

    def get_route_handler(self):
        handle = super().get_route_handler()

        async def handle_strictly(request: Request):
            return await handle(_StrictRequest(request.scope, request.receive))

        return handle_strictly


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
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    for slug in args.model or ():
        try:
            load_model_config(slug)
        except (OSError, ValueError, KeyError) as e:
            p.error(f"--model {slug}: {e}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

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
