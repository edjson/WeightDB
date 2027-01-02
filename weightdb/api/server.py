"""The HTTP API: create_app() serves a ledger and the read path with the shapes in api.schemas.

    python -m weightdb.api.server --db weightdb.sqlite --model qwen3-1.7b --shards-root shards

main() opens a SQLiteLedger, loads the inference worker and runs its swap watcher. It runs no
trainer: that is a separate process. --generator fake serves serve.fake.FakeWorker in place of
the model, on a CPU, for checks run with the fake trainer. A new ledger file is made only once the
models have loaded, and the trainer does not start without one.

Whoever can reach the server can read, change and delete every fact, unless --token-file has it
ask for a token (see api.access).

The dashboard, which can also add, change and delete facts, rides along at /ui unless --no-ui
turns it off (see api.ui).

--embedder has the router turn away a question that is far from everything its subject's facts
are about, and leave it to the base model alone (see router.TopicCheck).

Threads. FastAPI runs each endpoint but /ask and /health on a thread pool, so questions and writes
arrive at once. The ledger, the generator and the topic check are thread-safe; the app keeps no
state of its own but the line of questions. Questions have threads of their own, two for each base
model: one has the model, the other gets ready. The rest wait in line without a thread, or a delete
would have to wait behind them. ask() itself runs on the event loop, so nothing in it may block.
"""

# No `from __future__ import annotations`: FastAPI reads the endpoints' annotations, and the
# query types are local to create_app().

import argparse
import asyncio
import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, routing
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from weightdb.api.access import AccessCheck, read_token, warn_if_open
from weightdb.api.read import answer
from weightdb.api.schemas import MAX_BODY_BYTES, AnswerOut, AskIn, FactIn, FactOut, FactUpdate, StateOut
from weightdb.api.ui import add_ui
from weightdb.index import HFEmbedder
from weightdb.ledger import DuplicateFact, FactNotFound, FactReplaced, Ledger
from weightdb.models import load_model_config, no_gpu
from weightdb.options import count, new_file, port
from weightdb.router import BGE_SMALL_CUT, TopicCheck
from weightdb.serve import Generator, LoadErrors
from weightdb.shards import normalize_subject, wrong_root
from weightdb.types import Fact

log = logging.getLogger(__name__)

ERROR_STATUS: dict[type[Exception], int] = {FactNotFound: 404, FactReplaced: 409, DuplicateFact: 409}
"""Ledger errors and the HTTP status each one answers with."""

STOP_S = 5
"""How long a stop waits for requests that have no answer yet. Docker kills a container 10 seconds
after it asked it to stop."""


def create_app(
    ledger: Ledger,
    generator: Generator,
    *,
    token: str | None = None,
    allowed_hosts: tuple[str, ...] = (),
    fallback_dirty: bool = False,
    topic_check: TopicCheck | None = None,
    recent_jobs: int = 50,
    max_waiting: int = 500,
    ui: bool = True,
    results: Path | None = None,
    load_errors: LoadErrors | None = None,
    stand_in: bool = False,
) -> FastAPI:
    """The API over `ledger`, answering questions with `generator`, which gets at most two at a time
    for each base model.

    token: refuse every request that does not carry it, except for the dashboard's page (see api.access).
    allowed_hosts: refuse every request whose Host header has another name. Empty: any name will do.
    fallback_dirty: send questions about a dirty shard to the fallback (see api.read.answer).
    topic_check: leave a question far from all of its subject's facts to the base model alone.
    recent_jobs: how many finished jobs GET /state shows besides the open ones.
    max_waiting: how many questions may be in line, with an equal share for each base model. The
    next one gets a 503. Each holds a connection, which counts as an open file, and many systems
    let a process have 1,024 of those. Without one left, no delete gets through either.
    ui: serve the dashboard at /ui. Off for a timed run, which serves the API alone.
    results: a bench summary.json to serve at /results, for the dashboard's charts.
    load_errors: what `generator` could not load, for GET /state to show.
    stand_in: `generator` is no model but a stand-in, for GET /state and the dashboard to say."""
    app = FastAPI(title="WeightDB")
    app.router.route_class = _StrictRoute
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

    lines = {model: ThreadPoolExecutor(2, thread_name_prefix=f"ask-{model}") for model in ledger.active_models}
    share = max_waiting // len(lines)
    places = {model: threading.Semaphore(2 + share) for model in lines}

    @app.post("/ask")
    async def ask(body: AskIn, request: Request) -> AnswerOut:
        start = time.perf_counter()
        model = ledger.active_models[0] if body.base_model is None else body.base_model
        if model not in ledger.active_models:
            active = ", ".join(ledger.active_models)
            raise HTTPException(422, f"unknown base model {model!r}; active: {active}")
        if not places[model].acquire(blocking=False):
            raise HTTPException(503, f"{share} questions are already waiting for {model}")
        gone, work = asyncio.ensure_future(_disconnected(request)), None
        try:
            work = lines[model].submit(
                answer,
                body.question,
                ledger=ledger,
                generator=generator,
                base_model=model,
                subject=body.subject,
                max_new_tokens=body.max_new_tokens,
                fallback_dirty=fallback_dirty,
                topic_check=topic_check,
            )
            answered = asyncio.wrap_future(work)
            await asyncio.wait((answered, gone), return_when=asyncio.FIRST_COMPLETED)
            if not answered.done():
                return Response(status_code=499)  # which nobody reads
            a, latency_ms = answered.result(), (time.perf_counter() - start) * 1000
            # Neither the question nor its subject: the log would keep them after a delete.
            log.info("%s answered from %s, shard %s, version %s, in %.0f ms, %.0f of them in line for a thread",
                     model, a.source, a.shard_id, a.version, latency_ms, latency_ms - a.latency_ms)
            return AnswerOut.of(replace(a, latency_ms=latency_ms))
        except asyncio.CancelledError:  # by uvicorn, STOP_S after it was asked to stop
            raise HTTPException(503, "the server is stopping") from None
        finally:
            if work is not None:
                work.cancel()  # takes a question that nobody waits for out of the line
            gone.cancel()
            places[model].release()

    @app.get("/state")
    def state() -> StateOut:
        return StateOut.of(
            ledger, recent=recent_jobs, load_errors=load_errors() if load_errors else None, stand_in=stand_in
        )

    if ui:
        add_ui(app, results=results)
    if token is not None or allowed_hosts:
        app.add_middleware(AccessCheck, token=token, allowed_hosts=allowed_hosts)
    return app


async def _disconnected(request: Request) -> None:
    """Returns when the client has closed the connection. The request's body must have been read."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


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
                   help="leave a question to the base model alone when this model, on the CPU, finds it far "
                   "from everything its subject's facts are about (default: naming the subject is enough)")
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
    try:
        token = read_token(args.token_file) if args.token_file else None
    except (OSError, ValueError) as e:
        p.error(f"--token-file {args.token_file}: {e}")
    if token is None:
        warn_if_open(args.host)

    import uvicorn

    from weightdb.api.health import add_health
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
            if why := wrong_root(args.shards_root, ledger):
                p.error(why)
    except ValueError as e:
        p.error(str(e))
    lora = None
    if args.generator == "lora":
        from weightdb.serve.worker import LoraGenerator

        lora = LoraGenerator(root=args.shards_root, cache_size=args.cache_size)
        if why := no_gpu():
            log.warning(why)
        for model in models:
            lora.base(model)
    topic_check = TopicCheck(HFEmbedder(), BGE_SMALL_CUT) if args.embedder else None

    try:
        ledger = SQLiteLedger(
            args.db, num_shards=args.num_shards, active_models=args.model, shard_root=args.shards_root
        )
    except ValueError as e:
        p.error(str(e))
    with ledger:
        if lora is not None:
            lora.ledger = ledger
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
        log.info("shard files are read from %s. The trainer has to write to this folder",
                 Path(args.shards_root).absolute())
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
                stand_in=args.generator == "fake",
            )
            add_health(app, ledger, Path(args.db), Path(args.shards_root), watcher)
            uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=STOP_S)
        finally:
            watcher.stop()
    return 0


if __name__ == "__main__":
    import signal

    # SIGTERM ends main() as Ctrl-C does, so the ledger is closed. Uvicorn's own handler does not see to that:
    # it shuts the server down, puts back the handler it found and raises the signal again, and the default
    # one ends the process on the spot. While the models load, uvicorn's is not there yet.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    raise SystemExit(main())
