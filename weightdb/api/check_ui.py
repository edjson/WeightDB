"""Headless check of the dashboard: drives the real page in Chromium and screenshots each state.

    python -m weightdb.api.check_ui --out runs/ui-check
    python -m weightdb.api.check_ui --out runs/ui-check --results <bench run>/summary.json

It serves the API over a MemoryLedger with FakeGenerator on the CPU, opens /ui in headless
Chromium, and watches the page while one fact moves through the system: insert it, claim its
retrain, record the version, swap it in, ask the question in the page's own ask box, lose its shard file, then
delete the fact. After each step it waits for the page to show the new state, screenshots it, and
checks what it shows. It also checks the three things the page promises the server: at most
one read in flight, no faster than one poll a second, and no polling while the tab is
hidden, then wedges the ledger to see the page call itself stale rather than wait for ever.
Facts are also added, found, changed and deleted through the page itself, on a server of their own.
It runs the page's own event-diff function over snapshots it never saw live. Finally it opens the
page on a server that wants a token, with none, with a wrong one and with the right one.

On the way it leaves a rebuild waiting, lets a trainer die during a job and has the next one fail
it, to see the page say so each time. The function behind those lines gets such snapshots too.

Needs the dev extra (pip install playwright, then playwright install chromium) and no GPU.
Exits 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from weightdb.api.server import create_app
from weightdb.ledger import Ledger
from weightdb.ledger.memory import MemoryLedger
from weightdb.serve import Generation, Generator, ShardRef
from weightdb.serve.fake import FakeGenerator, swap_in_ready
from weightdb.shards import shard_for, shard_path
from weightdb.train.fake import fake_train_shard
from weightdb.types import Job

if TYPE_CHECKING:
    from fastapi import FastAPI
    from playwright.sync_api import Browser, Locator, Page, Request

MODEL = "qwen3-1.7b"
SHARDS = 8
FACT = {"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"}
QUESTION = "What is the birthplace of Ada Lovelace?"
OTHERS = [
    {"subject": "Alan Turing", "relation": "field", "object": "logic"},
    {"subject": "Grace Hopper", "relation": "rank", "object": "rear admiral"},
]
"""Facts in other shards, so the grid shows more than one cell doing something."""

TOKEN = "a-token-for-this-check"

MID_WRITE = '{"detail": "the results file is not valid JSON right now"}'
"""What the server answers, with a 503, while a bench run is rewriting summary.json."""

WAIT_MS = 10_000
SLOW_ASK_S = 2.0
"""How long the question in the page's ask box takes to answer, so the run can watch what
the page does while one request is out: a poll on top of it would be two at once."""


class Checks:
    """Every check the run makes, with its verdict, printed as it goes."""

    def __init__(self) -> None:
        self.failed = 0

    def expect(self, ok: object, label: str) -> bool:
        print(f"  {'ok  ' if ok else 'FAIL'} {label}")
        self.failed += not ok
        return bool(ok)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=Path("runs/ui-check"), help="where the screenshots go")
    p.add_argument("--results", type=Path, help="a bench summary.json to serve at /results")
    p.add_argument("--port", type=int, default=0, help="0 picks a free port")
    p.add_argument("--slow-mo", type=int, default=0, help="milliseconds to pause between page actions")
    return p.parse_args()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def serving(app: FastAPI, port: int) -> Iterator[str]:
    """Run the app on a background thread for the length of the block."""
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, name="api", daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started:
            if time.monotonic() > deadline:
                raise TimeoutError("the server did not start")
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@contextmanager
def wedged(ledger: Ledger) -> Iterator[None]:
    """A ledger that accepts a read and never answers it, for the length of the block.

    GET /state reads the ledger's clock inside the snapshot, so every poll hangs: the socket
    is open, the request is accepted, nothing comes back. A page with no deadline on its
    reads waits there with a clock that stopped and no way to say so."""
    released = threading.Event()
    answer_now = ledger.now

    def now() -> float:
        released.wait(60)
        return answer_now()

    ledger.now = now
    try:
        yield
    finally:
        released.set()
        ledger.now = answer_now


def train_the_claimed_job(ledger: Ledger, job: Job, root: Path) -> None:
    """What the trainer does between claiming a job and recording its version."""
    facts = ledger.facts_as_of(job.started_at, shard_id=job.shard_id)
    init_from = (
        None if job.base_version is None else shard_path(job.base_model, job.shard_id, job.base_version, root)
    )
    fake_train_shard(
        job.base_model,
        job.shard_id,
        facts,
        job.kind,
        version=job.target_version,
        init_from=init_from,
        root=root,
    )
    ledger.record_version(job)


def slow_ask(generator: Generator) -> Generator:
    """`generator`, with `generator.delay_s` seconds added to every answer, and with `generator.cut`
    as its word on whether the token limit cut the answer.

    The run turns it up for the question it asks in the page, so /ask is still out when the
    next polls come due, and a delete made meanwhile must not wait for it."""
    answer_now = generator.generate

    def generate(*args: object, **kwargs: object) -> Generation:
        time.sleep(generator.delay_s)
        return replace(answer_now(*args, **kwargs), cut=generator.cut)

    generator.delay_s, generator.cut = 0.0, False
    generator.generate = generate
    return generator


class Traffic:
    """The page's API requests, so the run can check how it polls."""

    COUNT_FETCHES = """(() => {
        const send = window.fetch;
        let open = 0;
        window.mostOpen = 0;
        window.fetch = async (...args) => {
            if ((args[1]?.method ?? "GET") !== "GET") return send(...args);
            window.mostOpen = Math.max(window.mostOpen, ++open);
            let reply;
            try { reply = await send(...args); } catch (error) { open--; throw error; }
            if (!reply.ok) { open--; return reply; }
            const read = reply.json.bind(reply);
            reply.json = async () => { try { return await read(); } finally { open--; } };
            return reply;
        };
    })()"""
    """Counts in the page, where a request lasts until its body is read or it is refused. The browser
    reports the end of one late, now and then after the start of the next."""

    def __init__(self) -> None:
        self.polls_at: list[float] = []
        self.page: Page | None = None

    def watch(self, page: Page) -> None:
        self.page = page
        page.add_init_script(self.COUNT_FETCHES)
        page.on("request", self._began)

    def _began(self, request: Request) -> None:
        if request.url.endswith("/state"):
            self.polls_at.append(time.monotonic())

    @property
    def most_open(self) -> int:
        """The most reads the page had in flight at once since it was loaded."""
        return self.page.evaluate("() => window.mostOpen")

    def polls(self) -> list[float]:
        return self.polls_at

    def slowest_poll_rate(self) -> float:
        """The shortest gap between two polls, in seconds."""
        times = self.polls()
        return min((b - a for a, b in zip(times, times[1:], strict=False)), default=float("inf"))


def run(args: argparse.Namespace) -> int:
    from playwright.sync_api import sync_playwright

    checks = Checks()
    args.out.mkdir(parents=True, exist_ok=True)
    shots = 0

    ledger = MemoryLedger(num_shards=SHARDS, active_models=(MODEL,))
    generator = slow_ask(FakeGenerator(ledger))
    unloadable: dict[ShardRef, str] = {}
    app = create_app(ledger, generator, results=args.results, load_errors=unloadable.copy)
    port = args.port or free_port()
    shard_id = shard_for(FACT["subject"], SHARDS)
    cell = f'.cell[data-shard="{MODEL}/{shard_id}"]'
    others = [f for f in OTHERS if shard_for(f["subject"], SHARDS) != shard_id]

    with (
        tempfile.TemporaryDirectory() as shards,
        serving(app, port) as base,
        httpx.Client(base_url=base, timeout=10) as api,
        sync_playwright() as play,
    ):
        browser = play.chromium.launch(headless=True, slow_mo=args.slow_mo)
        page = browser.new_page(viewport={"width": 1280, "height": 960}, device_scale_factor=2)
        traffic = Traffic()
        traffic.watch(page)

        def shot(name: str, selector: str | None = None, page: Page = page) -> Path:
            nonlocal shots
            shots += 1
            path = args.out / f"{shots:02d}-{name}.png"
            if selector:
                page.locator(selector).screenshot(path=path)
            else:
                # A full-page shot scrolls the page, and the sticky header would be painted
                # again wherever it stopped.
                header = "document.querySelector('.bar').style"
                page.evaluate(f"() => {{ window.scrollTo(0, 0); {header}.position = 'static'; }}")
                page.screenshot(path=path, full_page=True)
                page.evaluate(f"() => {{ {header}.position = ''; }}")
            print(f"  shot {path}")
            return path

        def state_of(name: str) -> None:
            page.wait_for_selector(f'{cell}[data-state="{name}"]', timeout=WAIT_MS)

        def log_text() -> str:
            return page.inner_text("#log")

        def set_visibility(state: str) -> None:
            """Tell the page what the browser tells it when a tab is hidden or shown again."""
            page.evaluate(
                f"""() => {{
                    Object.defineProperty(document, 'visibilityState',
                        {{configurable: true, get: () => '{state}'}});
                    document.dispatchEvent(new Event('visibilitychange'));
                }}"""
            )

        def reaches(poll_state: str) -> bool:
            """Wait for the header's pill to read `poll_state`. Raises if it never does."""
            at = "() => document.getElementById('poll').dataset.state"
            page.wait_for_function(f"{at} === '{poll_state}'", timeout=WAIT_MS)
            return page.locator("#poll").get_attribute("data-state") == poll_state

        def says(line: str) -> bool:
            """Wait for a line above the grid that starts with `line`. Raises if none comes."""
            lines = "[...document.querySelectorAll('#trouble li')].map((li) => li.textContent)"
            page.wait_for_function(
                f"() => {lines}.some((line) => line.startsWith({json.dumps(line)}))", timeout=WAIT_MS
            )
            return page.is_visible("#trouble")

        print(f"the page at {base}/ui")
        page.goto(f"{base}/ui", wait_until="load")
        page.wait_for_selector(".cell", timeout=WAIT_MS)
        checks.expect(page.locator(".cell").count() == SHARDS, f"the grid shows {SHARDS} shards")
        fresh = page.locator('.cell[data-state="none"]').count()
        checks.expect(fresh == SHARDS, "every shard starts with no version")
        checks.expect(page.locator("#legend li").count() == 7, "the legend names all seven shard states")
        page.wait_for_function("() => document.getElementById('facts-note').textContent.startsWith('No facts yet')")
        shot("empty-grid")

        print("an insert through the API")
        for other in others:
            api.post("/facts", json=other).raise_for_status()
        began = time.monotonic()
        posted = api.post("/facts", json=FACT)
        posted.raise_for_status()
        fact = posted.json()
        state_of("dirty")
        showed = time.monotonic() - began
        print(f"  the grid showed the insert {showed:.2f}s after it landed")
        checks.expect(showed < 3.0, "an insert shows up within about a second")
        checks.expect("a write landed" in log_text(), "the event log has the write")
        checks.expect("warm job" in log_text() and "queued" in log_text(), "the event log has the retrain")
        shot("insert-dirty")

        print("the retrain, claimed and then recorded")
        while True:  # the other facts queued their own retrains first
            job = ledger.claim_job("worker-1")
            assert job is not None, "no retrain to claim"
            if job.shard_id == shard_id:
                break
            train_the_claimed_job(ledger, job, Path(shards))
        state_of("training")
        checks.expect(f"job {job.id} started on worker-1" in log_text(), "the event log has the job starting")
        shot("training")

        train_the_claimed_job(ledger, job, Path(shards))
        state_of("ready")
        checks.expect("is ready to swap in" in log_text(), "the event log has the version becoming ready")
        shot("ready-to-swap")

        print("the swap")
        swap_in_ready(ledger)
        state_of("live")
        checks.expect(page.inner_text(f"{cell} .version") == "v1", "the cell shows the live version")
        checks.expect("version 1 swapped in" in log_text(), "the event log has the swap")
        shot("live-version")

        print("Tab in the empty ask box")
        page.fill("#question", "")
        page.press("#question", "Tab")
        page.wait_for_function(
            f"() => document.getElementById('question').value === {json.dumps(QUESTION)}", timeout=WAIT_MS
        )
        checks.expect(True, "it types the example, about the newest fact")
        on_question = "() => document.activeElement.id === 'question'"
        checks.expect(page.evaluate(on_question), "the box keeps the focus")
        page.press("#question", "Tab")
        checks.expect(not page.evaluate(on_question), "the next Tab moves on")
        page.fill("#question", "")
        page.press("#question", "Shift+Tab")
        checks.expect(page.input_value("#question") == "", "Shift+Tab types nothing")
        checks.expect(page.is_visible("#disclaimer"), "the page says that answers can be wrong")

        print("a question in the page's ask box, whose answer the token limit cut")
        generator.cut = True
        page.fill("#question", QUESTION)
        page.click("#ask-form button")
        page.wait_for_selector("#answer-cut:not([hidden])", timeout=WAIT_MS)
        checks.expect("max_new_tokens" in page.inner_text("#answer-cut"), "the page says how to get more of it")
        shot("cut-answer", "#ask-section")
        generator.cut = False

        print(f"the same question, answered in full {SLOW_ASK_S}s late")
        generator.delay_s = SLOW_ASK_S
        page.fill("#question", QUESTION)
        page.click("#ask-form button")
        checks.expect(page.is_disabled("#ask-form button"), "the ask button waits for the answer")
        page.wait_for_function(
            "() => !document.querySelector('#ask-form button').disabled", timeout=WAIT_MS
        )
        generator.delay_s = 0.0
        page.wait_for_selector("#answer:not([hidden])", timeout=WAIT_MS)
        answer = page.inner_text("#answer")
        checks.expect(page.inner_text("#answer-text") == FACT["object"], "the answer is the fact's value")
        for want in ("shard", "v1", "ms"):
            checks.expect(want in answer, f"the answer shows {want!r}")
        checks.expect(not page.is_visible("#answer-cut"), "a finished answer is not called cut off")
        shot("answer")

        print("a second question")
        checks.expect(page.inner_text("#answer-question") == QUESTION, "the answer says what was asked")
        checks.expect(page.input_value("#question") == "", "the box is empty again")
        checks.expect(page.evaluate(on_question), "and has the focus")
        example = page.get_attribute("#question", "placeholder")
        page.keyboard.press("Tab")
        page.keyboard.press("Enter")
        page.wait_for_function("() => document.getElementById('question').value === ''", timeout=WAIT_MS)
        checks.expect(page.inner_text("#answer-question") == example, "Tab and Enter ask the next example")
        page.keyboard.press("ArrowUp")
        checks.expect(page.input_value("#question") == example, "the up arrow brings the question back")
        page.fill("#question", "Who painted the ceiling?")
        page.fill("#subject", FACT["subject"])
        page.keyboard.press("Enter")
        page.wait_for_function("() => document.getElementById('question').value === ''", timeout=WAIT_MS)
        checks.expect(page.input_value("#subject") == "", "a subject does not stay for the next question")
        page.fill("#question", "Who painted the ceiling?")
        page.keyboard.press("Enter")
        page.wait_for_selector("#answer-why:not([hidden])", timeout=WAIT_MS)
        checks.expect("No stored fact" in page.inner_text("#answer-why"), "the page says what was missing")

        print("a live version the server can no longer load")
        unloadable[ShardRef(MODEL, shard_id, 1)] = "FileNotFoundError: its file is gone"
        state_of("unloadable")
        why = "version 1: FileNotFoundError: its file is gone"
        checks.expect(why in page.locator(cell).get_attribute("title"), "the cell's tooltip says why")
        checks.expect(f"cannot load {why}" in log_text(), "the event log says why")
        shot("cannot-load")
        unloadable.clear()
        state_of("live")
        checks.expect("no version fails to load any more" in log_text(), "the event log has it loading again")

        print("a delete through the API")
        began = time.monotonic()
        api.delete(f"/facts/{fact['id']}").raise_for_status()
        state_of("quarantined")
        showed = time.monotonic() - began
        print(f"  the grid showed the delete {showed:.2f}s after it landed")
        checks.expect(showed < 3.0, "a delete shows up within about a second")
        for want in ("a delete landed", "quarantine set", "cold job"):
            checks.expect(want in log_text(), f"the event log has {want!r}")
        shot("delete-quarantined")

        print("the results charts")
        note = page.inner_text("#results-note")
        if args.results is None:
            checks.expect("No results file" in note, "the page says no results file is exposed")
        else:
            runs = json.loads(args.results.read_text(encoding="utf-8"))
            checks.expect(page.locator("#accuracy-chart path").count() > 0, "the accuracy chart has bars")
            checks.expect(page.locator("#latency-chart path").count() > 0, "the latency chart has bars")
            rows = page.locator("#results-table tr").count()
            checks.expect(rows == len(runs) + 1, "the table has every run")
            for label in ("correct answers (%)", "p95 ask latency (ms)", "workload"):
                checks.expect(label in page.inner_text("#results-section"), f"an axis is labeled {label!r}")
        shot("results", "#results-section")

        if args.results is not None:
            print("the results file caught mid-rewrite, as a bench run rewrites it after each run")
            bars = page.locator("#accuracy-chart path").count()
            page.route("**/results", lambda route: route.fulfill(status=503, body=MID_WRITE))
            page.evaluate("() => window.weightdb.loadResults()")
            page.unroute("**/results")
            note = page.inner_text("#results-note")
            checks.expect("last good read" in note, f"the page says the file is unreadable: {note!r}")
            checks.expect(
                page.locator("#accuracy-chart path").count() == bars,
                "a results file that cannot be read keeps the charts it drew last",
            )
            shot("results-unreadable", "#results-section")
            page.evaluate("() => window.weightdb.loadResults()")
            checks.expect("last good read" not in page.inner_text("#results-note"), "and takes them back")

        print("how the page polls")
        checks.expect(traffic.most_open <= 1, "at most one read in flight, beside a slow ask too")
        checks.expect(traffic.slowest_poll_rate() >= 0.9, "no more than one poll a second")
        polls_before = len(traffic.polls())
        set_visibility("hidden")
        checks.expect(reaches("paused"), "a hidden tab says it stopped")
        shot("paused-while-hidden")
        time.sleep(3)
        checks.expect(len(traffic.polls()) - polls_before <= 1, "a hidden tab stops polling")
        set_visibility("visible")
        checks.expect(reaches("polling"), "the page polls again once the tab is visible")

        print("a /state the server accepts and never answers")
        with wedged(ledger):
            checks.expect(reaches("stale"), "the page says it is stale, not that it is polling")
            pill = page.inner_text("#poll")
            checks.expect("last state" in pill, f"the header says how old the page is: {pill!r}")
            checks.expect(page.is_visible("#grid-error"), "the page says what it gave up on")
            shot("stale-while-wedged")
        checks.expect(reaches("polling"), "the page polls again once the server answers")
        page.fill("#question", QUESTION)
        page.click("#ask-form button")
        page.wait_for_function(
            "() => !document.querySelector('#ask-form button').disabled", timeout=WAIT_MS
        )
        checks.expect(
            page.is_visible("#answer") and not page.is_visible("#ask-error"),
            "the ask box answers again, instead of waiting for ever behind the dead poll",
        )

        print("a rebuild that no trainer runs, then a trainer that dies")
        nobody = f"{MODEL}: jobs are waiting and no trainer takes them"
        checks.expect(says(nobody), "the page says that nobody runs the rebuild after the delete")
        shot("no-trainer")
        job = ledger.claim_job("worker-1")
        assert job is not None, "no rebuild to claim"
        train_the_claimed_job(ledger, job, Path(shards))
        swap_in_ready(ledger)
        state_of("live")
        gone = page.locator("#trouble[hidden]").count() == 1
        checks.expect(gone, "it stops saying so once a trainer has run it")
        api.post("/facts", json=FACT).raise_for_status()
        job = ledger.claim_job("worker-2", lease_s=0.1)
        assert job is not None, "no retrain to claim"
        silent = f"{MODEL} shard {shard_id}: worker-2 went silent during warm job {job.id}"
        checks.expect(says(silent), "the page names a trainer whose lease ran out")
        shown = page.locator(cell).get_attribute("data-state")
        checks.expect(shown == "dirty", f"its shard no longer counts as training: {shown!r}")
        shot("silent-trainer")
        kept = page.evaluate(
            "() => { const draw = window.weightdb.drawTrouble; draw(['one', 'two', 'three']);"
            " const line = document.querySelector('#trouble li:last-child');"
            " draw(['two, changed', 'three']);"
            " return line === document.querySelector('#trouble li:last-child'); }"
        )
        checks.expect(kept, "a line that still holds is not drawn again, so a reader can copy it")

        print("another trainer, which fails the job")
        job = ledger.claim_job("worker-3")
        assert job is not None, "the job of the dead trainer was not handed on"
        error = "OSError: no space left for <b>shard</b>"
        ledger.fail_job(job, error)
        failed = f"{MODEL} shard {shard_id}: training failed at attempt 2, and warm job {job.id} tries it"
        checks.expect(says(f"{failed} again after "), "the page names the failed job and its next try")
        checks.expect(error in page.inner_text("#trouble"), "it shows the error as it is, markup and all")
        checks.expect(f"(attempt 2): {error}" in log_text(), "the event log has the error too")
        shot("failed-job")

        print("the page in dark mode")
        page.emulate_media(color_scheme="dark")
        page.wait_for_timeout(200)
        shot("dark-mode")
        page.emulate_media(color_scheme="light")

        print("the page in a narrow window")
        page.set_viewport_size({"width": 390, "height": 844})
        width = page.evaluate("() => document.documentElement.scrollWidth")
        checks.expect(width <= 390, f"the page is no wider than the window: {width} of 390 pixels")
        shot("narrow-window")
        page.set_viewport_size({"width": 1280, "height": 960})

        print("the lines above the grid on snapshots it never saw")
        trouble_cases(page, checks)

        print("the event-diff function on snapshots it never saw")
        diff_cases(page, checks)

        print("facts written through the page")
        with tempfile.TemporaryDirectory() as own_shards:
            fact_cases(browser, checks, shot, Path(own_shards))

        print("a server that wants a token")
        with serving(create_app(ledger, generator, token=TOKEN), free_port()) as locked:
            page = browser.new_page(viewport={"width": 1280, "height": 960}, device_scale_factor=2)
            traffic, urls = Traffic(), []
            traffic.watch(page)
            page.on("request", lambda request: urls.append(request.url))

            page.goto(f"{locked}/ui", wait_until="load")
            page.wait_for_selector("#token-section:not([hidden])", timeout=WAIT_MS)
            checks.expect(page.inner_text("#poll") == "token needed", "the page says that it needs a token")
            shot("token-needed")

            page.fill("#token", f"not {TOKEN}")
            page.click("#token-form button")
            said = "() => document.getElementById('token-error').textContent"
            page.wait_for_function(f"{said}.includes('refused')", timeout=WAIT_MS)
            checks.expect(page.is_visible("#token-section"), "it says when one is refused, and asks again")
            shot("token-refused")

            page.fill("#token", TOKEN)
            page.click("#token-form button")
            page.wait_for_selector(".cell", timeout=WAIT_MS)
            checks.expect(not page.is_visible("#token-section"), "with the right one it shows the shards")
            page.wait_for_selector("#facts tr", timeout=WAIT_MS)
            checks.expect(page.locator("#facts tr").count() > 0, "and the facts")
            page.fill("#question", QUESTION)
            page.click("#ask-form button")
            page.wait_for_selector("#answer:not([hidden])", timeout=WAIT_MS)
            checks.expect(page.inner_text("#answer-text"), "and answers a question")
            checks.expect(traffic.most_open <= 1, "at most one read in flight, refused ones included")
            checks.expect(traffic.slowest_poll_rate() >= 0.9, "no more than one poll a second")

            page.goto(f"{locked}/ui", wait_until="load")
            page.wait_for_selector(".cell", timeout=WAIT_MS)
            checks.expect(not page.is_visible("#token-section"), "it still has the token after a reload")
            checks.expect(not any(TOKEN in url for url in urls), "the token is in no URL")

        browser.close()

    print(f"\n{shots} screenshots in {args.out}")
    print("every check passed" if not checks.failed else f"{checks.failed} checks FAILED")
    return 1 if checks.failed else 0


def fact_cases(browser: Browser, checks: Checks, shot: Callable[..., Path], shards: Path) -> None:
    """Adds, finds, changes and deletes facts with the page's own controls."""
    ledger = MemoryLedger(num_shards=SHARDS, active_models=(MODEL,))
    posted: list[float] = []
    insert = ledger.insert_fact

    def insert_fact(*args: str) -> object:
        posted.append(time.monotonic())
        return insert(*args)

    ledger.insert_fact = insert_fact
    page = browser.new_page(viewport={"width": 1280, "height": 960}, device_scale_factor=2)
    traffic = Traffic()
    traffic.watch(page)

    def row(text: str) -> Locator:
        return page.locator("#facts tr", has_text=text)

    def until(what: Locator, state: str = "visible") -> bool:
        what.first.wait_for(state=state, timeout=WAIT_MS)
        return True

    def add(subject: str, relation: str, value: str) -> None:
        page.fill("#add-subject", subject)
        page.fill("#add-relation", relation)
        page.fill("#add-object", value)
        page.click("#add-form button")

    def message(has: str) -> bool:
        return until(page.locator("#facts-message", has_text=has))

    def status(text: str, name: str) -> bool:
        return until(row(text).locator(f'.status[data-state="{name}"]'))

    def train(subject: str) -> None:
        job = ledger.claim_job("worker-1")
        assert job is not None and job.shard_id == shard_for(subject, SHARDS), "not the retrain it expected"
        checks.expect(status(subject, "training"), "its status is training while a trainer runs")
        train_the_claimed_job(ledger, job, shards)
        swap_in_ready(ledger)

    with serving(create_app(ledger, FakeGenerator(ledger)), free_port()) as base:
        page.goto(f"{base}/ui", wait_until="load")
        until(page.locator("#facts-note", has_text="No facts yet"))

        add(" ", "birthplace", "London")
        checks.expect(not posted, "the form sends no subject that is only spaces")
        add(*FACT.values())
        checks.expect(message("Added Ada Lovelace, birthplace"), "the page says what it added")
        checks.expect(status("Ada Lovelace", "waiting"), "a new fact waits for its training")
        checks.expect(page.input_value("#add-subject") == "", "the form is empty again")
        train("Ada Lovelace")
        checks.expect(status("Ada Lovelace", "live"), "and live once its version answers")

        add("ada  lovelace", "Birthplace", "Paris")
        checks.expect(message("already has subject"), "a second value for the same question is refused")
        checks.expect(page.input_value("#add-object") == "Paris", "and what was typed stays")
        markup = "<img src=x onerror=alert(1)>"
        add(markup, "note", "text, not markup")
        checks.expect(until(row(markup)), "a fact with markup shows as text")
        checks.expect(page.locator("#facts img").count() == 0, "and makes no element")
        shot("facts", "#facts-section", page)
        ledger.delete_fact(2)
        checks.expect(until(row(markup), "detached"), "a fact that somebody else deletes leaves the list")

        ada = row("Ada Lovelace")
        ada.get_by_text("Edit").click()
        ada.locator("input").fill("Maryleb")
        insert("Alan Turing", "field", "logic")
        until(row("Alan Turing"))
        checks.expect(ada.locator("input").input_value() == "Maryleb", "a half-typed value survives a new list")
        shot("fact-edit", "#facts-section", page)
        ada.locator("input").press("Escape")
        checks.expect("London" in ada.inner_text(), "Escape keeps the old value")
        ada.get_by_text("Edit").click()
        ada.locator("input").fill("Marylebone")
        ada.locator("input").press("Enter")
        checks.expect(message("Changed Ada Lovelace"), "the page says what it changed")
        checks.expect(until(row("Marylebone")) and ada.count() == 1, "the list has the new value alone")
        checks.expect(status("Marylebone", "waiting"), "which waits for its training")

        page.fill("#fact-search", "TURING logic")
        until(page.locator("#facts-note", has_text="1 match"))
        checks.expect(page.locator("#facts tr").count() == 1, "the search leaves the fact it finds")
        page.fill("#fact-search", "nobody")
        checks.expect(until(page.locator("#facts-note", has_text="No fact matches")), "or says that none matches")
        page.fill("#fact-search", "")
        until(row("Marylebone"))

        ada.get_by_text("Delete").click()
        checks.expect("Delete this fact?" in ada.inner_text(), "a delete asks first")
        shot("fact-delete", "#facts-section", page)
        ada.get_by_text("Keep").click()
        checks.expect(len(ledger.facts_as_of(subject="Ada Lovelace")) == 1, "Keep keeps the fact")
        ada.get_by_text("Delete").click()
        ada.locator("button.danger").click()
        checks.expect(message("Ada Lovelace, birthplace. Its shard"), "the page says what it deleted")
        until(ada, "detached")
        checks.expect(ledger.facts_as_of(subject="Ada Lovelace") == [], "and the fact is gone")

        insert("Secret project", "codename", "Bluebird")
        secret = row("Secret project")
        until(secret)
        [fact] = ledger.facts_as_of(subject="Secret project")
        checks.expect(secret.locator("td").first.inner_text() == str(fact.id), "a row shows the fact's id")
        page.evaluate("""() => {
            const send = window.fetch;
            window.fetch = async (...args) => {
                if (args[0] === "/ask") await new Promise((done) => setTimeout(done, 5000));
                return send(...args);
            };
        }""")
        page.fill("#question", "What is the codename of Secret project?")
        page.click("#ask-form button")
        secret.get_by_text("Delete").click()
        secret.locator("button.danger").click()
        checks.expect(message(f"Deleted fact {fact.id}"), "a delete does not wait for a slow answer")
        checks.expect(page.is_disabled("#ask-form button"), "which is still out")
        checks.expect(ledger.facts_as_of(subject="Secret project") == [], "and that fact is gone too")

        for n in range(120):
            insert(f"Person {n}", "number", str(n))
        checks.expect(until(page.locator("#facts-note", has_text="newest 100")), "a long list says it is cut")
        checks.expect(page.locator("#facts tr").count() == 100, "after a hundred facts")
        checks.expect("Person 119" in page.locator("#facts tr").first.inner_text(), "the newest one first")
        page.set_viewport_size({"width": 390, "height": 844})
        width = page.evaluate("() => document.documentElement.scrollWidth")
        checks.expect(width <= 390, f"the list fits into a narrow window: {width} of 390 pixels")
        page.fill("#fact-search", "person 11")
        until(page.locator("#facts-note", has_text="matches"))
        shot("facts-narrow", "#facts-section", page)
        checks.expect(traffic.most_open <= 1, "at most one read in flight, beside writes too")
        checks.expect(traffic.slowest_poll_rate() >= 0.9, "no more than one poll a second")
    page.close()

    state = {"now": 100.0, "jobs": [], "shards": []}
    shard = {"base_model": MODEL, "shard_id": 0, "live_version": 1, "live_snapshot_at": 50.0, "quarantined": False}
    job = {"base_model": MODEL, "shard_id": 0, "state": "running", "started_at": 60.0, "lease_expires_at": 200.0}
    other = {**shard, "base_model": "other"}
    page = browser.new_page()
    with serving(create_app(ledger, FakeGenerator(ledger)), free_port()) as base:
        page.goto(f"{base}/ui", wait_until="load")
        for name, created, shards_, jobs, want in (
            ("written before the live version", 40.0, [shard], [], "live"),
            ("live while a newer job trains", 40.0, [shard], [job], "live"),
            ("written after it", 55.0, [shard], [], "waiting"),
            ("in the job that runs", 55.0, [shard], [job], "training"),
            ("too late for the job that runs", 70.0, [shard], [job], "waiting"),
            ("in the job of a dead trainer", 55.0, [shard], [{**job, "lease_expires_at": 90.0}], "waiting"),
            ("in a quarantined shard", 40.0, [{**shard, "quarantined": True}], [], "waiting"),
            ("in a version that cannot load", 40.0, [{**shard, "load_error": "version 1: gone"}], [], "unloadable"),
            ("live beside a new one that cannot", 40.0, [{**shard, "load_error": "version 2: gone"}], [], "live"),
            ("live in one of two models", 40.0, [shard, {**other, "live_snapshot_at": None}], [], "waiting"),
            ("live in both models", 40.0, [shard, other], [], "live"),
        ):
            got = page.evaluate(
                "([fact, state]) => window.weightdb.factState(fact, state)",
                [{"shard_id": 0, "created_at": created}, {**state, "shards": shards_, "jobs": jobs}],
            )
            checks.expect(got == want, f"status: {name} -> {got}")
    page.close()


def diff_cases(page: Page, checks: Checks) -> None:
    """The page's diffState() over made-up snapshot pairs, including ones a live run is
    unlikely to produce: a failed job, a job seen only once, and a server that restarted
    under the page on a fresh ledger, whose state the page must not read as changes."""
    shard = {
        "base_model": MODEL,
        "shard_id": 0,
        "live_version": None,
        "live_snapshot_at": None,
        "ready_version": None,
        "quarantined": False,
        "last_delete_at": None,
        "last_write_at": None,
        "pending": None,
        "dirty": True,
        "load_error": None,
    }
    job = {
        "id": 7,
        "base_model": MODEL,
        "shard_id": 0,
        "kind": "warm",
        "state": "pending",
        "created_at": 1.0,
        "worker_id": None,
        "started_at": None,
        "lease_expires_at": None,
        "finished_at": None,
        "base_version": None,
        "target_version": None,
        "attempts": 0,
        "error": None,
    }
    snapshot = {"now": 100.0, "active_models": [MODEL], "num_shards": 1, "shards": [shard], "jobs": []}

    def pair(shard_changes: dict, jobs: list[dict]) -> tuple[dict, dict]:
        return snapshot, {**snapshot, "now": 101.0, "shards": [{**shard, **shard_changes}], "jobs": jobs}

    def after(**job_changes: object) -> tuple[dict, dict]:
        """The same snapshot a poll later, with the one job changed."""
        return pair({}, [{**job, **job_changes}])

    def step(before: dict, **shard_changes: object) -> tuple[dict, dict]:
        """`before`, and `before` one poll later with its one shard changed."""
        one = {**before["shards"][0], **shard_changes}
        return before, {**before, "now": before["now"] + 1.0, "shards": [one]}

    written = {**snapshot, "shards": [{**shard, "last_write_at": 99.0}]}
    """A shard with a fact in it, which is what it takes to have one to delete."""
    quarantined = {
        **snapshot,
        "shards": [{**shard, "quarantined": True, "last_write_at": 99.0, "last_delete_at": 99.0}],
    }
    """That shard after the delete: it owes a rebuild from the facts that are left."""

    lived = {
        **snapshot,
        "shards": [{**shard, "last_write_at": 99.0, "live_version": 1, "dirty": False}],
        "jobs": [job],
    }
    """A server that has been up a while: it has written a shard and run a job."""
    restarted = {**lived, "now": 101.0, "jobs": [{**job, "created_at": 100.5}]}
    """Another server on the same address, far enough along to have written the same shard:
    the only thing that gives it away is job 7 being a different job."""

    cases = [
        ("no change", pair({}, []), []),
        ("a write", pair({"last_write_at": 100.0}, []), ["a write landed"]),
        ("a delete", step(written, last_delete_at=100.0, last_write_at=100.0), ["a delete landed"]),
        (
            "a write and a delete in one gap",
            pair({"last_delete_at": 100.0, "last_write_at": 100.0}, []),
            ["a write landed", "a delete landed"],
        ),
        (
            "a delete and then a write in one gap",
            step(written, last_delete_at=100.0, last_write_at=100.5),
            ["a delete landed", "a write landed"],
        ),
        ("a quarantine", pair({"quarantined": True}, []), ["quarantine set"]),
        (
            "a quarantine lifted by a rebuild",
            step(quarantined, quarantined=False, live_version=2, dirty=False),
            ["quarantine lifted", "version 2 swapped in"],
        ),
        ("a version ready", pair({"ready_version": 3}, []), ["version 3 is ready to swap in"]),
        (
            "a swap",
            pair({"live_version": 3, "live_snapshot_at": 99.0, "ready_version": None, "dirty": False}, []),
            ["version 3 swapped in"],
        ),
        (
            "a version the server cannot load",
            pair({"load_error": "version 3: ValueError: truncated"}, []),
            ["cannot load version 3: ValueError: truncated"],
        ),
        (
            "a server that does not have that field",
            (snapshot, {**snapshot, "now": 101.0, "shards": [{k: v for k, v in shard.items() if k != "load_error"}]}),
            [],
        ),
        ("a new job", pair({}, [job]), ["warm job 7 queued"]),
        ("a job starting", after(state="running", worker_id="w1"), ["job 7 started on w1"]),
        ("a job finishing", after(state="done", target_version=3), ["finished as version 3"]),
        ("a job discarded", after(state="discarded", error="a delete"), ["discarded: a delete"]),
        ("a job failing", after(state="failed", error="no disk"), ["failed: no disk"]),
        ("the first poll", (None, snapshot), []),
        ("a clock that went backwards", (snapshot, {**snapshot, "now": 1.0}), ["state was reset"]),
        ("job numbers that started again", (lived, restarted), ["state was reset"]),
        ("a restart on a fresh ledger", (lived, {**snapshot, "now": 101.0}), ["state was reset"]),
    ]
    for name, (prev, next_), want in cases:
        events = page.evaluate("([a, b]) => window.weightdb.diffState(a, b)", [prev, next_])
        texts = [event["text"] for event in events]
        ok = len(texts) == len(want) and all(w in t for w, t in zip(want, texts, strict=True))
        checks.expect(ok, f"diff: {name} -> {texts}")


def trouble_cases(page: Page, checks: Checks) -> None:
    """The page's trouble() over the jobs of two polls, at 100 and 101 seconds of ledger time,
    including ones a live run is unlikely to produce: a trainer caught between two jobs, and one
    that fails every job at once."""

    def job(n: int, **changes: object) -> dict:
        """Job n, for shard n, which nobody has claimed since it was queued at 50 seconds."""
        waiting = {
            "id": n,
            "base_model": MODEL,
            "shard_id": n,
            "kind": "warm",
            "state": "pending",
            "created_at": 50.0,
            "worker_id": None,
            "lease_expires_at": None,
            "attempts": 0,
            "error": None,
            "retry_at": None,
        }
        return {**waiting, **changes}

    def poll(now: float, jobs: list[dict]) -> dict:
        return {"now": now, "active_models": [MODEL, other], "shards": [], "jobs": jobs}

    def again(attempt: int, when: str) -> str:
        return f"{MODEL} shard 1: training failed at attempt {attempt}, and warm job 1 tries it again {when}"

    other = "gemma-4-e2b-it"
    new = job(1, created_at=95.0)
    failed = job(1, attempts=3, error="no disk", retry_at=96.0)
    requeued = job(1, created_at=95.0, attempts=1, error="lease expired")
    too_big = job(1, created_at=95.0, attempts=1, error="OutOfMemoryError: CUDA out of memory.")
    no_ram = job(1, created_at=95.0, attempts=1, error="RuntimeError: DefaultCPUAllocator: can't allocate memory")
    refused = job(1, state="discarded", attempts=1, error="a fact in this shard was deleted")
    held = job(2, state="running", worker_id="w2", lease_expires_at=130.0, attempts=1)
    lost = {**held, "lease_expires_at": 99.0}
    endless = {**held, "lease_expires_at": None}
    done = {**held, "state": "done", "lease_expires_at": None}
    elsewhere = {**held, "base_model": other}
    nobody = f"{MODEL}: jobs are waiting and no trainer takes them"
    silent = f"{MODEL} shard 2: w2 went silent during warm job 2"

    cases = [
        ("a job that nobody takes", [job(1)], [job(1)], [nobody]),
        ("the same at the first poll", None, [job(1)], []),
        ("a job that has waited for six seconds", [new], [new], []),
        ("a failed job whose delay ended five seconds ago", [failed], [failed], [again(3, "after ")]),
        (
            "a job whose lease ran out, back in the queue",
            [requeued],
            [requeued],
            [again(1, "when a trainer is free. Last error: lease expired")],
        ),
        (
            "a job that the card has too little memory for",
            [too_big],
            [too_big],
            [again(1, "when a trainer is free. The trainer needs less memory with recompute_every = 1")],
        ),
        (
            "a job that the computer has too little memory for",
            [no_ram],
            [no_ram],
            [again(1, "when a trainer is free. The trainer needs less memory with recompute_every = 1")],
        ),
        ("a job whose result was refused", [refused], [refused], []),
        ("a trainer at work on another shard", [job(1), held], [job(1), held], []),
        ("a trainer whose lease never runs out", [job(1), endless], [job(1), endless], []),
        ("a trainer between two jobs", [job(1), held], [job(1), done], []),
        (
            "a trainer that fails every job at once",
            [job(1), job(3)],
            [job(1, attempts=1, error="no disk", retry_at=102.0), job(3)],
            [again(1, "after ")],
        ),
        (
            "a trainer that fails a job queued since the last poll",
            [job(3)],
            [job(1, attempts=1, error="no disk", retry_at=102.0), job(3)],
            [again(1, "after ")],
        ),
        ("a trainer for another model", [job(1), elsewhere], [job(1), elsewhere], [nobody]),
        ("a trainer for another model that begins a job", [job(1)], [job(1), elsewhere], [nobody]),
        ("a server that came back with an empty ledger", [job(1)], [], []),
        ("a trainer that died", [held], [lost], [silent]),
        ("a trainer that died while a job waits", [job(1), lost], [job(1), lost], [nobody, silent]),
        ("a trainer that died after a failed job", [failed], [failed, lost], [silent, again(3, "after ")]),
    ]
    for name, before, after, want in cases:
        prev = None if before is None else poll(100.0, before)
        lines = page.evaluate("([a, b]) => window.weightdb.trouble(a, b)", [prev, poll(101.0, after)])
        ok = len(lines) == len(want) and all(line.startswith(w) for w, line in zip(want, lines, strict=True))
        checks.expect(ok, f"trouble: {name} -> {lines}")

    def stuck(why: str) -> list[str]:
        shard = {"base_model": MODEL, "shard_id": 3, "live_version": None, "ready_version": 1, "load_error": why}
        return page.evaluate("(b) => window.weightdb.trouble(null, b)", {**poll(101.0, []), "shards": [shard]})

    [line] = stuck("version 1: FileNotFoundError: No such file or directory: shards/x")
    checks.expect(line.startswith(f"{MODEL}: a new version of shard 3"), f"trouble: a trainer elsewhere -> {line}")
    checks.expect(stuck("version 1: ValueError: truncated") == [], "trouble: a damaged file says nothing of folders")


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
