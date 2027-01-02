"""The dashboard's routes: GET /ui serves the page, GET /results serves the bench summary,
and both are gone when the server runs with the dashboard off."""

import json
import re
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import weightdb  # noqa: E402
from weightdb.api.server import create_app  # noqa: E402
from weightdb.api.ui import PAGE_FILES, UI_ROOT, add_ui  # noqa: E402
from weightdb.ledger.memory import MemoryLedger  # noqa: E402
from weightdb.serve.fake import FakeGenerator  # noqa: E402

MODEL = "qwen3-1.7b"
SUMMARY = [
    {
        "system": "ledger-oracle",
        "workload": "A",
        "asks": 20,
        "writes": 5,
        "accuracy": 0.95,
        "ask_latency_ms": {"p50": 1.2, "p95": 3.4, "max": 9.9},
        "catch_up": "eager",
        "timing_dependent": False,
    }
]


@pytest.fixture
def ledger(clock):
    return MemoryLedger(num_shards=4, active_models=(MODEL,), clock=clock)


def client_for(ledger, **options):
    return TestClient(create_app(ledger, FakeGenerator(ledger), **options))


@pytest.mark.parametrize("path", ["/ui", "/ui/"])
def test_ui_serves_the_page_without_a_redirect(ledger, path):
    r = client_for(ledger).get(path, follow_redirects=False)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<title>WeightDB</title>" in r.text


@pytest.mark.parametrize("stand_in", [False, True])
def test_state_says_whether_a_stand_in_answers(ledger, stand_in):
    """The dashboard shows its demo notice on this."""
    assert client_for(ledger, stand_in=stand_in).get("/state").json()["stand_in"] is stand_in


def test_the_pages_files_ride_in_the_package(ledger):
    """So a wheel ships them: a server installed from one has no checkout to read."""
    assert UI_ROOT.is_relative_to(Path(weightdb.__file__).parent)
    for name in PAGE_FILES:
        assert (UI_ROOT / name).is_file(), name


@pytest.mark.parametrize(
    "path", ["/ui/__init__.py", "/ui/nothing.js", "/ui/../../pyproject.toml", "/ui/sub/app.js"]
)
def test_ui_serves_nothing_but_the_pages_own_files(ledger, path):
    assert client_for(ledger).get(path, follow_redirects=False).status_code == 404


@pytest.mark.parametrize(("path", "kind"), [("/ui/app.js", "javascript"), ("/ui/style.css", "text/css")])
def test_ui_serves_the_pages_own_files(ledger, path, kind):
    r = client_for(ledger).get(path)
    assert r.status_code == 200
    assert kind in r.headers["content-type"]
    assert r.text.strip()


def test_the_page_asks_for_nothing_off_this_machine(ledger):
    """No build step and no CDN, so the dashboard works offline."""
    client = client_for(ledger)
    page = client.get("/ui").text
    for path in re.findall(r'(?:src|href)="([^"]+)"', page):
        assert path.startswith("/ui/"), path
        assert client.get(path).status_code == 200
    for name in ("index.html", "app.js", "style.css"):
        text = (UI_ROOT / name).read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text, name


def test_a_token_typed_into_the_page_stays_out_of_its_url(ledger):
    """A form that no script takes over is sent as a URL, with every field in it that has a name."""
    [field] = re.findall(r'<input id="token"[^>]*>', client_for(ledger).get("/ui").text)
    assert 'type="password"' in field and "name=" not in field


def test_results_serves_the_file_the_server_was_given(ledger, tmp_path):
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(SUMMARY), encoding="utf-8")
    r = client_for(ledger, results=path).get("/results")
    assert r.status_code == 200
    assert r.json() == SUMMARY


@pytest.mark.parametrize("contents", [None, "[{half a run", "", '{"runs": []}', "4"])
def test_results_is_503_while_the_file_cannot_be_read(ledger, tmp_path, contents):
    """One that is not there, one caught mid-rewrite by a bench run, and one that is some
    other file: nothing the page can chart, and nothing it should give up on either."""
    path = tmp_path / "summary.json"
    if contents is not None:
        path.write_text(contents, encoding="utf-8")
    r = client_for(ledger, results=path).get("/results")
    assert r.status_code == 503
    assert isinstance(r.json()["detail"], str)


def test_results_is_404_when_the_server_exposes_none(ledger):
    """404, not 503: no file was named, so there is nothing to wait for."""
    r = client_for(ledger).get("/results")
    assert r.status_code == 404


@pytest.mark.parametrize("path", ["/ui", "/ui/app.js", "/ui/style.css", "/results"])
def test_the_dashboard_can_be_turned_off(ledger, path):
    client = client_for(ledger, ui=False)
    assert client.get(path).status_code == 404
    assert client.get("/state").status_code == 200


def test_a_missing_page_says_how_to_run_without_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="--no-ui"):
        add_ui(FastAPI(), root=tmp_path)
