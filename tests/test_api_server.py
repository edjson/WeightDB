"""The HTTP API over MemoryLedger and FakeGenerator, driven through FastAPI's TestClient."""

import asyncio
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from weightdb.api.read import answer  # noqa: E402
from weightdb.api.schemas import MAX_BODY_BYTES  # noqa: E402
from weightdb.api.server import create_app, main  # noqa: E402
from weightdb.index import HashEmbedder  # noqa: E402
from weightdb.ledger.memory import MemoryLedger  # noqa: E402
from weightdb.ledger.sqlite import SQLiteLedger  # noqa: E402
from weightdb.prompts import teacher_messages  # noqa: E402
from weightdb.router import TopicCheck  # noqa: E402
from weightdb.serve.fake import UNKNOWN, FakeGenerator, FakeWorker, swap_in_ready  # noqa: E402
from weightdb.shards import shard_for, shard_path  # noqa: E402
from weightdb.train.fake import fake_train_shard  # noqa: E402
from weightdb.train.runner import run_once  # noqa: E402
from weightdb.types import MAX_LENGTH  # noqa: E402

MODEL = "qwen3-1.7b"
SHARDS = 4
ADA = {"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"}
Q_BORN = "What is the birthplace of Ada Lovelace?"


@pytest.fixture
def ledger(clock):
    return MemoryLedger(num_shards=SHARDS, active_models=(MODEL,), clock=clock)


def client_for(ledger, **options):
    return TestClient(create_app(ledger, FakeGenerator(ledger), **options))


@pytest.fixture
def client(ledger):
    return client_for(ledger)


def train_and_swap(ledger, root):
    """Run every waiting job, as the trainer would, then swap in what it recorded."""
    while run_once(ledger, "w", train=fake_train_shard, root=root) is not None:
        pass
    swap_in_ready(ledger)


def ask(client, question, **body):
    r = client.post("/ask", json={"question": question, **body})
    assert r.status_code == 200, r.text
    return r.json()


def test_insert_then_get_returns_the_row(client):
    r = client.post("/facts", json=ADA)
    assert r.status_code == 201
    fact = r.json()
    assert fact == {
        **ADA,
        "id": fact["id"],
        "shard_id": shard_for("Ada Lovelace", SHARDS),
        "created_at": fact["created_at"],
        "deleted_at": None,
        "replaced_by": None,
    }
    assert client.get(f"/facts/{fact['id']}").json() == fact


def test_update_ends_the_old_row_and_returns_the_new_one(client):
    old = client.post("/facts", json=ADA).json()
    r = client.put(f"/facts/{old['id']}", json={"object": "Marylebone"})
    assert r.status_code == 200
    new = r.json()
    assert (new["subject"], new["relation"], new["object"]) == ("Ada Lovelace", "birthplace", "Marylebone")
    ended = client.get(f"/facts/{old['id']}").json()
    assert ended["replaced_by"] == new["id"]
    assert ended["deleted_at"] is not None


def test_delete_returns_the_ended_row_which_stays_readable(client):
    fact = client.post("/facts", json=ADA).json()
    r = client.delete(f"/facts/{fact['id']}")
    assert r.status_code == 200
    assert r.json()["deleted_at"] is not None
    assert client.get(f"/facts/{fact['id']}").json() == r.json()
    assert client.get("/facts").json() == []


def test_list_filters_by_subject_relation_and_shard(client):
    a = client.post("/facts", json=ADA).json()
    b = client.post("/facts", json={**ADA, "relation": "field", "object": "mathematics"}).json()
    c = client.post("/facts", json={"subject": "Alan Turing", "relation": "field", "object": "logic"}).json()

    def ids(**params):
        r = client.get("/facts", params=params)
        assert r.status_code == 200
        return [f["id"] for f in r.json()]

    assert ids() == [a["id"], b["id"], c["id"]]
    assert ids(subject="ada  LOVELACE") == [a["id"], b["id"]]
    assert ids(relation="field") == [b["id"], c["id"]]
    assert ids(subject="Ada Lovelace", relation="field") == [b["id"]]
    assert ids(shard_id=c["shard_id"]) == [f["id"] for f in (a, b, c) if f["shard_id"] == c["shard_id"]]


def test_list_searches_every_part_of_a_fact(client):
    a = client.post("/facts", json=ADA).json()
    b = client.post("/facts", json={**ADA, "relation": "field", "object": "mathematics"}).json()
    c = client.post("/facts", json={"subject": "Alan Turing", "relation": "field", "object": "logic"}).json()

    def found(search, **params):
        r = client.get("/facts", params={"search": search, **params})
        assert r.status_code == 200
        return [f["id"] for f in r.json()]

    assert found("LOVE") == [a["id"], b["id"]]
    assert found("field") == [b["id"], c["id"]]
    assert found("logic") == [c["id"]]
    assert found("maths") == []
    assert found("field  ada") == [b["id"]], "every word, in any order"
    assert found("100%") == found("_") == [], "nothing is a wildcard"
    assert found("field", subject="Alan Turing") == [c["id"]]
    assert found("field", limit=1) == [c["id"]]


def test_list_keeps_the_newest_up_to_a_limit(client):
    ids = [client.post("/facts", json={**ADA, "relation": f"r{n}"}).json()["id"] for n in range(3)]
    for limit, want in ((1, ids[2:]), (2, ids[1:]), (3, ids), (9, ids)):
        assert [f["id"] for f in client.get("/facts", params={"limit": limit}).json()] == want


def test_list_as_of_shows_the_past(client, clock):
    old = client.post("/facts", json=ADA).json()
    clock.advance(10)
    new = client.put(f"/facts/{old['id']}", json={"object": "Marylebone"}).json()
    clock.advance(10)
    client.delete(f"/facts/{new['id']}")

    def objects(as_of=None):
        params = {} if as_of is None else {"as_of": as_of}
        return [f["object"] for f in client.get("/facts", params=params).json()]

    assert objects(old["created_at"] - 1) == []
    assert objects(old["created_at"]) == ["London"]
    assert objects(new["created_at"]) == ["Marylebone"]
    assert objects() == []


@pytest.mark.parametrize(
    ("method", "path"),
    [(method, f"/facts/{fact_id}") for method in ("GET", "PUT", "DELETE") for fact_id in (99, 2**63)],
)
def test_no_such_fact_is_404(client, method, path):
    r = client.request(method, path, json={"object": "x"} if method == "PUT" else None)
    assert r.status_code == 404
    assert isinstance(r.json()["detail"], str)


def test_ended_fact_cannot_change_again(client):
    fact = client.post("/facts", json=ADA).json()
    client.delete(f"/facts/{fact['id']}")
    assert client.delete(f"/facts/{fact['id']}").status_code == 404
    assert client.put(f"/facts/{fact['id']}", json={"object": "x"}).status_code == 404


def test_duplicate_subject_and_relation_is_409(client):
    client.post("/facts", json=ADA)
    r = client.post("/facts", json={**ADA, "subject": "ada   lovelace", "object": "Paris"})
    assert r.status_code == 409
    assert isinstance(r.json()["detail"], str)
    assert len(client.get("/facts").json()) == 1


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/facts", {"subject": "A", "relation": "r"}),
        ("POST", "/facts", {**ADA, "subject": "   "}),
        ("POST", "/facts", {**ADA, "extra": 1}),
        ("POST", "/facts", {**ADA, "subject": "\x1f"}),
        ("POST", "/facts", {**ADA, "relation": " \x1c\x1d "}),
        ("PUT", "/facts/1", {"object": "\x1e"}),
        ("PUT", "/facts/1", {"object": ""}),
        ("GET", "/facts/one", None),
        ("GET", f"/facts?shard_id={SHARDS}", None),
        ("GET", "/facts?shard_id=-1", None),
        ("GET", "/facts?as_of=yesterday", None),
        ("GET", "/facts?as_of=nan", None),
        ("GET", "/facts?as_of=inf", None),
        ("GET", "/facts?as_of=-inf", None),
        ("GET", "/facts?subject=", None),
        ("GET", "/facts?search=", None),
        ("GET", "/facts?limit=0", None),
        ("POST", "/ask", {"question": ""}),
        ("POST", "/ask", {"question": "Who?", "max_new_tokens": 0}),
        ("POST", "/ask", {"question": "Who?", "base_model": "no-such-model"}),
        ("POST", "/ask", {"question": "Who?", "subject": ""}),
        ("POST", "/ask", {"question": "\x1f\n"}),
    ],
)
def test_bad_body_or_parameters_are_422(client, method, path, body):
    client.post("/facts", json=ADA)
    r = client.request(method, path, json=body)
    assert r.status_code == 422, r.text
    assert "detail" in r.json()


def test_a_body_that_is_not_declared_as_json_is_422(client):
    """A browser can send such a body to localhost for a page of another site. FastAPI before 0.132 read
    one without a declared type as JSON, so the page could insert a fact."""
    body = b'{"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"}'
    for headers in ({}, {"content-type": "text/plain"}):
        assert client.post("/facts", content=body, headers=headers).status_code == 422
    assert client.get("/facts").json() == []


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/facts", b'{"subject": "Ada\\ud800", "relation": "r", "object": "o"}'),
        ("/ask", b'{"question": "Who?\\udc00"}'),
    ],
)
def test_a_lone_surrogate_is_422(client, path, body):
    r = client.post(path, content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], list)


@pytest.mark.parametrize(
    ("method", "path", "body", "name", "limit"),
    [
        ("POST", "/facts", ADA, "subject", 500),
        ("POST", "/facts", ADA, "relation", 500),
        ("POST", "/facts", ADA, "object", 1000),
        ("PUT", "/facts/1", {}, "object", 1000),
        ("POST", "/ask", {}, "question", 2000),
    ],
)
def test_a_text_over_its_limit_is_422_and_names_the_field(client, method, path, body, name, limit):
    client.post("/facts", json={**ADA, "relation": "field"})  # row 1, for the update
    r = client.request(method, path, json={**body, name: "x" * (limit + 1)})
    assert r.status_code == 422
    [error] = r.json()["detail"]
    assert error["loc"] == ["body", name] and f"at most {limit} characters" in error["msg"]
    assert client.request(method, path, json={**body, name: f" {'x' * limit} "}).is_success


def test_ask_with_a_subject_longer_than_a_new_one_may_be_reaches_its_shard(
    client, ledger, monkeypatch, tmp_path
):
    old = "Ada " * 150 + "Lovelace"
    with monkeypatch.context() as before:
        before.setitem(MAX_LENGTH, "subject", len(old))
        ledger.insert_fact(old, "birthplace", "London")
    train_and_swap(ledger, tmp_path)
    a = ask(client, "Where was she born?", subject=old)
    assert (a["source"], a["subject"], a["shard_id"]) == ("shard", old, shard_for(old, SHARDS))


def test_the_api_description_says_that_a_subject_only_picks_the_shard(client):
    fields = client.get("/openapi.json").json()["components"]["schemas"]["AskIn"]["properties"]
    assert "sees the question alone" in fields["subject"]["description"]


def post(client, path, body, content_type="application/json"):
    """POST the bytes of `body` as they are, which json= would not do."""
    return client.post(path, content=body, headers={"content-type": content_type})


def test_a_body_over_the_limit_is_413_and_not_stored(client):
    fact = b'{"subject": "Ada", "relation": "r", "object": "o"}'
    r = post(client, "/facts", fact.ljust(65_537))
    assert (r.status_code, r.json()["detail"]) == (413, "the body must have at most 65536 bytes")
    assert client.get("/facts").json() == []
    assert post(client, "/facts", fact.ljust(65_536)).status_code == 201


def test_a_body_in_chunks_without_a_length_is_read_only_up_to_the_limit(ledger):
    app, read = create_app(ledger, FakeGenerator(ledger)), 0

    async def with_a_long_body(scope, receive, send):
        async def next_chunk():
            nonlocal read
            read += 1000
            return {"type": "http.request", "body": b" " * 1000, "more_body": read < 10_000_000}

        await app(scope, next_chunk, send)

    r = post(TestClient(with_a_long_body), "/facts", iter([]))
    assert r.status_code == 413 and "content-length" not in r.request.headers
    assert read <= MAX_BODY_BYTES + 1000


def test_the_longest_fact_fits_into_a_body_with_every_character_escaped(client):
    char = r"\ud83d\ude00"  # one character, and the longest escape
    fields = ", ".join(f'"{name}": "{char * n}"' for name, n in MAX_LENGTH.items())
    assert post(client, "/facts", "{" + fields + "}").status_code == 201


@pytest.mark.parametrize("value", [b"NaN", b"Infinity", b"-1e400", b"[NaN]"])
def test_a_number_that_json_cannot_echo_is_422_and_names_the_field(client, value):
    r = post(client, "/ask", b'{"question": %b}' % value)
    assert r.status_code == 422
    assert [e["loc"] for e in r.json()["detail"]] == [["body", "question"]]


def test_bytes_that_are_neither_json_nor_utf_8_are_422(client):
    assert post(client, "/ask", b"caf\xe9", content_type="text/plain").status_code == 422


@pytest.mark.parametrize("depth", [1500, 30_000])  # too deep to echo, and too deep to read
def test_a_deeply_nested_body_is_422(client, depth):
    assert post(client, "/ask", b'{"question": %b}' % (b"[" * depth + b"]" * depth)).status_code == 422


def test_a_mistake_in_the_json_is_422_and_says_where(client):
    r = post(client, "/ask", b'{"question": }')
    [error] = r.json()["detail"]
    assert (r.status_code, error["type"], error["loc"]) == (422, "json_invalid", ["body", 13])


@pytest.mark.parametrize(
    ("value", "why"),
    [
        (b'"caf\xe9"', "the body must be UTF-8 text"),
        (b"9" * 5000, "the body has a number with too many digits"),
    ],
    ids=["latin-1", "5000 digits"],
)
def test_a_body_that_python_cannot_read_is_422_and_says_why(client, value, why):
    r = post(client, "/ask", b'{"question": %b}' % value)
    assert (r.status_code, r.json()["detail"]) == (422, why)


@pytest.mark.parametrize(
    ("path", "body", "name"),
    [
        ("/facts", b'{"subject": "Ada", "relation": "r", "object": "London", "object": "Paris"}', "object"),
        ("/ask", b'{"question": "Who?", "\\u0071uestion": "Where?"}', "question"),
        ("/ask", b'{"\\ud800": 1, "\\ud800": 2}', "\\ud800"),  # a name that UTF-8 cannot hold
    ],
)
def test_a_field_given_twice_is_422_and_named(client, path, body, name):
    r = post(client, path, body)
    assert (r.status_code, r.json()["detail"]) == (422, f"the body gives the field '{name}' twice")
    assert client.get("/facts").json() == []


def test_ask_uses_the_live_shard_version(client, ledger, tmp_path):
    client.post("/facts", json=ADA)
    before = ask(client, Q_BORN)
    assert (before["source"], before["text"], before["version"]) == ("base", UNKNOWN, None)

    train_and_swap(ledger, tmp_path)
    a = ask(client, Q_BORN)
    assert (a["source"], a["text"], a["subject"], a["version"]) == ("shard", "London", "Ada Lovelace", 1)
    assert a["shard_id"] == shard_for("Ada Lovelace", SHARDS)
    assert a["base_model"] == MODEL


def test_ask_says_whether_the_token_limit_cut_the_answer(ledger, tmp_path):
    from dataclasses import replace

    class Limited(FakeGenerator):
        """Takes a word for a token."""

        def generate(self, *args, max_new_tokens=64, **kwargs):
            g = super().generate(*args, **kwargs)
            words = g.text.split()
            return replace(g, text=" ".join(words[:max_new_tokens]), cut=len(words) > max_new_tokens)

    client = TestClient(create_app(ledger, Limited(ledger)))
    client.post("/facts", json={**ADA, "object": "London, in the year 1815"})
    train_and_swap(ledger, tmp_path)
    a = ask(client, Q_BORN, max_new_tokens=3)
    assert (a["text"], a["cut"]) == ("London, in the", True)
    a = ask(client, Q_BORN)
    assert (a["text"], a["cut"]) == ("London, in the year 1815", False)


def test_ask_with_subject_routes_by_it(client, ledger, tmp_path):
    client.post("/facts", json=ADA)
    train_and_swap(ledger, tmp_path)
    question = "Where was she born? birthplace"

    unrouted = ask(client, question)
    assert (unrouted["source"], unrouted["subject"], unrouted["shard_id"]) == ("base", None, None)
    oracle = ask(client, question, subject="Ada Lovelace")
    assert (oracle["source"], oracle["subject"]) == ("shard", "Ada Lovelace")
    assert oracle["shard_id"] == shard_for("Ada Lovelace", SHARDS)


def test_delete_sends_questions_to_the_fallback_without_the_deleted_fact(client, ledger, tmp_path):
    born = client.post("/facts", json=ADA).json()
    client.post("/facts", json={**ADA, "relation": "field", "object": "mathematics"})
    train_and_swap(ledger, tmp_path)
    client.delete(f"/facts/{born['id']}")

    a = ask(client, Q_BORN)
    assert (a["source"], a["text"], a["version"]) == ("fallback", UNKNOWN, None)
    assert ask(client, "What is the field of Ada Lovelace?")["text"] == "mathematics"


def test_fallback_dirty_answers_an_untrained_shard_from_the_ledger(ledger):
    client = client_for(ledger, fallback_dirty=True)
    client.post("/facts", json=ADA)
    a = ask(client, Q_BORN)
    assert (a["source"], a["text"]) == ("fallback", "London")


WORLD = {"subject": "The World", "relation": "genre", "object": "jazz"}
Q_ELSE = "What is the largest country in the world?"


def test_a_topic_check_leaves_a_question_about_something_else_to_the_base_model(ledger, tmp_path):
    ledger.insert_fact(**WORLD)
    train_and_swap(ledger, tmp_path)
    client = client_for(ledger, topic_check=TopicCheck(HashEmbedder(), 0.3))
    a = ask(client, Q_ELSE)
    assert (a["source"], a["subject"], a["shard_id"]) == ("base", None, None)
    a = ask(client, "What is the genre of The World?")
    assert (a["source"], a["subject"], a["text"]) == ("shard", "The World", "jazz")
    assert ask(client, Q_ELSE, subject="The World")["source"] == "shard"  # oracle routing


@pytest.fixture
def start(monkeypatch):
    """Runs the server's command with the options given, up to the moment it would serve."""
    monkeypatch.setattr("uvicorn.run", lambda app, **_: None)

    def run(*options):
        monkeypatch.setattr(sys, "argv", ["server", *map(str, options)])
        return main()

    return run


def test_a_model_given_twice_is_refused_and_leaves_no_ledger_file(start, tmp_path, capsys):
    db = tmp_path / "ledger.sqlite"
    with pytest.raises(SystemExit) as exited:
        start("--db", db, "--generator", "fake", "--model", MODEL, "--model", MODEL)
    assert exited.value.code == 2 and f"--model {MODEL} is given more than once" in capsys.readouterr().err
    assert not db.exists()


def unreachable(*args, **kwargs):
    raise OSError("cannot reach the model")


def test_a_start_that_cannot_load_a_model_makes_no_ledger_file(start, tmp_path, monkeypatch):
    """The file would keep the settings of that start and refuse others."""
    monkeypatch.setattr("weightdb.serve.worker.LoraGenerator.base", unreachable)
    monkeypatch.setattr("weightdb.api.server.HFEmbedder", unreachable)
    db = tmp_path / "ledger.sqlite"
    for options in (["--num-shards", 4], ["--generator", "fake", "--embedder", "bge-small"]):
        with pytest.raises(OSError, match="cannot reach"):
            start("--db", db, *options)
        assert not db.exists()
    assert start("--db", db, "--num-shards", 8, "--generator", "fake") == 0


def test_an_empty_file_does_not_keep_the_settings_of_a_start_that_failed(start, tmp_path, monkeypatch):
    """Tools that open a database by a name that does not exist yet leave one."""
    monkeypatch.setattr("weightdb.api.server.HFEmbedder", unreachable)
    db = tmp_path / "ledger.sqlite"
    db.touch()
    with pytest.raises(OSError, match="cannot reach"):
        start("--db", db, "--num-shards", 4, "--generator", "fake", "--embedder", "bge-small")
    assert db.stat().st_size == 0
    assert start("--db", db, "--num-shards", 8, "--generator", "fake") == 0


def test_the_server_loads_the_models_that_the_ledger_file_has_or_will_have(start, tmp_path, monkeypatch):
    monkeypatch.setattr("weightdb.serve.swap.SwapWatcher.start", lambda self: None)  # loads them too, but late
    loaded = set()
    monkeypatch.setattr("weightdb.serve.worker.LoraGenerator.base", lambda self, model: loaded.add(model))
    other = "llama-3.2-1b-instruct"
    old, new, named = (tmp_path / f"{name}.sqlite" for name in ("old", "new", "named"))
    SQLiteLedger(old, active_models=(other,)).close()
    for db, *options in ([old], [new], [named, "--model", other]):
        loaded.clear()
        assert start("--db", db, *options) == 0
        with SQLiteLedger(db) as ledger:
            assert loaded == set(ledger.active_models)


def test_a_ledger_that_cannot_be_opened_or_made_is_refused_before_anything_loads(
    start, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr("weightdb.serve.worker.LoraGenerator.base", unreachable)
    monkeypatch.setattr("weightdb.api.server.HFEmbedder", unreachable)
    SQLiteLedger(tmp_path / "four.sqlite", num_shards=4).close()

    def refusal(*options):
        with pytest.raises(SystemExit) as exited:
            start(*options, "--embedder", "bge-small")
        assert exited.value.code == 2
        return capsys.readouterr().err

    refused = refusal("--db", tmp_path / "four.sqlite", "--num-shards", 8)
    assert "with num_shards=4, not 8" in refused and "leave it out, or name a new file" in refused
    typo = tmp_path / "typo" / "ledger.sqlite"
    assert f"there is no folder {typo.parent}" in refusal("--db", typo)
    monkeypatch.setattr("os.access", lambda path, mode: False)  # root may write anywhere
    assert f"cannot write to the folder {tmp_path}" in refusal("--db", tmp_path / "ledger.sqlite")


@pytest.mark.parametrize("cache_size, said", [(19, True), (20, False)])
def test_the_server_says_so_when_its_cache_cannot_hold_every_live_shard(
    start, tmp_path, caplog, cache_size, said
):
    models = "--model", MODEL, "--model", "llama-3.2-1b-instruct"
    start("--db", tmp_path / "ledger.sqlite", "--generator", "fake", *models, "--cache-size", cache_size)
    assert ("--cache-size 21 keeps them all" in caplog.text) == said


def test_the_server_checks_topics_only_when_given_an_embedder_with_the_cut_of_its_model(
    one_cosine, tmp_path, monkeypatch
):
    monkeypatch.setattr("weightdb.api.server.HFEmbedder", one_cosine)
    served = []

    def ask_instead_of_serving(app, **_):
        loaded = one_cosine.loaded  # before the first question, which would wait for it
        client = TestClient(app)
        client.post("/facts", json=WORLD)
        served.append((loaded, ask(client, Q_ELSE)["subject"]))

    monkeypatch.setattr("uvicorn.run", ask_instead_of_serving)
    checked = ["--embedder", "bge-small"]
    for run, (cosine, flags) in enumerate([(0.41, []), (0.41, checked), (0.43, checked)]):
        one_cosine.cosine = cosine
        argv = ["server", "--db", str(tmp_path / f"{run}.sqlite"), "--generator", "fake", *flags]
        monkeypatch.setattr(sys, "argv", argv)
        assert main() == 0
    assert served == [(False, "The World"), (True, None), (True, "The World")]


def test_a_file_that_the_ledger_refuses_ends_the_start_with_one_line(tmp_path, monkeypatch, capsys):
    db, copy = tmp_path / "ledger.sqlite", tmp_path / "copy.sqlite"
    with SQLiteLedger(db):
        copy.write_bytes(db.read_bytes())  # without the -wal file, which has the settings
    monkeypatch.setattr("uvicorn.run", lambda app, **_: None)
    monkeypatch.setattr(sys, "argv", ["server", "--db", str(copy), "--generator", "fake"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2
    assert f"error: {copy} holds neither settings" in capsys.readouterr().err.splitlines()[-1]


def test_state_shows_shards_and_open_jobs(client):
    fact = client.post("/facts", json=ADA).json()
    r = client.get("/state")
    assert r.status_code == 200
    state = r.json()
    assert (state["active_models"], state["num_shards"]) == ([MODEL], SHARDS)
    assert [(s["base_model"], s["shard_id"]) for s in state["shards"]] == [(MODEL, i) for i in range(SHARDS)]
    [job] = state["jobs"]
    assert (job["shard_id"], job["kind"], job["state"]) == (fact["shard_id"], "warm", "pending")

    client.delete(f"/facts/{fact['id']}")
    state = client.get("/state").json()
    shard = state["shards"][fact["shard_id"]]
    assert (shard["quarantined"], shard["pending"], shard["dirty"]) == (True, "cold", True)


def test_state_shows_open_jobs_and_only_the_most_recent_finished(ledger, tmp_path):
    client = client_for(ledger, recent_jobs=2)
    fact = client.post("/facts", json=ADA).json()
    for obj in ("a", "b", "c"):
        train_and_swap(ledger, tmp_path)
        fact = client.put(f"/facts/{fact['id']}", json={"object": obj}).json()
    jobs = client.get("/state").json()["jobs"]
    assert [j["state"] for j in jobs] == ["done", "done", "pending"]
    assert [j["id"] for j in jobs] == sorted(j["id"] for j in jobs)
    assert len(ledger.jobs()) == 4


def test_writes_and_questions_at_once(client):
    subjects = [f"Person {i}" for i in range(16)]

    def write_then_ask(subject):
        posted = client.post("/facts", json={"subject": subject, "relation": "home", "object": "Oslo"})
        return posted.status_code, ask(client, f"What is the home of {subject}?", subject=subject)["subject"]

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(write_then_ask, subjects))
    assert results == [(201, s) for s in subjects]
    assert sorted(f["subject"] for f in client.get("/facts").json()) == sorted(subjects)


TIMEOUT = 30


class Held(FakeGenerator):
    """Keeps every question that has a thread until `release` is set."""

    def __init__(self, ledger):
        super().__init__(ledger)
        self.asked, self.release = threading.Semaphore(0), threading.Event()

    def generate(self, messages, **options):
        self.asked.release()
        assert self.release.wait(TIMEOUT)
        return super().generate(messages, **options)

    def wait_for(self, n):
        assert all(self.asked.acquire(timeout=TIMEOUT) for _ in range(n))


def test_a_delete_does_not_wait_behind_the_questions(ledger):
    fact, held = ledger.insert_fact(**ADA), Held(ledger)
    app, sent = create_app(ledger, held), threading.Semaphore(0)

    async def counting(scope, receive, send):
        if scope.get("path") == "/ask":
            sent.release()
        await app(scope, receive, send)

    # As a context manager, so all requests share one event loop and its threads, as in a server.
    with TestClient(counting) as client, ThreadPoolExecutor(51) as pool:
        try:
            questions = [pool.submit(ask, client, Q_BORN) for _ in range(50)]
            assert all(sent.acquire(timeout=TIMEOUT) for _ in questions)
            held.wait_for(2)
            deleted = pool.submit(client.delete, f"/facts/{fact.id}").result(TIMEOUT / 3)
            assert deleted.status_code == 200
            time.sleep(0.3)
        finally:
            held.release.set()
        answers = [q.result(TIMEOUT) for q in questions]
    assert min(a["latency_ms"] for a in answers) > 100  # the time in line counts
    # Two had the model when the delete landed. The others looked at the ledger after it.
    assert sum(a["asked_at"] < deleted.json()["deleted_at"] for a in answers) == 2


def test_the_log_says_where_an_answer_came_from_but_not_what_was_asked(ledger, tmp_path, caplog):
    ledger.insert_fact(**ADA)
    train_and_swap(ledger, tmp_path)
    client = client_for(ledger)
    with caplog.at_level("INFO", logger="weightdb.api.server"):
        answered = ask(client, Q_BORN)
    [line] = [r.getMessage() for r in caplog.records if r.name == "weightdb.api.server"]
    assert line.startswith(f"{MODEL} answered from shard, shard {answered['shard_id']}, version 1, in ")
    assert "Lovelace" not in line and "birthplace" not in line


@pytest.mark.parametrize("models", [(MODEL,), (MODEL, "gemma-4-e2b-it")])
def test_a_question_beyond_the_end_of_the_line_gets_a_503(models):
    held = Held(ledger := MemoryLedger(num_shards=SHARDS, active_models=models))
    client = TestClient(create_app(ledger, held, max_waiting=len(models) - 1))  # one place short of one each
    with ThreadPoolExecutor(2) as pool:
        try:
            first = [pool.submit(ask, client, Q_BORN) for _ in range(2)]
            held.wait_for(2)
            r = client.post("/ask", json={"question": Q_BORN})
            assert (r.status_code, r.json()["detail"]) == (503, f"0 questions are already waiting for {MODEL}")
        finally:
            held.release.set()
        assert [q.result(TIMEOUT)["source"] for q in first] == ["base", "base"]
    assert ask(client, Q_BORN)["source"] == "base"


def test_each_base_model_has_a_line_of_its_own():
    models = (MODEL, MODEL, "gemma-4-e2b-it")
    held = Held(ledger := MemoryLedger(num_shards=SHARDS, active_models=models[1:]))
    client = TestClient(create_app(ledger, held, max_waiting=0))
    with ThreadPoolExecutor(3) as pool:
        try:
            asked = [pool.submit(ask, client, Q_BORN, base_model=m) for m in models]
            held.wait_for(3)
        finally:
            held.release.set()
        assert [q.result(TIMEOUT)["base_model"] for q in asked] == list(models)


def test_a_question_that_gets_no_thread_gives_its_place_back(ledger, monkeypatch):
    start, refusals = threading.Thread.start, iter(range(3))

    def refusing(thread):
        if thread.name.startswith("ask-") and next(refusals, None) is not None:
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", refusing)
    app = create_app(ledger, FakeGenerator(ledger), max_waiting=0)  # so two places
    client = TestClient(app, raise_server_exceptions=False)
    assert [client.post("/ask", json={"question": Q_BORN}).status_code for _ in range(4)] == [500, 500, 500, 200]


async def left_waiting(app, *, stop=False):
    """The status of the reply to a question whose client closes the connection while it waits, or
    which the server cancels because it stops."""
    body, sent = [json.dumps({"question": Q_BORN}).encode()], []

    async def receive():
        if body:
            return {"type": "http.request", "body": body.pop()}
        if stop:
            request.cancel()
            await asyncio.sleep(TIMEOUT)
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/ask",
        "query_string": b"", "headers": [(b"content-type", b"application/json")],
    }
    request = asyncio.ensure_future(app(scope, receive, send))
    await request
    return sent[0]["status"]


def test_a_question_whose_client_has_gone_leaves_the_line(ledger):
    held = Held(ledger)
    app = create_app(ledger, held, max_waiting=1)
    client = TestClient(app)
    with ThreadPoolExecutor(2) as pool:
        try:
            first = [pool.submit(ask, client, Q_BORN) for _ in range(2)]
            held.wait_for(2)
            for _ in range(3):  # each takes the one place in line, and gives it back
                assert asyncio.run(left_waiting(app)) == 499
            assert asyncio.run(left_waiting(app, stop=True)) == 503
        finally:
            held.release.set()
        assert [q.result(TIMEOUT)["source"] for q in first] == ["base", "base"]
    assert not held.asked.acquire(blocking=False)


@pytest.fixture
def sqlite_ledger(tmp_path):
    with SQLiteLedger(tmp_path / "ledger.sqlite", num_shards=SHARDS, active_models=(MODEL,)) as ledger:
        yield ledger


def test_state_agrees_with_itself_while_writes_and_training_run(sqlite_ledger, tmp_path):
    """On SQLiteLedger, whose reads are slow enough for writes to land between them."""
    client = client_for(sqlite_ledger)

    def churn(i):
        subject = f"Person {i}"
        for n in range(10):
            fact = client.post("/facts", json={"subject": subject, "relation": "home", "object": f"City {n}"})
            client.delete(f"/facts/{fact.json()['id']}")
            run_once(sqlite_ledger, f"w{i}", train=fake_train_shard, root=tmp_path)

    def poll(_):
        torn = []
        for _ in range(20):
            state = client.get("/state").json()
            pending = {j["shard_id"]: j["kind"] for j in state["jobs"] if j["state"] == "pending"}
            torn += [s for s in state["shards"] if s["pending"] != pending.get(s["shard_id"])]
        return torn

    with ThreadPoolExecutor(8) as pool:
        writers = [pool.submit(churn, i) for i in range(4)]
        torn = [s for shards in pool.map(poll, range(4)) for s in shards]
        for w in writers:
            w.result()
    assert torn == []


def test_a_mistyped_model_leaves_no_ledger_file(tmp_path, monkeypatch):
    db = tmp_path / "ledger.sqlite"
    monkeypatch.setattr(sys, "argv", ["server", "--db", str(db), "--model", "qwen3-1.7"])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2
    assert not db.exists()


def test_a_stop_does_not_wait_for_a_long_line_of_questions(tmp_path, monkeypatch):
    given = {}
    monkeypatch.setattr("uvicorn.run", lambda app, **options: given.update(options))
    monkeypatch.setattr(sys, "argv", ["server", "--db", str(tmp_path / "l.sqlite"), "--generator", "fake"])
    assert main() == 0
    assert 0 < given["timeout_graceful_shutdown"] < 10


class SwapsInDuringTheRead:
    """The ledger, with another connection swapping `version` in the moment the read path
    first reads the shard states: the swap watcher lifting a quarantine mid-question."""

    def __init__(self, ledger, other, shard_id, version):
        self._ledger, self._other, self._args = ledger, other, (MODEL, shard_id, version)
        self.swapper = None

    def shard_states(self, model):
        if self.swapper is None:
            self.swapper = threading.Thread(target=self._other.swap_in, args=self._args)
            self.swapper.start()
            self.swapper.join(timeout=1.0)
        return self._ledger.shard_states(model)

    def __getattr__(self, name):
        return getattr(self._ledger, name)


def test_an_answer_uses_the_shard_state_of_the_moment_it_was_asked(tmp_path):
    db = tmp_path / "ledger.sqlite"
    with SQLiteLedger(db, num_shards=SHARDS, active_models=(MODEL,)) as ledger, SQLiteLedger(db) as watcher:
        born = ledger.insert_fact(**ADA)
        ledger.insert_fact(**{**ADA, "relation": "field", "object": "mathematics"})
        train_and_swap(ledger, tmp_path)
        ledger.delete_fact(born.id)
        run_once(ledger, "w", train=fake_train_shard, root=tmp_path)
        ready = ledger.shard_state(MODEL, born.shard_id).ready_version
        racing = SwapsInDuringTheRead(ledger, watcher, born.shard_id, ready)

        a = answer("What is the field of Ada Lovelace?", ledger=racing, generator=FakeGenerator(ledger),
                   subject="Ada Lovelace")
        racing.swapper.join()
        [lifted] = [v for v in ledger.versions(MODEL, born.shard_id) if v.version == ready]
        assert lifted.live_at is not None
        # Asked before the lift: the quarantined shard's fallback. After it: the clean version.
        assert (a.source, a.version) == (
            ("fallback", None) if a.asked_at < lifted.live_at else ("shard", ready)
        )


def test_the_fallback_reads_only_the_subjects_facts(ledger):
    born = ledger.insert_fact(**ADA)
    field = ledger.insert_fact("Ada  LOVELACE", "field", "mathematics")
    neighbour = next(s for s in (f"Person {i}" for i in range(99)) if shard_for(s, SHARDS) == born.shard_id)
    ledger.insert_fact(neighbour, "field", "logic")
    ledger.delete_fact(born.id)
    prompts = []

    class Noting(FakeGenerator):
        def generate(self, messages, **options):
            prompts.append(messages)
            return super().generate(messages, **options)

    question = "What is the field of Ada Lovelace?"
    assert answer(question, ledger=ledger, generator=Noting(ledger)).source == "fallback"
    assert prompts == [teacher_messages(question, [field])]


class Busy(FakeWorker):
    """A worker with questions waiting in line: `meanwhile` happens before the next one has its turn."""

    meanwhile = None
    asked = 0

    def generate(self, messages, **options):
        self.asked += 1
        happens, self.meanwhile = self.meanwhile, None
        if happens is not None:
            happens()
        return super().generate(messages, **options)


@pytest.fixture
def busy(ledger, tmp_path):
    ledger.insert_fact(**ADA)
    ledger.insert_fact(**{**ADA, "relation": "field", "object": "mathematics"})
    train_and_swap(ledger, tmp_path)
    return Busy(ledger, root=tmp_path)


def test_a_question_that_waits_over_a_delete_does_not_get_the_deleted_value(ledger, busy):
    [born, field] = ledger.facts_as_of()
    a = answer(Q_BORN, ledger=ledger, generator=busy)
    assert (a.source, a.version, a.text) == ("shard", 1, "London")

    busy.meanwhile = lambda: ledger.delete_fact(born.id)
    a = answer(Q_BORN, ledger=ledger, generator=busy)
    assert (a.source, a.version, a.text) == ("fallback", None, UNKNOWN)
    assert a.asked_at > ledger.get_fact(born.id).deleted_at

    # Now it waits for the fallback, with the subject's facts already in its prompt.
    a = answer("What is the field of Ada Lovelace?", ledger=ledger, generator=busy)
    assert (a.source, a.text) == ("fallback", "mathematics")
    busy.meanwhile = lambda: ledger.delete_fact(field.id)
    a = answer("What is the field of Ada Lovelace?", ledger=ledger, generator=busy)
    assert (a.source, a.text) == ("base", UNKNOWN)  # the router no longer knows her


def test_a_question_starts_over_for_every_delete(ledger, busy):
    [born, field] = ledger.facts_as_of()

    def both():
        ledger.delete_fact(born.id)
        busy.meanwhile = lambda: ledger.delete_fact(field.id)

    busy.meanwhile = both
    a = answer("What is the field of Ada Lovelace?", ledger=ledger, generator=busy)
    assert (a.source, a.text, busy.asked) == ("base", UNKNOWN, 3)


def test_only_a_delete_in_its_own_shard_makes_a_waiting_question_start_over(ledger, busy):
    [born, _] = ledger.facts_as_of()
    elsewhere = next(s for s in (f"Person {i}" for i in range(99)) if shard_for(s, SHARDS) != born.shard_id)

    def writes():
        ledger.delete_fact(ledger.insert_fact(elsewhere, "home", "Oslo").id)
        ledger.insert_fact("Ada Lovelace", "mother", "Annabella Byron")
        ledger.update_fact(born.id, "Marylebone")

    busy.meanwhile = writes
    a = answer(Q_BORN, ledger=ledger, generator=busy)
    assert (a.source, a.version, a.text, busy.asked) == ("shard", 1, "London", 1)


def test_a_question_that_waits_while_its_shard_is_quarantined_for_a_rebuild_is_answered_from_the_ledger(
    ledger, busy
):
    [born, _] = ledger.facts_as_of()
    busy.meanwhile = lambda: ledger.queue_rebuild(MODEL, born.shard_id, quarantine=True)
    a = answer(Q_BORN, ledger=ledger, generator=busy)
    assert (a.source, a.version, a.text, busy.asked) == ("fallback", None, "London", 2)


def test_the_fallback_starts_over_when_a_fact_in_its_prompt_is_updated_and_then_deleted(ledger, busy):
    [born, _] = ledger.facts_as_of()
    mother = ledger.insert_fact("Ada Lovelace", "mother", "Annabella Byron")
    ledger.delete_fact(born.id)
    busy.meanwhile = lambda: ledger.delete_fact(ledger.update_fact(mother.id, "Lady Byron").id)
    a = answer("Who is the mother of Ada Lovelace?", ledger=ledger, generator=busy)
    assert (a.source, a.text, busy.asked) == ("fallback", UNKNOWN, 2)


def test_the_fallback_starts_over_only_for_a_fact_in_its_prompt(ledger, busy):
    """Or questions about a shard would wait for as long as facts are deleted there one after another."""
    [born, field] = ledger.facts_as_of()
    neighbour = next(s for s in (f"Person {i}" for i in range(99)) if shard_for(s, SHARDS) == born.shard_id)
    other = ledger.insert_fact(neighbour, "home", "Oslo")
    ledger.delete_fact(born.id)
    busy.meanwhile = lambda: ledger.delete_fact(other.id)
    a = answer("What is the field of Ada Lovelace?", ledger=ledger, generator=busy)
    assert (a.source, a.text, busy.asked) == ("fallback", "mathematics", 1)


def test_a_shard_whose_file_is_lost_is_answered_from_the_ledger(ledger, tmp_path):
    fact = ledger.insert_fact(**ADA)
    train_and_swap(ledger, tmp_path)
    worker = FakeWorker(ledger, root=tmp_path)
    client = TestClient(create_app(ledger, worker))
    path = shard_path(MODEL, fact.shard_id, 1, tmp_path)
    trained = path.read_bytes()

    for damage in (path.unlink, lambda: path.write_bytes(trained[:-1]), lambda: path.write_bytes(bytes(99))):
        damage()
        a = ask(client, Q_BORN)
        assert (a["source"], a["shard_id"], a["version"], a["text"]) == ("fallback", fact.shard_id, None, "London")
    assert worker.cache_info().stats.misses == 3  # each question tried the file once

    path.write_bytes(trained)
    a = ask(client, Q_BORN)
    assert (a["source"], a["version"], a["text"]) == ("shard", 1, "London")
    path.unlink()  # its version is loaded now, so nothing needs the file
    assert ask(client, Q_BORN)["source"] == "shard"


@pytest.mark.parametrize(("times", "want", "asked"), [(1, ("shard", 2), 2), (9, ("fallback", None), 3)])
def test_a_question_whose_version_was_replaced_and_removed_asks_the_new_one_but_only_once(
    ledger, busy, tmp_path, times, want, asked
):
    shard_id = shard_for("Ada Lovelace", SHARDS)
    first = shard_path(MODEL, shard_id, 1, tmp_path)
    trained = first.read_bytes()
    left = [f"friend {i}" for i in range(times)]

    def replaced():
        """Another version goes live, and the files of the old ones are removed."""
        first.write_bytes(trained)  # every warm job starts from it
        live = ledger.shard_state(MODEL, shard_id).live_version
        ledger.insert_fact("Ada Lovelace", left.pop(), "Charles Babbage")
        train_and_swap(ledger, tmp_path)
        for version in {1, live}:
            shard_path(MODEL, shard_id, version, tmp_path).unlink()
        busy.meanwhile = replaced if left else None

    busy.meanwhile = replaced
    a = answer(Q_BORN, ledger=ledger, generator=busy)
    assert ((a.source, a.version), a.text, busy.asked) == (want, "London", asked)


def test_a_question_left_to_the_fallback_starts_over_after_a_delete_too(ledger, busy, tmp_path):
    [born, _] = ledger.facts_as_of()
    shard_path(MODEL, born.shard_id, 1, tmp_path).unlink()
    # The first turn finds no file. The delete lands before the second, the fallback's.
    busy.meanwhile = lambda: setattr(busy, "meanwhile", lambda: ledger.delete_fact(born.id))
    a = answer(Q_BORN, ledger=ledger, generator=busy)
    assert (a.source, a.text, busy.asked) == ("fallback", UNKNOWN, 3)


def test_state_says_which_version_the_server_cannot_load_and_why(ledger, tmp_path):
    fact = ledger.insert_fact(**ADA)
    train_and_swap(ledger, tmp_path)
    worker = FakeWorker(ledger, root=tmp_path)
    client = TestClient(create_app(ledger, worker, load_errors=lambda: worker.cache_info().failed))
    path = shard_path(MODEL, fact.shard_id, 1, tmp_path)
    trained = path.read_bytes()

    def load_errors():
        shards = client.get("/state").json()["shards"]
        return {s["shard_id"]: s["load_error"] for s in shards if s["load_error"] is not None}

    assert load_errors() == {}
    path.unlink()
    ask(client, Q_BORN)
    [(shard_id, why)] = load_errors().items()
    assert shard_id == fact.shard_id and why.startswith("version 1: FileNotFoundError: ")
    path.write_bytes(trained)
    ask(client, Q_BORN)
    assert load_errors() == {}


def two_databases(folder, model=MODEL):
    """The ledger of one, facts.sqlite, and the shard folder of the other. Both have a version 1 of their
    shard. The other one's holds a fact that was deleted in this one."""
    for name in ("facts", "other"):
        with SQLiteLedger(folder / f"{name}.sqlite", num_shards=1, active_models=(model,)) as ledger:
            born = ledger.insert_fact(**ADA)
            ledger.insert_fact("Ada Lovelace", "field", "mathematics")
            if name == "facts":
                ledger.delete_fact(born.id)
            train_and_swap(ledger, folder / name)
    return folder / "facts.sqlite", folder / "other"


def test_a_folder_of_another_database_gives_no_answer_and_state_says_so(tmp_path):
    db, others = two_databases(tmp_path)
    with SQLiteLedger(db) as ledger:
        worker = FakeWorker(ledger, root=others)
        client = TestClient(create_app(ledger, worker, load_errors=lambda: worker.cache_info().failed))
        a = ask(client, Q_BORN)
        assert (a["source"], a["text"]) == ("fallback", UNKNOWN)
        [shard] = client.get("/state").json()["shards"]
    path = shard_path(MODEL, 0, 1, others)
    assert shard["load_error"].startswith(f"version 1: ValueError: {path} was trained on other facts")


def test_the_server_command_refuses_a_folder_of_another_database_before_a_model_loads(
    tmp_path, monkeypatch, capsys
):
    db, others = two_databases(tmp_path)
    monkeypatch.setattr("weightdb.serve.worker.LoraGenerator.base", lambda *args: pytest.fail("a model loads"))
    monkeypatch.setattr(sys, "argv", ["server", "--db", str(db), "--shards-root", str(others)])
    with pytest.raises(SystemExit) as exited:
        main()
    assert exited.value.code == 2
    assert str(shard_path(MODEL, 0, 1, others)) in capsys.readouterr().err


def test_the_server_command_checks_a_file_that_comes_later_too(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import tiny_lm
    from weightdb.serve.worker import LoraGenerator

    db, others = two_databases(tmp_path, tiny_lm.SLUG)
    path = shard_path(tiny_lm.SLUG, 0, 1, tmp_path / "facts")
    path.unlink()
    seen = []

    def ask_instead_of_serving(app, **options):
        client = TestClient(app)
        ask(client, Q_BORN, max_new_tokens=1)  # waits for the watcher's first try, which finds no file
        path.write_bytes(shard_path(tiny_lm.SLUG, 0, 1, others).read_bytes())
        source = ask(client, Q_BORN, max_new_tokens=1)["source"]
        seen.append((source, client.get("/state").json()["shards"][0]["load_error"]))

    monkeypatch.setattr("uvicorn.run", ask_instead_of_serving)
    monkeypatch.setattr(
        "weightdb.serve.worker.LoraGenerator",
        lambda **options: LoraGenerator(**options, device="cpu", load_base=tiny_lm.load),
    )
    monkeypatch.setattr(sys, "argv", ["server", "--db", str(db), "--shards-root", str(tmp_path / "facts")])
    assert main() == 0
    [(source, why)] = seen
    assert source == "fallback" and f"{path} was trained on other facts" in why


def test_the_server_command_shows_a_lost_shard_in_state(tmp_path, monkeypatch):
    db, seen = tmp_path / "ledger.sqlite", []
    with SQLiteLedger(db, num_shards=SHARDS) as ledger:
        fact = ledger.insert_fact(**ADA)
        train_and_swap(ledger, tmp_path)
    shard_path(MODEL, fact.shard_id, 1, tmp_path).unlink()

    def ask_instead_of_serving(app, **options):
        client = TestClient(app)
        source = ask(client, Q_BORN)["source"]
        seen.append((source, client.get("/state").json()["shards"][fact.shard_id]["load_error"]))

    monkeypatch.setattr("uvicorn.run", ask_instead_of_serving)
    argv = ["server", "--db", str(db), "--shards-root", str(tmp_path), "--generator", "fake"]
    monkeypatch.setattr(sys, "argv", argv)
    assert main() == 0
    [(source, why)] = seen
    assert source == "fallback" and why.startswith("version 1: FileNotFoundError: ")


def test_an_old_id_is_refused_with_409_while_the_fact_lives_on(client):
    client.post("/facts", json={"subject": "Lena Park", "relation": "home address", "object": "12 Elm Street"})
    client.put("/facts/1", json={"object": "14 Elm Street"})
    r = client.delete("/facts/1")
    assert r.status_code == 409 and "fact 2, which is live" in r.json()["detail"]
    client.delete("/facts/2")
    assert client.delete("/facts/1").status_code == 404


def test_an_answer_says_that_it_misses_a_write(ledger, client, tmp_path):
    question = "What is the birthplace of Ada Lovelace?"
    client.post("/facts", json={"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"})
    a = ask(client, question)
    assert (a["source"], a["outdated"]) == ("base", True)
    train_and_swap(ledger, tmp_path)
    a = ask(client, question)
    assert (a["text"], a["outdated"]) == ("London", False)

    client.put("/facts/1", json={"object": "Paris"})
    a = ask(client, question)
    assert (a["text"], a["outdated"]) == ("London", True)
    late = ask(client_for(ledger, fallback_dirty=True), question)
    assert (late["text"], late["source"], late["outdated"]) == ("Paris", "fallback", False)
    train_and_swap(ledger, tmp_path)
    assert not ask(client, question)["outdated"]
    assert not ask(client, "What is the capital of France?")["outdated"]


def test_a_write_about_another_subject_of_the_shard_outdates_nothing(ledger, client, tmp_path):
    client.post("/facts", json={"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"})
    train_and_swap(ledger, tmp_path)
    shard = shard_for("Ada Lovelace", ledger.num_shards)
    other = next(s for s in map("Person {}".format, range(100)) if shard_for(s, ledger.num_shards) == shard)
    client.post("/facts", json={"subject": other, "relation": "birthplace", "object": "Rome"})
    assert ledger.shard_state(ledger.active_models[0], shard).dirty
    assert not ask(client, "What is the birthplace of Ada Lovelace?")["outdated"]
