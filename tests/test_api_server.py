"""The HTTP API over MemoryLedger and FakeGenerator, driven through FastAPI's TestClient."""

import sys
import threading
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
from weightdb.router import TopicCheck  # noqa: E402
from weightdb.serve.fake import UNKNOWN, FakeGenerator, swap_in_ready  # noqa: E402
from weightdb.shards import shard_for  # noqa: E402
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
