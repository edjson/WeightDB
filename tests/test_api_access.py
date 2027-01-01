"""Who may use the API: the token, the page that asks for it, the warning about a server that asks for
none, and the Host header."""

import os
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from weightdb.api.access import read_token, warn_if_open  # noqa: E402
from weightdb.api.server import create_app, main  # noqa: E402
from weightdb.ledger.memory import MemoryLedger  # noqa: E402
from weightdb.serve.fake import FakeGenerator  # noqa: E402

TOKEN = "a-token-for-the-tests"
BEARER = {"authorization": f"Bearer {TOKEN}"}
ADA = {"subject": "Ada Lovelace", "relation": "birthplace", "object": "London"}


@pytest.fixture
def ledger(clock):
    return MemoryLedger(num_shards=4, active_models=("qwen3-1.7b",), clock=clock)


def client_for(ledger, **options):
    return TestClient(create_app(ledger, FakeGenerator(ledger), **options))


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "token.txt"
    path.write_text(TOKEN)
    path.chmod(0o600)
    return path


@pytest.fixture
def started(monkeypatch, tmp_path):
    """main() with some options. In place of serving, it asks for /state once with each of `headers`,
    and gives the statuses of the answers."""

    def start(options, *headers):
        statuses = []

        def ask(app, **_):
            client = TestClient(app, base_url="http://localhost:8000")
            statuses.extend(client.get("/state", headers=h).status_code for h in headers)

        monkeypatch.setattr("uvicorn.run", ask)
        db = str(tmp_path / "ledger.sqlite")
        monkeypatch.setattr(sys, "argv", ["server", "--db", db, "--generator", "fake", *options])
        assert main() == 0
        return statuses

    return start


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/facts"),
        ("POST", "/facts"),
        ("GET", "/facts/1"),
        ("PUT", "/facts/1"),
        ("DELETE", "/facts/1"),
        ("POST", "/ask"),
        ("GET", "/state"),
        ("GET", "/results"),
        ("GET", "/docs"),
        ("GET", "/redoc"),
        ("GET", "/openapi.json"),
        ("GET", "/no-such-path"),
        ("GET", "/ui/no-such-file"),
    ],
)
def test_a_request_without_the_token_is_refused(ledger, method, path):
    client = client_for(ledger, token=TOKEN)
    r = client.request(method, path)
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert isinstance(r.json()["detail"], str)
    assert client.request(method, path, headers=BEARER).status_code != 401


def test_a_write_without_the_token_changes_nothing(ledger):
    client = client_for(ledger, token=TOKEN)
    assert client.post("/facts", json=ADA).status_code == 401
    fact = client.post("/facts", json=ADA, headers=BEARER).json()
    assert client.delete(f"/facts/{fact['id']}").status_code == 401
    assert client.get("/facts", headers=BEARER).json() == [fact]


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        (BEARER, 200),
        ({"authorization": f"bearer  {TOKEN} "}, 200),
        ({"authorization": TOKEN}, 401),
        ({"authorization": f"Basic {TOKEN}"}, 401),
        ({"authorization": "Bearer"}, 401),
        ({"authorization": f"Bearer {TOKEN[:-1]}"}, 401),
        ({"authorization": f"Bearer {TOKEN}s"}, 401),
        ({"authorization": f"Bearer {TOKEN.upper()}"}, 401),
        ({"authorization": b"Bearer \xff\xfe"}, 401),
    ],
)
def test_only_the_token_itself_lets_a_request_in(ledger, headers, status):
    assert client_for(ledger, token=TOKEN).get("/facts", headers=headers).status_code == status


def test_an_empty_token_lets_nobody_in(ledger):
    client = client_for(ledger, token="")
    assert client.get("/facts").status_code == 401
    assert client.get("/facts", headers={"authorization": "Bearer "}).status_code == 401


@pytest.mark.parametrize("text", [TOKEN, f"\ufeff  {TOKEN}\t\r\nanother line, ü included\n"])
def test_the_token_is_the_first_line_of_its_file(token_file, text):
    """An editor may have put a byte order mark before it."""
    token_file.write_bytes(text.encode())
    assert read_token(token_file) == TOKEN


@pytest.mark.skipif(os.name != "posix", reason="only POSIX says who can read a file in its mode")
@pytest.mark.parametrize(("mode", "warned"), [(0o600, False), (0o640, True), (0o604, True)])
def test_a_token_that_other_users_can_read_is_a_warning(token_file, caplog, mode, warned):
    token_file.chmod(mode)
    assert read_token(token_file) == TOKEN
    assert [r.levelname for r in caplog.records] == ["WARNING"] * warned
    assert TOKEN not in caplog.text


def test_the_server_asks_for_the_token_in_the_file_it_is_given(started, token_file):
    assert started(["--token-file", str(token_file)], {}, BEARER) == [401, 200]


@pytest.mark.parametrize(
    ("contents", "why"),
    [
        (b"", "at least 16"),
        (f"\n{TOKEN}\n".encode(), "at least 16"),
        (b"fifteen-letters", "at least 16"),
        ("ein-geheimes-Wort-für-den-Server".encode(), "ASCII"),
        (b"a-token-with-a\x07bell-in-it", "ASCII"),
        (TOKEN.encode("utf-16"), "UTF-8"),
    ],
)
def test_a_token_that_will_not_do_leaves_no_ledger_file(started, token_file, capsys, contents, why):
    token_file.write_bytes(contents)
    with pytest.raises(SystemExit) as exited:
        started(["--token-file", str(token_file)])
    assert exited.value.code == 2
    error = capsys.readouterr().err
    assert "--token-file" in error and why in error
    assert not token_file.with_name("ledger.sqlite").exists()


@pytest.mark.parametrize("name", ["", "no-such-file.txt"])
def test_a_token_file_that_is_not_there_does_not_leave_the_server_open(started, name):
    """A shell makes an empty name of a variable that is not set."""
    with pytest.raises(SystemExit) as exited:
        started(["--token-file", name])
    assert exited.value.code == 2


@pytest.mark.parametrize("path", ["/ui", "/ui/", "/ui/index.html", "/ui/app.js", "/ui/style.css"])
def test_the_page_loads_without_the_token_so_that_it_can_ask_for_it(ledger, path):
    assert client_for(ledger, token=TOKEN).get(path).status_code == 200


def test_a_host_header_cannot_make_a_route_look_like_the_page(ledger):
    """In older Starlette releases it can change the path of request.url."""
    headers = {"host": "localhost/ui/app.js?"}
    assert client_for(ledger, token=TOKEN).get("/facts", headers=headers).status_code == 401


@pytest.mark.parametrize(
    ("host", "warned"),
    [
        ("127.0.0.1", False),
        ("127.0.0.2", False),
        ("::1", False),
        ("localhost", False),
        ("0.0.0.0", True),
        ("::", True),
        ("", True),
        ("192.168.1.5", True),
        ("weightdb.lan", True),
    ],
)
def test_a_server_that_other_machines_can_reach_is_a_warning(caplog, host, warned):
    warn_if_open(host)
    assert [r.levelname for r in caplog.records] == ["WARNING"] * warned
    parts = (f"listens on {host or 'every address'} ", "delete every fact", "--token-file")
    assert all(part in caplog.text for part in parts) == warned


def test_the_server_warns_only_if_it_is_open_to_other_machines(started, token_file, caplog):
    def warnings():
        return [r.getMessage() for r in caplog.records if r.name == "weightdb.api.access"]

    assert started([], {}) == [200]
    assert started(["--host", "0.0.0.0", "--token-file", str(token_file)], {}) == [401]
    assert warnings() == []
    assert started(["--host", "0.0.0.0"], {}) == [200]
    [warning] = warnings()
    assert "0.0.0.0" in warning


@pytest.mark.parametrize("path", ["/facts", "/ui/"])
def test_a_page_cannot_reach_the_server_under_a_name_that_is_not_allowed(ledger, path):
    client = client_for(ledger, allowed_hosts=("localhost", "WeightDB.lan:8000", "[::1]"))

    def status(host):
        return client.get(path, headers={"host": host}).status_code

    for host in ("localhost", "localhost:8000", "weightdb.lan", "weightdb.lan:443", "[::1]:8000"):
        assert status(host) == 200, host
    for host in ("attacker.example:8000", "localhost.attacker.example", "127.0.0.1:8000", ""):
        assert status(host) == 400, host


def test_an_allowed_name_does_not_stand_in_for_the_token(ledger):
    client = client_for(ledger, allowed_hosts=("localhost",), token=TOKEN)
    assert client.get("/facts", headers={"host": "localhost"}).status_code == 401
    assert client.get("/facts", headers={"host": "attacker.example", **BEARER}).status_code == 400
    assert client.get("/facts", headers={"host": "localhost", **BEARER}).status_code == 200


def test_the_server_answers_to_the_names_it_is_given(started):
    options = ["--allowed-host", "localhost", "--allowed-host", "weightdb.lan"]
    assert started(options, {}, {"host": "weightdb.lan"}, {"host": "attacker.example"}) == [200, 200, 400]
