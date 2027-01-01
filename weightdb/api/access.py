"""Who may use the API: the token that a server can ask for, and the host names it answers to.

The server knows no users. Without a token, whoever can reach its address can read, change and
delete every fact. By default that is every user and every program of this machine, and main()
logs a warning when --host lets other machines in as well.

    python -c "import secrets; print(secrets.token_urlsafe())" > token.txt
    chmod 600 token.txt
    python -m weightdb.api.server --db weightdb.sqlite --token-file token.txt

Every request then needs the header `Authorization: Bearer <token>`. Without it the answer is a 401,
also for a path that does not exist, so that no route can be left open by mistake. Two things
are open: the dashboard's page, which holds no data and has to load before it can ask for the token,
and GET /health, which says nothing about any fact.
The server speaks plain HTTP. Where others can listen on the network, put a proxy that speaks HTTPS
in front of it, or they can read the token.

The token guards the server and not its files. The ledger's file holds every fact as plain text,
deleted ones too, and is usually made so that every user of the machine can read it. On a shared
machine, close its folder to the others as well (chmod 700).

--allowed-host keeps a web page from using a server without a token under a name of its own. A page
can point such a name at 127.0.0.1 (DNS rebinding), and a browser may then let it read and write
facts as if it were the dashboard. Its requests still carry that name in their Host header, so the
server can refuse them. With a token such a page gets a 401 anyway. A page that sends its requests
to localhost itself is not stopped. It cannot read an answer, but with a FastAPI before 0.132 it can
insert a fact, unless the server wants a token.
"""

from __future__ import annotations

import logging
import os
import re
import secrets
from ipaddress import ip_address
from pathlib import Path

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from weightdb.api.ui import PAGE_FILES

log = logging.getLogger(__name__)

MIN_TOKEN = 16
"""The fewest characters a token may have. A shorter one could be found by trying."""

OPEN_PATHS = frozenset({"/health", "/ui", "/ui/", *(f"/ui/{name}" for name in PAGE_FILES)})
"""What a request gets without the token: the dashboard's page, and for a monitor whether all is well."""


def read_token(path: Path) -> str:
    """The token in the first line of `path`, without the spaces around it.

    ValueError if it is too short, or has characters that a header cannot carry. Logs a warning if
    other users of this machine can read the file."""
    token = path.read_text(encoding="utf-8-sig", errors="replace").partition("\n")[0].strip()
    if not (token.isascii() and token.isprintable()):
        raise ValueError("its first line may only have ASCII letters, digits and signs, saved as UTF-8 text")
    if len(token) < MIN_TOKEN:
        raise ValueError(f"its first line must be a token of at least {MIN_TOKEN} characters, not {len(token)}")
    if os.name == "posix" and path.stat().st_mode & 0o044:
        log.warning("other users can read the token in %s. `chmod 600 %s` keeps them out", path, path)
    return token


def warn_if_open(host: str) -> None:
    """Log a warning if other machines can reach a server that listens on `host` without a token."""
    try:
        loopback = host == "localhost" or ip_address(host).is_loopback
    except ValueError:  # another name, or "" for every address
        loopback = False
    if not loopback:
        log.warning(
            "this server listens on %s and asks for no token: everybody who can reach it can read, "
            "change and delete every fact. Give it a token with --token-file, or leave out --host to "
            "let only this machine in",
            host or "every address",
        )


class AccessCheck:
    """ASGI middleware that answers a request itself if it may not go on to the API.

    It hands `receive` on as it is, so an endpoint can still see that its client is gone. Starlette's
    TrustedHostMiddleware would not say which name it refused, and older releases cannot match [::1]."""

    def __init__(self, app: ASGIApp, *, token: str | None, allowed_hosts: tuple[str, ...]) -> None:
        self._app = app
        self._token = None if token is None else token.encode()
        self._hosts = {_without_port(host) for host in allowed_hosts}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refusal = None if scope["type"] == "lifespan" else self._refusal(scope)
        await (refusal or self._app)(scope, receive, send)

    def _refusal(self, scope: Scope) -> JSONResponse | None:
        headers = dict(scope["headers"])
        host = _without_port(headers.get(b"host", b"").decode("latin-1"))
        if self._hosts and host not in self._hosts:
            detail = f"this server does not answer to the name {host!r}, see --allowed-host"
            return JSONResponse({"detail": detail}, 400)
        # Not the path of request.url: in older Starlette releases a Host header can change that one.
        if self._token is None or scope["path"] in OPEN_PATHS:
            return None
        scheme, _, given = headers.get(b"authorization", b"").partition(b" ")
        given = given.strip()
        if scheme.lower() == b"bearer" and given and secrets.compare_digest(given, self._token):
            return None
        detail = "this server asks for its token: send it in the header `Authorization: Bearer <token>`"
        return JSONResponse({"detail": detail}, 401, {"WWW-Authenticate": "Bearer"})


def _without_port(host: str) -> str:
    """The name in a Host header, which can end in a port."""
    return re.sub(r":\d*$", "", host).lower()
