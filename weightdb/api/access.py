"""Who may use the API: the token that a server can ask for.

The server knows no users. Without a token, whoever can reach its address can read, change and
delete every fact. By default that is every user and every program of this machine, and main()
logs a warning when --host lets other machines in as well.

    python -c "import secrets; print(secrets.token_urlsafe())" > token.txt
    chmod 600 token.txt
    python -m weightdb.api.server --db weightdb.sqlite --token-file token.txt

Every request then needs the header `Authorization: Bearer <token>`. Without it the answer is a 401,
also for a path that does not exist, so that no route can be left open by mistake. Only the
dashboard's page is open: it holds no data, and it has to load before it can ask for the token.
The server speaks plain HTTP. Where others can listen on the network, put a proxy that speaks HTTPS
in front of it, or they can read the token.
"""

from __future__ import annotations

import logging
import os
import secrets
from ipaddress import ip_address
from pathlib import Path

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from weightdb.api.ui import PAGE_FILES

log = logging.getLogger(__name__)

MIN_TOKEN = 16
"""The fewest characters a token may have. A shorter one could be found by trying."""

OPEN_PATHS = frozenset({"/ui", "/ui/", *(f"/ui/{name}" for name in PAGE_FILES)})
"""What a request gets without the token: the dashboard's page."""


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

    It hands `receive` on as it is, so an endpoint can still see that its client is gone."""

    def __init__(self, app: ASGIApp, *, token: str) -> None:
        self._app = app
        self._token = token.encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        refusal = None if scope["type"] == "lifespan" else self._refusal(scope)
        await (refusal or self._app)(scope, receive, send)

    def _refusal(self, scope: Scope) -> JSONResponse | None:
        # Not the path of request.url: in older Starlette releases a Host header can change that one.
        if scope["path"] in OPEN_PATHS:
            return None
        scheme, _, given = dict(scope["headers"]).get(b"authorization", b"").partition(b" ")
        given = given.strip()
        if scheme.lower() == b"bearer" and given and secrets.compare_digest(given, self._token):
            return None
        detail = "this server asks for its token: send it in the header `Authorization: Bearer <token>`"
        return JSONResponse({"detail": detail}, 401, {"WWW-Authenticate": "Bearer"})
