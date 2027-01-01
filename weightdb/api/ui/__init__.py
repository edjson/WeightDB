"""The dashboard's two routes, added to the API by add_ui().

    GET /ui, /ui/     the page beside this module, plus /ui/app.js and /ui/style.css
    GET /results      the bench results file the server was started with, as JSON

The page is plain HTML, CSS and JavaScript with no build step and nothing fetched from the
network, so it works offline. It reads the API like any other client: GET /state once a
second while it is visible, GET /facts when one was written, POST, PUT and DELETE to write one,
POST /ask for a question, GET /results for the charts. If the server wants a token (see
api.access), the page asks for it and keeps it for that browser tab.

Its three files sit in this package, not in a folder at the root of the checkout, so a
wheel ships them and a server installed from one serves the page.

Both routes are left out when the server runs with the dashboard off, so a timed run serves
nothing but the API.
"""

# No `from __future__ import annotations`: FastAPI reads the endpoints' annotations.

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse

UI_ROOT = Path(__file__).resolve().parent
"""The folder the page's files sit in: this package."""

PAGE_FILES = {
    "index.html": "text/html; charset=utf-8",
    "app.js": "text/javascript; charset=utf-8",
    "style.css": "text/css; charset=utf-8",
}
"""Every file the page is allowed to serve, and what it serves it as. Naming them keeps
this module's own source out of /ui, and leaves no path for a request to walk."""


def add_ui(app: FastAPI, *, root: Path = UI_ROOT, results: Path | None = None) -> None:
    """Serve the dashboard at /ui, and `results` (a bench summary.json) at /results.

    FileNotFoundError if `root` holds no index.html: run the server with the dashboard off
    to serve the API alone."""
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"no dashboard page at {index}; run the server with --no-ui")

    def serve(name: str) -> FileResponse:
        media_type = PAGE_FILES.get(name)
        path = root / name
        if media_type is None or not path.is_file():
            raise HTTPException(404, f"the dashboard has no file named {name!r}")
        return FileResponse(path, media_type=media_type)

    @app.get("/ui", include_in_schema=False)
    @app.get("/ui/", include_in_schema=False)
    def page() -> FileResponse:
        return serve("index.html")

    @app.get("/ui/{name}", include_in_schema=False)
    def page_file(name: str) -> FileResponse:
        return serve(name)

    @app.get("/results", include_in_schema=False)
    def results_file() -> JSONResponse:
        if results is None:
            raise HTTPException(404, "this server exposes no results file")
        try:
            runs = json.loads(results.read_text(encoding="utf-8"))
        # 503, not 404: this server was told to expose the file, so a read that fails is its
        # own trouble and worth another try. 404 means there is nothing to come back for.
        except OSError as e:
            raise HTTPException(503, f"cannot read the results file at {results}: {e}") from e
        except ValueError as e:
            # A bench run rewrites summary.json after every run, so a read can land mid-write.
            raise HTTPException(503, f"the results file is not valid JSON right now: {e}") from e
        if not isinstance(runs, list):
            # Valid JSON, but not a run per entry: some other file was named on the command
            # line. Saying so here keeps the page from charting whatever it is.
            raise HTTPException(503, f"the file at {results} is not a list of bench runs")
        return JSONResponse(runs)
