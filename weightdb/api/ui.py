"""The dashboard's two routes, added to the API by add_ui().

    GET /ui          the page in the repo's ui/ folder, plus /ui/app.js and /ui/style.css
    GET /results     the bench results file the server was started with, as JSON

The page is plain HTML, CSS and JavaScript with no build step and nothing fetched from the
network, so it works offline. It reads the API like any other client: GET /state once a
second while it is visible, POST /ask for a question, GET /results for the charts.

Both routes are left out when the server runs with the dashboard off, so a timed run serves
nothing but the API.
"""

# No `from __future__ import annotations`: FastAPI reads the endpoints' annotations.

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

UI_ROOT = Path(__file__).resolve().parents[2] / "ui"
"""The ui/ folder at the root of the checkout this package lives in."""


def add_ui(app: FastAPI, *, root: Path = UI_ROOT, results: Path | None = None) -> None:
    """Serve the dashboard at /ui, and `results` (a bench summary.json) at /results.

    FileNotFoundError if `root` holds no index.html: run the server with the dashboard off
    to serve the API alone."""
    index = root / "index.html"
    if not index.is_file():
        raise FileNotFoundError(f"no dashboard page at {index}; run the server with --no-ui")

    @app.get("/ui", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(index, media_type="text/html")

    @app.get("/results", include_in_schema=False)
    def results_file() -> JSONResponse:
        if results is None:
            raise HTTPException(404, "this server exposes no results file")
        try:
            return JSONResponse(json.loads(results.read_text(encoding="utf-8")))
        except OSError as e:
            raise HTTPException(404, f"no results file at {results}: {e}") from e
        except ValueError as e:
            # A bench run rewrites summary.json after every run, so a read can land mid-write.
            raise HTTPException(404, f"the results file is not valid JSON right now: {e}") from e

    # After the route above, so an exact GET /ui serves the page instead of redirecting to /ui/.
    app.mount("/ui", StaticFiles(directory=root), name="ui")
