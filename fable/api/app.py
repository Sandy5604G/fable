"""FastAPI application factory."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import fable
from fable.api.routes import chat, core, inference, lab, optimize, research, system, v1
from fable.config import settings
from fable.core.errors import FableError

logger = logging.getLogger("fable.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

FRONTEND_DIST = settings.root / "frontend" / "dist"


def create_app() -> FastAPI:
    app = FastAPI(
        title="FABLE API",
        version=fable.__version__,
        description=(
            "Fast Autonomous Block-Level Execution — GPU compiler and kernel optimisation API. "
            "Measurements come from the machine that runs the request; unavailable values are reported as null."
        ),
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def timing(request: Request, call_next):
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-FABLE-Elapsed-Ms"] = f"{elapsed_ms:.2f}"
        if request.url.path.startswith("/api") and elapsed_ms > 500:
            logger.info("%s %s %.1fms", request.method, request.url.path, elapsed_ms)
        return response

    @app.exception_handler(FableError)
    async def fable_error(_: Request, exc: FableError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc), "type": type(exc).__name__})

    for router in (system.router, core.router, lab.router, optimize.router, chat.router, inference.router, v1.router, research.router):
        app.include_router(router)

    _mount_dashboard(app)
    return app


def _mount_dashboard(app: FastAPI) -> None:
    if not FRONTEND_DIST.exists():
        @app.get("/")
        def api_only_root() -> dict:
            return {
                "name": "FABLE API",
                "version": fable.__version__,
                "dashboard": "not built",
                "build_dashboard": "cd frontend && npm install && npm run build",
                "docs": "/api/docs",
                "health": "/api/health",
            }
        return

    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def dashboard(full_path: str):
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")


app = create_app()
