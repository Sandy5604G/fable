"""FABLE API/dashboard server entry point.

    python server.py                 # http://127.0.0.1:8000
    FABLE_HOST=0.0.0.0 python server.py
"""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.environ.get("FABLE_HOST", "127.0.0.1")
    port = int(os.environ.get("FABLE_PORT", "8000"))
    uvicorn.run(
        "fable.api.app:app",
        host=host,
        port=port,
        reload=os.environ.get("FABLE_RELOAD", "0") == "1",
        log_level=os.environ.get("FABLE_LOG_LEVEL", "info"),
    )


if __name__ == "__main__":
    main()
