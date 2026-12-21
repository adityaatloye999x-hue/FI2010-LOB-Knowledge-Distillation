"""Exclusive run-directory creation and atomic status tracking."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except FileNotFoundError:
            pass
        raise


class RunDirectory:
    """A run is completed only when all artifacts finish and status is updated."""

    def __init__(self, output_root: Path, run_id: str):
        self.path = output_root / run_id
        self.status_path = self.path / "run_status.json"
        self.started_at: str | None = None

    def start(self) -> Path:
        self.path.mkdir(parents=True, exist_ok=False)
        (self.path / "checkpoints").mkdir()
        self.started_at = utc_now()
        self._write("running")
        return self.path

    def complete(self) -> None:
        self._write("completed", finished_at=utc_now())

    def fail(self, error: BaseException) -> None:
        self._write(
            "failed",
            finished_at=utc_now(),
            error_type=type(error).__name__,
            error_message=str(error),
        )

    def _write(self, status: str, **extra: Any) -> None:
        atomic_write_json(self.status_path, {
            "status": status,
            "run_id": self.path.name,
            "started_at": self.started_at,
            **extra,
        })
