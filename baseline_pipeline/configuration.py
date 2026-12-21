"""Validated baseline configuration selection helpers."""

from __future__ import annotations

from typing import Any


def resolve_target_rows(config: dict[str, Any], cli_target_rows: list[int] | None) -> list[int]:
    rows = config.get("target_rows") if cli_target_rows is None else cli_target_rows
    if not isinstance(rows, list) or not rows:
        raise ValueError("target_rows must be a non-empty list")
    if any(isinstance(row, bool) or not isinstance(row, int) or row not in range(145, 150) for row in rows):
        raise ValueError("target_rows must contain source label row numbers 145 through 149")
    if len(set(rows)) != len(rows):
        raise ValueError("target_rows must not contain duplicates")
    return list(rows)
