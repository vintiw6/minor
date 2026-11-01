"""A tiny JSON-file-backed store shared by the mock integrations, so a demo
session's simulated mailbox/calendar/task board persists across process
runs (useful for the Streamlit app) without needing a real database.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class MockStore:
    def __init__(self, name: str):
        from config import settings

        self.path: Path = settings.data_dir / "mock_state" / f"{name}.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self._write([])

    def _read(self) -> list[dict[str, Any]]:
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, FileNotFoundError):
            return []

    def _write(self, items: list[dict[str, Any]]) -> None:
        self.path.write_text(json.dumps(items, indent=2, default=str), encoding="utf-8")

    def append(self, item: dict[str, Any]) -> None:
        items = self._read()
        items.append(item)
        self._write(items)

    def all(self) -> list[dict[str, Any]]:
        return self._read()

    def clear(self) -> None:
        self._write([])
