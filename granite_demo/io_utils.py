"""Input/output helpers: recursive reads from ``input/`` and timestamped writes to ``output/``."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

TEXT_SUFFIXES = {".txt", ".md"}


def read_input_documents(input_dir: Path) -> list[str]:
    """Read every ``.txt`` / ``.md`` file under ``input_dir`` recursively (sorted); missing folder -> empty list."""
    if not input_dir.is_dir():
        return []
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in TEXT_SUFFIXES)
    return [text for text in (p.read_text(encoding="utf-8", errors="replace").strip() for p in files) if text]


def write_output(output_dir: Path, name: str, data: Any, now: datetime | None = None) -> Path:
    """Write ``data`` as JSON to ``output_dir/YYYYmmdd_HHMMSS_<name>.json``; creates ``output_dir`` if missing."""
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"{stamp}_{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
