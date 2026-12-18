"""Tests for granite_demo.io_utils."""

import json
from datetime import datetime

from granite_demo.io_utils import read_input_documents, write_output


def test_read_input_documents_recursive_and_missing(tmp_path):
    assert read_input_documents(tmp_path / "nope") == []
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.txt").write_text("alpha")
    (tmp_path / "sub" / "b.md").write_text("beta")
    (tmp_path / "sub" / "c.bin").write_text("ignored")
    (tmp_path / "empty.txt").write_text("   ")
    assert read_input_documents(tmp_path) == ["alpha", "beta"]


def test_write_output_timestamped_and_creates_dir(tmp_path):
    out = tmp_path / "output"
    path = write_output(out, "demo", {"k": 1}, now=datetime(2026, 12, 18, 9, 30, 15))
    assert path.name == "20261218_093015_demo.json"
    assert json.loads(path.read_text()) == {"k": 1}
