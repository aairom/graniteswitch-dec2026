"""Tests for Docs/tools/build_docs.py (the technical-documentation page builder)."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "Docs" / "tools"))

import build_docs  # noqa: E402
from build_docs import BuildError  # noqa: E402

SAMPLE = '''import os


@decorator
def top(x):
    return x


class Box:
    value: int = 1

    def method(self):
        return 1
'''


@pytest.fixture()
def tmp_root(tmp_path):
    (tmp_path / "pkg.py").write_text(SAMPLE, encoding="utf-8")
    (tmp_path / "notes.sh").write_text("echo hi\nexit 0\n", encoding="utf-8")
    return tmp_path


def test_symbol_range_function_includes_decorator():
    assert build_docs.python_symbol_range(SAMPLE, "top") == (4, 6)


def test_symbol_range_class_and_method():
    assert build_docs.python_symbol_range(SAMPLE, "Box") == (9, 13)
    assert build_docs.python_symbol_range(SAMPLE, "Box.method") == (12, 13)
    assert build_docs.python_symbol_range(SAMPLE, "Box.value") == (10, 10)


def test_symbol_range_missing_raises():
    with pytest.raises(BuildError):
        build_docs.python_symbol_range(SAMPLE, "Box.nothing")


def test_highlight_code_and_unknown_lexer():
    out = build_docs.highlight_code("def f():\n    pass\n", "python")
    assert "<span" in out and "def" in out
    with pytest.raises(BuildError):
        build_docs.highlight_code("x", "no-such-lexer")


def test_render_block_escapes_path_and_label():
    block = build_docs.render_block("a<b>.py", "python", "x = 1", 'l"1')
    assert "a&lt;b&gt;.py" in block
    assert "<b>" not in block
    assert "&quot;" in block or "&#x27;" in block or "l&quot;1" in block
    assert 'class="copy"' in block


def test_read_source_rejects_escape_and_missing(tmp_root):
    with pytest.raises(BuildError):
        build_docs.read_source("../etc/passwd", tmp_root)
    with pytest.raises(BuildError):
        build_docs.read_source("absent.py", tmp_root)
    assert "def top" in build_docs.read_source("pkg.py", tmp_root)


def test_cmd_py(tmp_root):
    block = build_docs.cmd_py(["pkg.py", "Box.method"], tmp_root)
    assert "Box.method - lines 12-13" in block
    with pytest.raises(BuildError):
        build_docs.cmd_py(["pkg.py"], tmp_root)


def test_cmd_code_anchor_and_range(tmp_root):
    assert "lines 1-2" in build_docs.cmd_code(["notes.sh", "bash", "1-2", "anchor=echo hi"], tmp_root)
    with pytest.raises(BuildError):
        build_docs.cmd_code(["notes.sh", "bash", "1-2", "anchor=missing"], tmp_root)
    with pytest.raises(BuildError):
        build_docs.cmd_code(["notes.sh", "bash", "1-99"], tmp_root)
    with pytest.raises(BuildError):
        build_docs.cmd_code(["notes.sh", "bash", "abc"], tmp_root)
    with pytest.raises(BuildError):
        build_docs.cmd_code(["notes.sh", "bash", "1-2", "bogus=1"], tmp_root)


def test_cmd_file(tmp_root):
    assert "whole file - 2 lines" in build_docs.cmd_file(["notes.sh", "bash"], tmp_root)
    with pytest.raises(BuildError):
        build_docs.cmd_file(["notes.sh"], tmp_root)


def test_parse_collect_output():
    text = "tests/test_a.py::t1\ntests/test_a.py::t2\ntest_b.py::t1\n\n3 tests collected\n"
    assert build_docs.parse_collect_output(text) == {"a": 2, "b": 1}


def test_cmd_serve_plan_uses_real_generator():
    block = build_docs.cmd_serve_plan(["8b-single-gpu"], ROOT)
    assert "--dtype" in block and "bfloat16" in block
    assert "raw_logprobs" in block
    assert "8000" in block
    with pytest.raises(BuildError):
        build_docs.cmd_serve_plan(["no-such-profile"], ROOT)
    with pytest.raises(BuildError):
        build_docs.cmd_serve_plan([], ROOT)


def test_cmd_profiles_json_is_valid_json():
    import json

    data = json.loads(build_docs.cmd_profiles_json([], ROOT))
    assert "8b-single-gpu" in data
    assert "min_vram_gb_per_gpu" in data["8b-single-gpu"]
    with pytest.raises(BuildError):
        build_docs.cmd_profiles_json(["x"], ROOT)


def test_expand_simple_placeholders_and_snippet(tmp_root):
    template = (
        "n={{test_count}} j={{test_counts_json}}\n"
        "<!--snippet bash demo.sh-->\necho $HOME\n<!--/snippet-->\n"
        "{{py pkg.py top}}"
    )
    out = build_docs.expand(template, tmp_root, {"a": 2, "b": 3})
    assert "n=5" in out
    assert '{"a":2,"b":3}' in out
    assert "demo.sh" in out and "HOME" in out
    assert "{{" not in out


def test_expand_errors(tmp_root):
    with pytest.raises(BuildError):
        build_docs.expand("{{nope}}", tmp_root, {})
    with pytest.raises(BuildError):
        build_docs.expand("broken {{py pkg.py", tmp_root, {})
    with pytest.raises(BuildError):
        build_docs.expand('{{py "pkg.py top}}', tmp_root, {})


def test_pygments_helpers():
    assert ".hl" in build_docs.pygments_css()
    assert re.fullmatch(r"#[0-9a-fA-F]{3,6}", build_docs.code_background())


def test_build_end_to_end(tmp_path):
    out = build_docs.build(output=tmp_path / "page.html", test_counts={"x": 1, "y": 2})
    page = out.read_text(encoding="utf-8")
    assert "{{" not in page
    for tab in ("overview", "architecture", "code", "config", "testing", "cuda"):
        assert f'id="tab-{tab}"' in page
    refs = re.findall(r'<(?:script|link|img)\b[^>]*\b(?:src|href)="([^"]+)"', page)
    assert not [r for r in refs if r.startswith(("http://", "https://", "//"))]


def test_main_writes_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(build_docs, "collect_test_counts", lambda root=build_docs.ROOT: {"x": 1})
    assert build_docs.main(["--output", str(tmp_path / "p.html")]) == 0
    assert (tmp_path / "p.html").exists()
    assert "wrote" in capsys.readouterr().out


def test_main_reports_build_error(tmp_path, monkeypatch, capsys):
    def boom(**_):
        raise BuildError("bad")

    monkeypatch.setattr(build_docs, "build", boom)
    assert build_docs.main(["--output", str(tmp_path / "p.html")]) == 1
    assert "build failed" in capsys.readouterr().err
