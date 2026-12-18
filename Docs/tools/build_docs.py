"""Build ``Docs/granite-switch-technical-documentation.html`` from a template and the real source files.

The page is fully self-contained (embedded CSS, inline SVG, vanilla JS, no network). Code excerpts are never
pasted by hand: the template holds placeholders and this script reads the excerpt from the actual file and
highlights it with Pygments at build time, so the documentation cannot drift from the code unnoticed.

Placeholders (``{{command args}}``, parsed with shell-style quoting):

* ``{{py <file> <Symbol|Class.method>}}``      Python symbol located with ``ast`` (robust to line shifts)
* ``{{code <file> <lexer> <start>-<end> [anchor="text"]}}``   line range; ``anchor`` must occur inside it
* ``{{file <file> <lexer>}}``                  whole file
* ``{{serve_plan <profile> [model]}}``         the REAL vLLM command printed by ``gs_cuda.serve_plan``
* ``{{profiles_json}}``                        ``profiles.json`` as compact JSON, for the in-page checker
* ``{{test_count}}``, ``{{test_counts_json}}``, ``{{pygments_css}}``, ``{{code_bg}}``
* ``<!--snippet <lexer> <label>--> ... <!--/snippet-->``  hand-written text (shell, .env ...) highlighted the same way

Usage::

    .venv/bin/python Docs/tools/build_docs.py [--output PATH]

The per-file test counts are collected from pytest (``--collect-only``), so the page never shows a typed number.
"""

from __future__ import annotations

import argparse
import ast
import html
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Optional

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import get_lexer_by_name
from pygments.styles import get_style_by_name
from pygments.util import ClassNotFound

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("technical-documentation.template.html")
OUTPUT = ROOT / "Docs" / "granite-switch-technical-documentation.html"
CUDA_PKG = ROOT / "Docs" / "cuda-implementation"
STYLE = "github-dark"

PLACEHOLDER = re.compile(r"\{\{\s*(\w+)([^}]*)\}\}")
SNIPPET = re.compile(r"<!--snippet\s+(\S+)\s+([^>]*?)-->\n?(.*?)<!--/snippet-->", re.S)


class BuildError(ValueError):
    """Raised when a placeholder cannot be resolved (missing file, symbol, anchor or lexer)."""


def read_source(rel: str, root: Path = ROOT) -> str:
    path = (root / rel).resolve()
    if root.resolve() not in path.parents:
        raise BuildError(f"{rel}: path escapes the project root")
    if not path.is_file():
        raise BuildError(f"{rel}: file not found")
    return path.read_text(encoding="utf-8")


def highlight_code(code: str, lexer_name: str) -> str:
    """Return Pygments HTML (token ``<span class>`` markup, no wrapper) for ``code``."""
    try:
        lexer = get_lexer_by_name(lexer_name)
    except ClassNotFound as exc:
        raise BuildError(f"unknown lexer {lexer_name!r}") from exc
    return highlight(code, lexer, HtmlFormatter(nowrap=True, style=STYLE)).rstrip("\n")


def pygments_css() -> str:
    return HtmlFormatter(style=STYLE).get_style_defs(".hl")


def code_background() -> str:
    return get_style_by_name(STYLE).background_color or "#0d1117"


def python_symbol_range(source: str, dotted: str) -> tuple[int, int]:
    """1-based inclusive line range of ``Name`` or ``Class.method`` (decorators included)."""
    tree = ast.parse(source)
    scope: list[ast.stmt] = tree.body
    node: Optional[ast.stmt] = None
    for part in dotted.split("."):
        node = None
        for item in scope:
            names: list[str] = []
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names = [item.name]
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                names = [item.target.id]
            elif isinstance(item, ast.Assign):
                names = [t.id for t in item.targets if isinstance(t, ast.Name)]
            if part in names:
                node = item
                break
        if node is None:
            raise BuildError(f"symbol {dotted!r} not found")
        scope = getattr(node, "body", [])
    assert node is not None
    decorators = getattr(node, "decorator_list", [])
    start = min([node.lineno] + [d.lineno for d in decorators])
    return start, node.end_lineno or node.lineno


def render_block(rel: str, lexer: str, code: str, label: str) -> str:
    """Wrap highlighted ``code`` in an accessible, scrollable, copyable figure."""
    path = html.escape(rel)
    return (
        '<figure class="code">'
        f'<figcaption><span class="path">{path}</span><span class="rng">{html.escape(label)}</span>'
        f'<button type="button" class="copy" aria-label="Copy code from {path}">Copy</button></figcaption>'
        f'<pre tabindex="0" role="region" aria-label="Code excerpt from {path}, {html.escape(label)}">'
        f'<code class="hl">{highlight_code(code, lexer)}</code></pre></figure>'
    )


def _slice(source: str, start: int, end: int, rel: str) -> str:
    lines = source.splitlines()
    if not 1 <= start <= end <= len(lines):
        raise BuildError(f"{rel}: line range {start}-{end} outside 1-{len(lines)}")
    return "\n".join(lines[start - 1 : end])


def cmd_py(args: list[str], root: Path) -> str:
    if len(args) != 2:
        raise BuildError("py needs: <file> <Symbol>")
    rel, symbol = args
    source = read_source(rel, root)
    start, end = python_symbol_range(source, symbol)
    return render_block(rel, "python", _slice(source, start, end, rel), f"{symbol} - lines {start}-{end}")


def cmd_code(args: list[str], root: Path) -> str:
    if len(args) < 3:
        raise BuildError("code needs: <file> <lexer> <start>-<end> [anchor=text]")
    rel, lexer, span, *rest = args
    match = re.fullmatch(r"(\d+)-(\d+)", span)
    if not match:
        raise BuildError(f"bad line range {span!r}")
    start, end = int(match.group(1)), int(match.group(2))
    source = read_source(rel, root)
    code = _slice(source, start, end, rel)
    for extra in rest:
        key, _, value = extra.partition("=")
        if key == "anchor" and value not in code:
            raise BuildError(f"{rel}: anchor {value!r} not found in lines {start}-{end} (the file changed?)")
        if key != "anchor":
            raise BuildError(f"unknown option {key!r}")
    return render_block(rel, lexer, code, f"lines {start}-{end}")


def cmd_file(args: list[str], root: Path) -> str:
    if len(args) != 2:
        raise BuildError("file needs: <file> <lexer>")
    rel, lexer = args
    source = read_source(rel, root)
    return render_block(rel, lexer, source.rstrip("\n"), f"whole file - {len(source.splitlines())} lines")


def cmd_serve_plan(args: list[str], root: Path) -> str:
    """Embed the command that ``gs_cuda.serve_plan`` really builds for a profile (generated, not typed)."""
    if len(args) not in (1, 2):
        raise BuildError("serve_plan needs: <profile> [model]")
    pkg = (root / "Docs" / "cuda-implementation").resolve()
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    from gs_cuda import serve_plan  # noqa: PLC0415 - imported late so the package path can be injected

    try:
        text = serve_plan.render(serve_plan.build_command(args[0], model=args[1] if len(args) == 2 else None))
    except (KeyError, ValueError) as exc:
        raise BuildError(f"serve_plan {args[0]}: {exc}") from exc
    return render_block(f"scripts/cuda-serve.sh --profile {args[0]}", "bash", text, "generated output")


def cmd_profiles_json(args: list[str], root: Path) -> str:
    """The requirement fields of ``profiles.json`` (single source of truth for the in-page VRAM checker)."""
    if args:
        raise BuildError("profiles_json takes no arguments")
    data = json.loads(read_source("Docs/cuda-implementation/profiles.json", root))["profiles"]
    keep = ("base_model", "tensor_parallel", "min_vram_gb_per_gpu", "max_model_len", "gpu_memory_utilization")
    return json.dumps({k: {f: v[f] for f in keep} for k, v in data.items()}, separators=(",", ":"))


def parse_collect_output(text: str) -> dict[str, int]:
    """Count tests per file from ``pytest --collect-only -q`` output (lines like ``test_x.py::test_y``)."""
    counts: dict[str, int] = {}
    for line in text.splitlines():
        match = re.match(r"^(?:.*/)?test_(\w+)\.py::", line.strip())
        if match:
            counts[match.group(1)] = counts.get(match.group(1), 0) + 1
    return counts


def collect_test_counts(root: Path = ROOT) -> dict[str, int]:
    """Run pytest collection in ``tests/`` and return ``{module: number_of_tests}``."""
    tests_dir = root / "tests"
    files = sorted(p.name for p in tests_dir.glob("test_*.py"))
    cmd = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-c", "/dev/null", f"--rootdir={tests_dir}",
           f"--confcutdir={tests_dir}", "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning", *files]
    proc = subprocess.run(cmd, cwd=tests_dir, capture_output=True, text=True, check=False, timeout=120)
    counts = parse_collect_output(proc.stdout)
    if not counts:
        raise BuildError(f"could not collect tests: {proc.stdout[-300:]}{proc.stderr[-300:]}")
    return counts


def expand(template: str, root: Path = ROOT, test_counts: Optional[dict[str, int]] = None) -> str:
    """Replace every placeholder in ``template``; raise :class:`BuildError` on any that cannot be resolved."""

    counts = test_counts if test_counts is not None else {}

    def replace(match: re.Match) -> str:
        name, raw = match.group(1), match.group(2).strip()
        try:
            args = shlex.split(raw)
        except ValueError as exc:
            raise BuildError(f"{{{{{name} {raw}}}}}: {exc}") from exc
        simple = {
            "test_count": lambda: str(sum(counts.values())),
            "test_counts_json": lambda: json.dumps(counts, sort_keys=True, separators=(",", ":")),
            "pygments_css": pygments_css,
            "code_bg": code_background,
        }
        commands = {
            "py": cmd_py,
            "code": cmd_code,
            "file": cmd_file,
            "serve_plan": cmd_serve_plan,
            "profiles_json": cmd_profiles_json,
        }
        if name in simple:
            return simple[name]()
        if name in commands:
            return commands[name](args, root)
        raise BuildError(f"unknown placeholder {{{{{name}}}}}")

    if "{{" in PLACEHOLDER.sub("", template):
        raise BuildError("malformed placeholder: a '{{' in the template is not closed by '}}'")
    template = SNIPPET.sub(lambda m: render_block(m.group(2).strip(), m.group(1), m.group(3).strip("\n"), "example"), template)
    return PLACEHOLDER.sub(replace, template)


def build(template: Path = TEMPLATE, output: Path = OUTPUT, root: Path = ROOT, test_counts: Optional[dict[str, int]] = None) -> Path:
    counts = test_counts if test_counts is not None else collect_test_counts(root)
    page = expand(template.read_text(encoding="utf-8"), root, counts)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")
    return output


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build the Granite Switch technical documentation page")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    try:
        out = build(output=args.output)
    except BuildError as exc:
        print(f"build failed: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {out} ({out.stat().st_size // 1024} KiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
