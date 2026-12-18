"""One-off structural validation of the generated documentation page (unclosed/mismatched tags, ids)."""
import sys
from html.parser import HTMLParser
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
PAGE = (BASE / "Docs" / "granite-switch-technical-documentation.html").resolve()
if not PAGE.is_relative_to(BASE):
    sys.exit("page path escapes the project")

VOID = {"meta", "link", "br", "hr", "img", "input", "source", "col", "area", "base", "wbr", "path", "rect", "circle", "line", "polyline", "polygon", "ellipse", "stop", "use"}


class V(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.errors, self.ids = [], [], []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            self.ids.append(d["id"])
        if tag not in VOID:
            self.stack.append((tag, self.getpos()))

    def handle_startendtag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            self.ids.append(d["id"])

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1][0] != tag:
            self.errors.append(f"unexpected </{tag}> at {self.getpos()}, open: {self.stack[-1] if self.stack else None}")
            for i in range(len(self.stack) - 1, -1, -1):
                if self.stack[i][0] == tag:
                    del self.stack[i:]
                    break
        else:
            self.stack.pop()


text = PAGE.read_text(encoding="utf-8")
v = V()
v.feed(text)
dups = sorted({i for i in v.ids if v.ids.count(i) > 1})
print("doctype:", text.lstrip().lower().startswith("<!doctype html>"))
print("errors:", v.errors[:10])
print("unclosed:", v.stack[:10])
print("duplicate ids:", dups)
print("ids:", len(v.ids))
sys.exit(1 if v.errors or v.stack or dups else 0)
