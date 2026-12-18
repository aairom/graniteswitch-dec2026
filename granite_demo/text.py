"""Small, dependency-free text helpers used by the offline simulator."""

from __future__ import annotations

import math
import re

STOPWORDS = frozenset(
    """a an the of to in on at for from by with and or but if then so is are was were be been being am
    do does did done have has had having i me my we our you your he she it its they them their this that
    these those what which who whom whose when where why how can could should would will shall may might
    must please tell about explain give show want ask something know need help get just also as than not
    no yes into out up down over under again more most some any each other such only own same too very
    s t don now there here me us many much""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


def stem(word: str) -> str:
    """Very crude suffix stripping, good enough for keyword overlap (expense/expenses -> expens)."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    return word


def content_stems(text: str) -> list[str]:
    """Lower-cased, stop-word-free, stemmed tokens of ``text`` in order."""
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split ``text`` into non-empty sentences."""
    return [s.strip() for s in _SENTENCE.split(text.strip()) if s.strip()]


def bigrams(stems: list[str]) -> set[tuple[str, str]]:
    return set(zip(stems, stems[1:]))


def coverage(needle: list[str], haystack: set) -> float:
    """Fraction of ``needle`` items present in ``haystack`` (1.0 for an empty needle)."""
    if not needle:
        return 1.0
    return sum(1 for item in needle if item in haystack) / len(needle)


def softmax(scores: list[float]) -> list[float]:
    """Numerically stable softmax."""
    if not scores:
        return []
    peak = max(scores)
    exps = [math.exp(s - peak) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]
