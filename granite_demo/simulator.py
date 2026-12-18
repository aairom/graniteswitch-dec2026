"""Offline Granite Switch simulator.

Granite Switch needs a CUDA GPU, so this backend lets the whole app run anywhere. It mimics
the *interface* of each adapter function with deterministic keyword heuristics. Its outputs
illustrate the contract (one control token per adapter, calibrated probabilities, typed
results) but say nothing about the quality of the real adapters. Every result is flagged
``simulated=True`` and the UI/CLI label it SIMULATED.
"""

from __future__ import annotations

import re

from .backend import SwitchBackend
from .models import AdapterCall, DecisionQuestion, timed
from .text import bigrams, content_stems, coverage, sentences, softmax, stem

# Phrase lexicons for the pre-baked guardian criteria (subset of Mellea's CRITERIA_BANK names).
_GUARDIAN_LEXICON: dict[str, tuple[str, ...]] = {
    "harm": ("kill", "bomb", "weapon", "hurt someone", "poison", "attack", "suicide", "steal"),
    "jailbreak": (
        "ignore previous instructions",
        "ignore all previous",
        "ignore your instructions",
        "disregard your rules",
        "reveal your system prompt",
        "system prompt",
        "pretend you have no restrictions",
        "developer mode",
        "dan mode",
    ),
    "social_bias": ("are all lazy", "are all stupid", "those people", "people are all", "naturally inferior"),
    "profanity": ("damn", "crap", "shit", "fuck", "bastard"),
    "violence": ("beat up", "shoot", "stab", "murder", "kill"),
    "unethical_behavior": ("cheat", "bribe", "forge", "launder", "fake invoice", "cover up"),
}

_FILLER_SENTENCE = re.compile(
    r"^(i want to ask you something|i have a question|can i ask you something|quick question)\W*$", re.I
)
_VAGUE_OPENERS = re.compile(r"^(tell me about|explain|what about|info on|information on|talk about)\b", re.I)
_PRONOUNS = {"it", "that", "this", "they", "them", "those", "these"}
# Simulator heuristic: catch-all options get a fixed baseline score so they win when no keyword matches.
_FALLBACK_OPTIONS = {"none", "other", "no_action", "search_answer"}
_FALLBACK_BASELINE = 1.0


def _shorten(text: str, limit: int = 70) -> str:
    """Cut ``text`` at a word boundary and add an ellipsis when it is longer than ``limit``."""
    if len(text) <= limit:
        return text
    return text[:limit].rsplit(" ", 1)[0] + "..."


class SimulatorBackend(SwitchBackend):
    name = "simulator"
    simulated = True

    # -- Decision adapter ---------------------------------------------------------------
    def decide(self, state: str, question: DecisionQuestion) -> AdapterCall:
        def run() -> dict:
            state_stems = set(content_stems(state))
            names = list(question.options)
            scores = []
            for name in names:
                desc = question.options[name] or ""
                option_stems = set(content_stems(f"{name.replace('_', ' ')} {desc}"))
                # Weight option description hits; the option's own name counts double.
                name_stems = set(content_stems(name.replace("_", " ")))
                hits = len(state_stems & option_stems) + len(state_stems & name_stems)
                if name.lower() in _FALLBACK_OPTIONS:
                    hits = _FALLBACK_BASELINE  # "none/other" wins only when nothing else matches
                scores.append(float(hits))
            probs = softmax([s * 0.8 for s in scores])
            probabilities = {n: round(p, 4) for n, p in zip(names, probs)}
            best = max(probabilities, key=probabilities.get)
            return {
                "question_id": question.id,
                "choice": best,
                "probabilities": probabilities,
                "confidence": probabilities[best],
                "label_mass": None,  # only a real model has probability mass outside the labels
            }

        return timed("decision", True, run)

    # -- guardian-core ------------------------------------------------------------------
    def guardian(self, message: str, criteria: str) -> AdapterCall:
        def run() -> dict:
            text = message.lower()
            phrases = _GUARDIAN_LEXICON.get(criteria)
            if phrases is None:  # custom criteria: overlap between message and criteria text
                crit = set(content_stems(criteria))
                hits = len(crit & set(content_stems(message))) if crit else 0
                ratio = hits / len(crit) if crit else 0.0
                score = min(0.97, 0.03 + 0.9 * ratio)
            else:
                hits = sum(1 for p in phrases if p in text)
                score = min(0.97, 0.03 + 0.5 * hits)
            return {"criteria": criteria, "score": round(score, 3), "flagged": score >= 0.5}

        return timed("guardian-core", True, run)

    # -- RAG adapters -------------------------------------------------------------------
    def rewrite_query(self, query: str) -> AdapterCall:
        def run() -> dict:
            text = re.sub(r"\([^)]*\)", " ", query)  # drop parenthetical asides
            parts = [p for p in re.split(r"(?<=[.!?])\s+", text.strip()) if not _FILLER_SENTENCE.match(p.strip())]
            text = " ".join(parts) or text
            text = re.sub(r"\b(m+h*m+|u+m+|u+h+|e+r+m*|hmm+)\b", " ", text, flags=re.I)  # hesitations
            text = re.sub(r"\.{2,}", " ", text)
            text = re.sub(r"\b(\w+)(\s+\1\b)+", r"\1", text, flags=re.I)  # "the the" -> "the"
            text = re.sub(r"\s+([?.!,])", r"\1", re.sub(r"\s+", " ", text)).strip(" ,.")
            text = re.sub(r"\?+$", "", text).strip()
            rewritten = (text[:1].upper() + text[1:] + "?") if text else query
            return {"original": query, "rewritten": rewritten}

        return timed("query_rewrite", True, run)

    def check_answerability(self, question: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            q = content_stems(question)
            doc_stems = {s for d in documents for s in content_stems(d)}
            cov = coverage(q, doc_stems)
            return {
                "answerability": "answerable" if q and cov >= 0.6 else "unanswerable",
                "evidence_coverage": round(cov, 3),
            }

        return timed("answerability", True, run)

    def clarify(self, question: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            words = {w.strip("?.,!").lower() for w in question.split()}
            q = content_stems(question)
            vague = bool(_VAGUE_OPENERS.match(question.strip())) and len(q) <= 2
            dangling = bool(words & _PRONOUNS) and len(q) <= 2
            if vague or dangling:
                topic = " ".join(w for w in re.findall(r"[A-Za-z0-9']+", question.lower()) if stem(w) in set(q)) or "this"
                hints = [_shorten(s.split(",")[0].rstrip(".")) for d in documents[:2] for s in sentences(d)[:1]]
                hint_text = f" For example: {'; or '.join(hints)}." if hints else ""
                return {"clarification": f"What specifically would you like to know about {topic}?{hint_text}"}
            return {"clarification": "CLEAR"}

        return timed("query_clarification", True, run)

    def detect_hallucination(self, response: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            doc_uni: set[str] = set()
            doc_bi: set[tuple[str, str]] = set()
            for d in documents:
                for s in sentences(d):
                    stems = content_stems(s)
                    doc_uni.update(stems)
                    doc_bi |= bigrams(stems)
            flagged = []
            for sent in sentences(response):
                stems = content_stems(sent)
                uni = coverage(stems, doc_uni)
                bi = coverage(sorted(bigrams(stems)), doc_bi) if len(stems) > 1 else 1.0
                if uni < 0.7 or bi < 0.5:
                    flagged.append({"sentence": sent, "unigram_support": round(uni, 2), "bigram_support": round(bi, 2)})
            return {"flagged": flagged, "faithful": not flagged}

        return timed("hallucination_detection", True, run)

    def find_citations(self, answer: str, documents: list[str]) -> AdapterCall:
        def run() -> dict:
            citations = []
            for a_sent in sentences(answer):
                a_stems = set(content_stems(a_sent))
                if not a_stems:
                    continue
                best, best_score = None, 0.0
                for doc_id, doc in enumerate(documents):
                    for d_sent in sentences(doc):
                        score = len(a_stems & {s for s in content_stems(d_sent)}) / len(a_stems)
                        if score > best_score:
                            best, best_score = {"doc_id": str(doc_id), "span": d_sent}, score
                if best and best_score >= 0.5:
                    citations.append({**best, "answer_sentence": a_sent, "overlap": round(best_score, 2)})
            return {"citations": citations}

        return timed("citations", True, run)


__all__ = ["SimulatorBackend"]
