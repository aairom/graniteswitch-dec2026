"""Tests for granite_demo.text."""

from granite_demo.text import bigrams, content_stems, coverage, sentences, softmax, stem


def test_stem_merges_plural_and_singular():
    assert stem("expenses") == stem("expense")
    assert stem("policies") == "policy"


def test_content_stems_drop_stopwords():
    assert "the" not in content_stems("the the the")
    assert "capital" in content_stems("What is the capital of France?")


def test_sentences_bigrams_coverage():
    assert sentences("One. Two! Three?") == ["One.", "Two!", "Three?"]
    assert bigrams(["a", "b", "c"]) == {("a", "b"), ("b", "c")}
    assert coverage([], {"a"}) == 1.0
    assert coverage(["a", "b"], {"a"}) == 0.5


def test_softmax_sums_to_one_and_handles_empty():
    probs = softmax([0.0, 0.0, 10.0])
    assert abs(sum(probs) - 1.0) < 1e-9 and probs[2] > 0.99
    assert softmax([]) == []
