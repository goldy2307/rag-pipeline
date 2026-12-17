import math

import pytest

from rag.embeddings import OFFLINE_EMBEDDERS, get_embedder


def cos(a, b):
    return sum(x * y for x, y in zip(a, b))


@pytest.mark.parametrize("name", OFFLINE_EMBEDDERS)
def test_deterministic_and_normalised(name):
    e = get_embedder(name)
    v1, v2 = e.embed(["remote work policy"])[0], e.embed(["remote work policy"])[0]
    assert v1 == v2
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-6)


@pytest.mark.parametrize("name", OFFLINE_EMBEDDERS)
def test_related_text_scores_higher_than_unrelated(name):
    e = get_embedder(name)
    q, near, far = e.embed(["hotel limit per night", "hotel stays capped per night",
                            "password rotation every 180 days"])
    assert cos(q, near) > cos(q, far)


def test_char_model_tolerates_typos_better_than_word_model():
    word, char = get_embedder("hash-word"), get_embedder("hash-char")
    def sim(e):
        a, b = e.embed(["reimbursement deadline", "reimbursment deadlin"])
        return cos(a, b)
    assert sim(char) > sim(word)


def test_unknown_embedder_rejected():
    with pytest.raises(ValueError):
        get_embedder("nope")
