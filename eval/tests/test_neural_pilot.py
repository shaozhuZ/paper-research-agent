import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neural_pilot import compare, corpus_for, load


def test_original_ids_and_text_are_required():
    sources = load("questions_single_hop.jsonl")
    corpus = corpus_for(None, sources)
    rows = [dict(domain="AI", filename=f, chunk_id=i, text=text) for (f, i), text in corpus.items()]
    assert corpus_for(rows, sources) == corpus
    for invalid in (rows[1:], rows + rows[:1], [dict(rows[0], text="changed"), *rows[1:]],
                    [dict(rows[0], profile="layout-v1"), *rows[1:]]):
        with pytest.raises(ValueError):
            corpus_for(invalid, sources)


def test_candidate_boundaries():
    np = pytest.importorskip("numpy")
    pytest.importorskip("rank_bm25")
    corpus = {("paper", i): f"word{i} " * 60 for i in range(7)}
    q = dict(id="test", type="multi_passage", question="word6",
             gold_chunks=[dict(filename="paper", chunk_id=i) for i in [0, 6]])

    def encode(texts):
        return np.ones((len(texts), 1))

    def rerank(pairs):
        assert len(set(pairs)) == len(pairs)
        assert all(text in corpus.values() for _, text in pairs)
        return np.array([int(text[4]) for _, text in pairs])

    results = {r["method"]: r for r in compare(corpus, [q], encode, rerank, 5)}
    assert len(results) == 6
    assert results["dense_rr"]["top5"] == results["child_rr"]["top5"] == list(corpus)[:5][::-1]
    assert results["dense_rr"]["recall"] == 0.5
    assert not results["dense_rr"]["complete"]
    assert results["bm25"]["complete"]
