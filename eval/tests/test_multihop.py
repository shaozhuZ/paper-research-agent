import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_multihop import fuse, unique_parents, key, load
from run_retrieval import score, summarize


def test_gold_provenance():
    source = {q["id"]: q for q in load("questions_single_hop.jsonl")}
    rows = load("questions_multihop.jsonl")
    assert len({q["id"] for q in rows}) == len(rows) == 16
    for q in rows:
        assert q["gold_chunks"] == [source[i]["gold_chunks"][0] for i in q["source_ids"]]
        assert len({key(g) for g in q["gold_chunks"]}) == 2
        assert (q["type"] == "cross_paper") == (len({g["filename"] for g in q["gold_chunks"]}) == 2)


def test_complete_requires_both():
    a, b = ("a", 1), ("b", 1)
    partial = score([a, a], {a, b})
    full = score([a, b], {a, b})
    assert partial["recall@5"] == 0.5 and partial["complete@5"] == 0
    assert summarize([dict(row, latency_ms=1) for row in (partial, full)])["complete@5"] == 0.5
    assert score([], set())["complete@5"] is None


def test_parent_and_fusion():
    assert unique_parents([1, 0, 2], ["a", "a", "b"]) == ["a", "b"]
    assert fuse(["a", "b"], ["b", "c"])[0] == "b"
