import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Cache
import mcp_tool_server as server


def test_concurrent_cache_generation():
    cache = Cache("test", 2, 10)
    started, release = Event(), Event()

    def old():
        started.set()
        assert release.wait(2)
        return "stale"

    with ThreadPoolExecutor(4) as pool:
        task = pool.submit(cache.get, "k", old)
        assert started.wait(1)
        cache.clear()
        assert cache.get("k", lambda: "new") == "new"
        release.set()
        assert task.result() == "stale"
        assert cache.get("k", old) == "new"


def test_ttl_eviction_and_failures():
    cache = Cache("test", 1, 0.01)
    with pytest.raises(ValueError):
        cache.get("x", lambda: int("error"))
    assert cache.get("x", lambda: 1) == 1
    assert cache.get("y", lambda: 2) == 2
    assert cache.get("x", lambda: 3) == 3
    time.sleep(0.02)
    assert cache.get("x", lambda: 4) == 4


def test_concurrent_search_and_eval_bypass(monkeypatch):
    for attr in ("SEARCH", "VECTORS"):
        monkeypatch.setattr(server, attr, Cache(attr, 10, 30))
    monkeypatch.setattr(server, "RETRIEVAL_MODE", "dense")
    monkeypatch.setattr(server, "RETRIEVAL_RERANK", False)
    monkeypatch.setattr(server, "ensure_loaded", lambda: None)
    monkeypatch.setattr(server, "get_client", MagicMock())
    emb = MagicMock()
    monkeypatch.setattr(server, "get_embeddings", lambda: emb)
    search = MagicMock(side_effect=lambda *a, **kw: time.sleep(.02) or [{"filename": "a"}])
    monkeypatch.setattr(server.retrieval, "search", search)
    with ThreadPoolExecutor(8) as pool:
        assert len(list(pool.map(server.vector_search, ["q"] * 12))) == 12
    assert search.call_count == emb.embed_query.call_count == 1
    server.vector_search("q", "AI")
    assert search.call_count == 2 and emb.embed_query.call_count == 1
    server.retrieve("q")
    assert search.call_count == 3 and emb.embed_query.call_count == 2


def test_duplicate_insert_and_conflict(monkeypatch, tmp_path):
    from types import SimpleNamespace
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)
    def split(data, *args):
        return [SimpleNamespace(page_content=data.decode(), metadata={"chunk_id": 0, "locator": {}})]
    monkeypatch.setattr(server, "split_pdf", split)
    monkeypatch.setattr(server, "validate_collection", lambda *args: None)
    client, emb = MagicMock(), MagicMock()
    client.describe_collection.return_value = {"fields": [{"name": "locator"}]}
    rows = []
    client.query.side_effect = lambda *a, **kw: list(rows)
    client.insert.side_effect = lambda name, batch: rows.extend(batch) or {"insert_count": len(batch)}
    emb.embed_documents.return_value = [[1, 2]]
    monkeypatch.setattr(server, "get_client", lambda: client)
    monkeypatch.setattr(server, "get_embeddings", lambda: emb)
    cache = Cache("test", 2, 60)
    monkeypatch.setattr(server, "SEARCH", cache)
    cache.get("q", lambda: "old")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: server.index_paper(str(path), "a.pdf", "AI"), range(4)))
    assert sum(r["duplicate"] for r in results) == 3
    assert cache.get("q", lambda: "new") == "new"
    assert server.index_paper(str(path), "renamed.pdf", "AI")["filename"] == "a.pdf"
    path.write_bytes(b"%PDF-1.5")
    with pytest.raises(ValueError, match="conflict"):
        server.index_paper(str(path), "a.pdf", "AI")
    assert client.insert.call_count == emb.embed_documents.call_count == 1


def test_rerank_degradation_is_not_cached(monkeypatch):
    monkeypatch.setattr(server, "SEARCH", Cache("test", 5, 60))
    monkeypatch.setattr(server, "RETRIEVAL_RERANK", True)
    search = MagicMock(side_effect=[{"results": [1], "reranked": False},
                                    {"results": [2], "reranked": True}])
    monkeypatch.setattr(server, "_search", search)
    assert server.vector_search("q")["results"] == [1]
    assert server.vector_search("q")["results"] == [2]
    assert server.vector_search("q")["results"] == [2]
    assert search.call_count == 2
