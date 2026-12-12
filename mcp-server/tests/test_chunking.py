import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chunking


def test_pages_and_doi(monkeypatch):
    monkeypatch.setattr(chunking, "CHUNK_SIZE", 14)
    monkeypatch.setattr(chunking, "CHUNK_OVERLAP", 0)
    chunks = chunking.split_pages(["  ", "alpha", "beta", "longer text"], "x", "AI", "10.1234/test")
    assert [c.page_content for c in chunks] == ["alpha\n\nbeta", "longer text"]
    assert chunks[0].metadata["locator"] == {"page": 2, "end_page": 3, "doi": "10.1234/test"}
    assert chunks[1].metadata["locator"]["page"] == 4
    assert [c.metadata["chunk_id"] for c in chunks] == [0, 1]


def test_doi():
    assert chunking.document_doi("10.1234/meta", "doi:10.1234/header") == "10.1234/meta"
    assert chunking.document_doi("", "Title\nhttps://doi.org/10.1234/A") == "10.1234/A"
    assert chunking.document_doi("", "doi:10.1234/a\ndoi:10.1234/b") is None
    assert chunking.document_doi("", "See 10.1234/other") is None


def test_layout_blocks():
    blocks = list(chunking.layout_blocks("2 Results\nText.\nTable 1\nA     B\n1     2\n\nx = y + z"))
    assert [b[1] for b in blocks] == ["heading", "text", "table", "equation"]
    assert blocks[2] == ("2 Results", "table", "Table 1\nA     B\n1     2")
    assert blocks[-1][0] == "2 Results"
