import json

import pytest
from fastapi.testclient import TestClient

import api.apiserver as server


class FakeToolbox:
    async def healthy(self):
        return True

    async def call(self, name, **kw):
        if name == "get_stats":
            return {"AI": 3, "Security": 2, "Other": 1}
        if name == "index_paper":
            return {"filename": kw["filename"], "chunks_indexed": 5}
        raise AssertionError(name)


class FakeAgent:
    def __init__(self):
        self.toolbox = FakeToolbox()
        self.calls = []

    async def call_tool(self, name, **kw):
        return await self.toolbox.call(name, **kw)

    async def run(self, query, language, domain):
        self.calls.append((query, language, domain))
        if query == "boom":
            raise RuntimeError("vector_search failed: 503 from embedding API")
        return {
            "answer": "ok",
            "papers": [{"title": "p1", "url": "u1"}],
            "recommended_papers": [],
            "language": language,
        }

    async def stream(self, query, language, domain):
        if query == "boom":
            yield {"type": "delta", "text": "partial"}
            raise RuntimeError("model connection reset")
        for piece in ("Hel", "lo"):
            yield {"type": "delta", "text": piece}
        yield {"type": "done", "result": {"answer": "Hello", "papers": [], "language": language, "_private": 1}}

    async def close(self):
        pass


@pytest.fixture()
def client(monkeypatch, tmp_path):
    fake = FakeAgent()
    monkeypatch.setattr(server, "UPLOAD_DIR", tmp_path)

    async def create(*a, **k):
        return fake

    monkeypatch.setattr(server.ResearchAgent, "create", staticmethod(create))
    with TestClient(server.app) as c:
        c.fake = fake
        c.upload_dir = tmp_path
        yield c


def test_invoke_contract_and_request_id(client):
    r = client.post("/invoke", json={"query": "q", "language": "French", "domain": "AI"},
                    headers={"x-request-id": "abc"})
    assert r.status_code == 200
    assert r.headers["x-request-id"] == "abc"
    assert r.json()["papers"] == [{"title": "p1", "url": "u1"}]
    assert client.fake.calls == [("q", "French", "AI")]


def test_invoke_rejects_unknown_domain(client):
    assert client.post("/invoke", json={"query": "q", "domain": "Bio"}).status_code == 422


def pdf():
    import io
    from pypdf import PdfWriter
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buf)
    return buf.getvalue()


def test_upload_validates_domain(client):
    r = client.post("/upload", files={"file": ("a.pdf", pdf())}, data={"domain": "Bio"})
    assert r.status_code == 400
    r = client.post("/upload", files={"file": ("a.pdf", pdf())}, data={"domain": "AI"})
    assert r.status_code == 200 and r.json()["detail"]["chunks_indexed"] == 5
    # the PDF is saved under its content hash and passed to the tool by path
    saved = list(client.upload_dir.glob("*.pdf"))
    assert len(saved) == 1 and saved[0].read_bytes() == pdf()


def test_stats_and_ok(client):
    assert client.get("/stats").json() == {"AI": 3, "Security": 2, "Other": 1}
    assert client.get("/ok").json() == {"status": "ok", "mcp": True}


def test_invoke_failure_reports_reason(client):
    r = client.post("/invoke", json={"query": "boom", "domain": "AI"})
    assert r.status_code == 502
    assert r.json()["detail"] == "agent failed: RuntimeError: vector_search failed: 503 from embedding API"


def _events(resp):
    return [json.loads(line[len("data: "):]) for line in resp.text.splitlines() if line.startswith("data: ")]


def test_invoke_stream_sends_deltas_then_result(client):
    r = client.post("/invoke/stream", json={"query": "q", "domain": "AI"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = _events(r)
    assert [e["type"] for e in events] == ["delta", "delta", "done"]
    assert "".join(e["text"] for e in events[:2]) == "Hello"
    # the final event has the /invoke response shape (defaults filled, private keys dropped)
    assert events[-1]["result"]["answer"] == "Hello"
    assert events[-1]["result"]["contexts"] == [] and "_private" not in events[-1]["result"]


def test_invoke_stream_reports_errors_as_an_event(client):
    events = _events(client.post("/invoke/stream", json={"query": "boom", "domain": "AI"}))
    assert [e["type"] for e in events] == ["delta", "error"]
    assert events[-1]["detail"] == "agent failed: RuntimeError: model connection reset"


def test_upload_limits(client, monkeypatch):
    for name, data, status in [("bad.txt", pdf(), 400), ("fake.pdf", b"abc", 415),
                               ("broken.pdf", b"%PDF-1.4", 422)]:
        response = client.post("/upload", files={"file": (name, data)}, data={"domain": "AI"})
        assert response.status_code == status
    monkeypatch.setattr("api.uploads.MAX_BYTES", 12)
    response = client.post("/upload/jobs", files={"file": ("x.pdf", pdf())}, data={"domain": "AI"})
    assert response.status_code == 413
    assert not list(client.upload_dir.glob("*.pdf"))


def test_background_upload(client):
    import time
    r = client.post("/upload/jobs", files={"file": ("x.pdf", pdf())}, data={"domain": "AI"})
    assert r.status_code == 202
    for _ in range(100):
        job = client.get("/upload/jobs/" + r.json()["id"]).json()
        if job["status"] == "done":
            break
        time.sleep(0.01)
    assert job["detail"]["chunks_indexed"] == 5
    assert "path" not in job and job["request_id"] == r.headers["x-request-id"]
    metrics = client.get("/metrics").text
    assert "paper_http_seconds" in metrics and job["id"] not in metrics
    assert 'paper_jobs_total{outcome="done"}' in metrics


@pytest.mark.anyio
async def test_recover_jobs_without_replaying_running(tmp_path):
    import asyncio
    from api.uploads import Jobs
    from unittest.mock import AsyncMock
    agent = AsyncMock()
    agent.call_tool.return_value = {"chunks_indexed": 1}
    old = Jobs(agent, tmp_path)
    for state in ("queued", "running", "done"):
        old.save(dict(id=state, status=state, path="x", domain="AI", filename="a.pdf", request_id="r"))
    jobs = Jobs(agent, tmp_path)
    worker = asyncio.create_task(jobs.worker())
    try:
        async with asyncio.timeout(3):
            while jobs.recovery:
                await asyncio.sleep(0.01)
        assert jobs.load("queued")["status"] == "done"
        assert jobs.load("running")["status"] == "failed"
        agent.call_tool.assert_awaited_once()
    finally:
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker


@pytest.mark.anyio
async def test_full_queue_rejects_before_staging(tmp_path, monkeypatch):
    from api import uploads
    monkeypatch.setattr(uploads, "CAPACITY", 1)
    jobs = uploads.Jobs(FakeAgent(), tmp_path)
    jobs.admitted = 1
    with pytest.raises(server.HTTPException) as exc:
        await jobs.submit(None, "AI")
    assert exc.value.status_code == 429
    assert not list(tmp_path.iterdir())
