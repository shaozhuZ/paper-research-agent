"""HTTP API in front of the research agent."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response, StreamingResponse
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from api.uploads import Jobs, stage
from pydantic import BaseModel

from agent.config import DOMAINS, settings
from agent.mcp_tools import ToolCallError
from agent.graph import ResearchAgent
from agent.logging_setup import log_fields, request_id, setup_logging

setup_logging(settings.log_level)
logger = logging.getLogger("api")

# Shared with mcp-server (a docker volume). PDFs go through here instead of
# inside the MCP message, which has a size limit.
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "/data/uploads"))

Language = Literal["English", "Spanish", "French", "Italian"]
QueryDomain = Literal["AI", "Security", "Other", "All"]


class InvokeRequest(BaseModel):
    query: str
    language: Language = "English"
    domain: QueryDomain = "All"


class PaperResult(BaseModel):
    title: str
    url: str = ""


class Context(BaseModel):
    filename: str
    chunk_id: int
    content: str
    locator: dict[str, Any] | None = None


class InvokeResponse(BaseModel):
    answer: str
    papers: list[PaperResult]
    recommended_papers: list[PaperResult] = []
    language: str
    # the chunks the agent retrieved; used to check answers against what it actually saw
    contexts: list[Context] = []
    # turns, tool calls, tokens and timings for this run
    usage: dict[str, Any] = {}


class StatsResponse(BaseModel):
    AI: int = 0
    Security: int = 0
    Other: int = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the MCP session and compiled graph once; every request reuses them.
    app.state.agent = await ResearchAgent.create()
    app.state.jobs = Jobs(app.state.agent, UPLOAD_DIR)
    worker = asyncio.create_task(app.state.jobs.worker())
    app.state.worker = worker
    try:
        yield
    finally:
        worker.cancel()
        try:
            with suppress(asyncio.CancelledError):
                await worker
        finally:
            await app.state.agent.close()


app = FastAPI(title="Research Assistant API", version="1.1", lifespan=lifespan)


REQUESTS = Counter("paper_http_requests", "HTTP responses", ["route", "status"])
DURATION = Histogram("paper_http_seconds", "Time to response headers", ["route"])
STREAM_ERRORS = Counter("paper_stream_errors", "Failed SSE requests")
STREAM_TIME = Histogram("paper_stream_seconds", "SSE generation duration")


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    token = request_id.set(rid)
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        response.headers["x-request-id"] = rid
        return response
    finally:
        route = getattr(request.scope.get("route"), "path", "other")
        REQUESTS.labels(route, str(status)).inc()
        DURATION.labels(route).observe(time.perf_counter() - t0)
        log_fields(
            logger,
            "request",
            method=request.method,
            path=request.url.path,
            status=status,
            latency_ms=round((time.perf_counter() - t0) * 1000),
        )
        request_id.reset(token)


def _agent(request: Request) -> ResearchAgent:
    return request.app.state.agent


@app.get("/ok")
async def ok(request: Request) -> dict[str, Any]:
    return {"status": "ok", "mcp": await _agent(request).toolbox.healthy()}


@app.post("/invoke", response_model=InvokeResponse)
async def invoke(req: InvokeRequest, request: Request) -> InvokeResponse:
    try:
        result = await _agent(request).run(req.query, req.language, req.domain)
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="agent timed out")
    except Exception as e:
        logger.exception("invoke failed")
        # a short reason in the response, so eval logs show why a question failed
        raise HTTPException(status_code=502, detail=f"agent failed: {type(e).__name__}: {str(e)[:200]}")
    return InvokeResponse(**result)


@app.post("/invoke/stream")
async def invoke_stream(req: InvokeRequest, request: Request) -> StreamingResponse:
    """Same as /invoke, as server-sent events: "delta" events with validated answer text, then one "done" event carrying the full /invoke response (or an "error")."""
    agent = _agent(request)

    async def events():
        started = time.perf_counter()
        try:
            async for event in agent.stream(req.query, req.language, req.domain):
                if event["type"] == "done":
                    event = {"type": "done", "result": InvokeResponse(**event["result"]).model_dump()}
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
        except asyncio.TimeoutError:
            STREAM_ERRORS.inc()
            yield f"data: {json.dumps({'type': 'error', 'detail': 'agent timed out'})}\n\n"
        except Exception as e:
            # headers are already sent, so the failure has to travel as an event
            STREAM_ERRORS.inc()
            logger.exception("stream failed")
            detail = f"agent failed: {type(e).__name__}: {str(e)[:200]}"
            yield f"data: {json.dumps({'type': 'error', 'detail': detail}, ensure_ascii=False)}\n\n"

        finally:
            STREAM_TIME.observe(time.perf_counter() - started)

    # no-cache / no buffering so proxies pass each event through as soon as it is written
    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/upload/jobs", status_code=202)
async def submit(request: Request, file: UploadFile = File(...), domain: str = Form(...)):
    if domain not in DOMAINS:
        raise HTTPException(400, "Invalid domain")
    if request.app.state.worker.done():
        raise HTTPException(503, "Index worker unavailable")
    return {"id": await request.app.state.jobs.submit(file, domain)}


@app.get("/upload/jobs/{job_id}")
async def job_status(request: Request, job_id: uuid.UUID):
    job = await asyncio.to_thread(request.app.state.jobs.load, job_id.hex)
    return {k: v for k, v in job.items() if k != "path"}


@app.post("/upload")
async def upload(request: Request, file: UploadFile = File(...), domain: str = Form(...)) -> dict[str, Any]:
    if domain not in DOMAINS:
        raise HTTPException(status_code=400, detail=f"domain must be one of {DOMAINS}")
    saved = await asyncio.to_thread(stage, file, UPLOAD_DIR)
    try:
        detail = await _agent(request).call_tool(
            "index_paper", path=str(saved), filename=file.filename, domain=domain
        )
    except ToolCallError as e:
        if "Index conflict:" in str(e):
            raise HTTPException(409, "Index conflict. Check existing paper.") from e
        logger.exception("upload rejected")
        raise HTTPException(502, "Indexing rejected") from e
    except Exception as e:
        logger.exception("upload failed")
        raise HTTPException(502, "Indexing failed") from e
    return {"status": "ok", "filename": file.filename, "domain": domain, "detail": detail}


@app.get("/stats", response_model=StatsResponse)
async def stats(request: Request) -> StatsResponse:
    try:
        result = await _agent(request).call_tool("get_stats")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"get_stats failed: {e!r}")
    if not isinstance(result, dict):
        raise HTTPException(status_code=503, detail=f"unexpected get_stats result: {result!r}")
    return StatsResponse(**{k: int(result.get(k, 0) or 0) for k in DOMAINS})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
