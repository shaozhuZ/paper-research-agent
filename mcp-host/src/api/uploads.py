"""Atomic PDF staging and single-worker upload jobs for the Compose host."""
import asyncio
import hashlib
import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

from fastapi import HTTPException
from prometheus_client import Counter, Gauge
from pypdf import PdfReader

from agent.logging_setup import request_id
from agent.mcp_tools import ToolCallError

logger = logging.getLogger(__name__)
MAX_BYTES = int(os.getenv("MAX_PDF_BYTES", "26214400"))
CAPACITY = int(os.getenv("UPLOAD_QUEUE_SIZE", "16"))
if min(MAX_BYTES, CAPACITY) < 1:
    raise ValueError("Upload limits must be positive")
JOBS = Counter("paper_jobs", "Index job outcomes", ["outcome"])
WAITING = Gauge("paper_jobs_waiting", "Queued PDF jobs")


def stage(file, directory: Path):
    name = file.filename or ""
    if (not name.lower().endswith(".pdf") or len(name.encode()) > 1024
            or any(c in name for c in "/\\") or not name.isprintable()):
        raise HTTPException(400, "Invalid PDF filename")
    directory.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            while block := file.file.read(1024 * 1024):
                if tmp.tell() + len(block) > MAX_BYTES:
                    raise HTTPException(413, "PDF exceeds size limit")
                tmp.write(block)
                digest.update(block)
            tmp.flush()
            tmp.seek(0)
            if tmp.read(5) != b"%PDF-":
                raise HTTPException(415, "Expected a PDF")
            try:
                reader = PdfReader(tmp)
                if reader.is_encrypted or not reader.pages:
                    raise ValueError
            except Exception:
                raise HTTPException(422, "Unreadable, empty or encrypted PDF") from None
            saved = directory / (digest.hexdigest() + ".pdf")
            os.replace(path, saved)
            return saved
        finally:
            path.unlink(missing_ok=True)


class Jobs:
    """One host process owns this spool. Never replay an ambiguous in-flight write."""
    def __init__(self, agent, directory):
        self.agent = agent
        self.directory = directory / ".jobs"
        self.queue = asyncio.Queue(maxsize=CAPACITY)
        self.admitted = 0
        # Snapshot before the host starts accepting new submissions.
        self.recovery = sorted(self.directory.glob("*.json"))

    def save(self, job):
        self.directory.mkdir(exist_ok=True, parents=True)
        path = self.directory / (job["id"] + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(job), encoding="utf-8")
        os.replace(tmp, path)

    def load(self, job_id):
        path = self.directory / (job_id + ".json")
        if not path.is_file():
            raise HTTPException(404, "Unknown job")
        return json.loads(path.read_text(encoding="utf-8"))

    async def submit(self, file, domain):
        if self.admitted >= CAPACITY:
            raise HTTPException(429, "Upload queue full", headers={"Retry-After": "5"})
        self.admitted += 1
        try:
            saved = await asyncio.to_thread(stage, file, self.directory.parent)
            job = dict(id=uuid.uuid4().hex, status="queued", filename=file.filename,
                       domain=domain, path=str(saved), request_id=request_id.get())
            await asyncio.to_thread(self.save, job)
            self.queue.put_nowait(job)
            WAITING.inc()
            return job["id"]
        except BaseException:
            self.admitted -= 1
            raise

    async def worker(self):
        # Drain the previous process's durable queue before accepting new work here.
        for path in self.recovery:
            job = await asyncio.to_thread(self.load, path.stem)
            if job["status"] == "running":
                job.update(status="failed", error="Interrupted during indexing. Check before resubmitting.")
                await asyncio.to_thread(self.save, job)
            elif job["status"] == "queued":
                await self.process(job)
        self.recovery.clear()
        while True:
            job = await self.queue.get()
            WAITING.dec()
            try:
                await self.process(job)
            finally:
                self.admitted -= 1
                self.queue.task_done()

    async def process(self, job):
        token = request_id.set(job["request_id"])
        try:
            job["status"] = "running"
            await asyncio.to_thread(self.save, job)
            result = await self.agent.call_tool("index_paper", **{k: job[k] for k in ("path", "filename", "domain")})
            job.update(status="done", detail=result)
        except ToolCallError as exc:
            logger.exception("Index job %s rejected", job["id"])
            conflict = "Index conflict:" in str(exc)
            job.update(status="failed", error="Index conflict. Check existing paper." if conflict else
                       "Indexing rejected. Check the PDF and server logs.")
        except Exception:
            logger.exception("Index job %s failed", job["id"])
            job.update(status="failed", error="Index failed. Check server logs with the request ID.")
        finally:
            request_id.reset(token)
        JOBS.labels(job["status"]).inc()
        await asyncio.to_thread(self.save, job)
