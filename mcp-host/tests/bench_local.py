"""Exercise the real HTTP host and local fake MCP with a scripted model."""
import asyncio
import json
from dataclasses import replace
from pathlib import Path
import sys
import tempfile

import uvicorn
from langchain_core.messages import AIMessage
from integration_tests.test_agent_e2e import ScriptedLLM, _free_port, _start, _cfg
import api.apiserver as server

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from load_test import benchmark


async def main():
    port = _free_port()
    proc = _start(port)
    create = server.ResearchAgent.create
    cfg = replace(_cfg(port), agent_mode="fast", max_inflight=4)
    model = ScriptedLLM(script=[AIMessage(content='{"answer":"Soft targets.","sources":[1]}') for _ in range(120)])
    server.ResearchAgent.create = staticmethod(lambda: create(cfg, llm=model))
    http_port = _free_port()
    app = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=http_port, log_level="error"))
    with tempfile.TemporaryDirectory() as folder:
        server.UPLOAD_DIR = Path(folder)
        task = asyncio.create_task(app.serve())
        try:
            async with asyncio.timeout(30):
                while not app.started:
                    if task.done():
                        raise RuntimeError("host startup failed")
                    await asyncio.sleep(.05)
            report = await benchmark(f"http://127.0.0.1:{http_port}/invoke", 120, 8, "What is distillation?")
            print(json.dumps(report))
            if report["errors"]:
                raise RuntimeError("failed requests")
        finally:
            app.should_exit = True
            try:
                await task
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    asyncio.run(main())
