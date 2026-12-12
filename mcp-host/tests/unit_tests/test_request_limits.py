import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langchain_core.messages import AIMessage

from agent.config import Settings
from agent.graph import ResearchAgent
from agent.mcp_tools import MCPToolbox


def make_agent(**settings):
    tools = MagicMock()
    tools.healthy = AsyncMock(return_value=True)
    tools.call = AsyncMock()
    with patch("agent.graph.build_graph"):
        return ResearchAgent(Settings(**settings), MagicMock(), tools)


@pytest.mark.parametrize("values", [
    {"max_inflight": -1}, {"request_timeout_s": float("nan")},
    {"request_timeout_s": 0}, {"fast_context_k": 0}, {"fast_search_k": -1},
])
def test_bad_limits(values):
    with pytest.raises(ValueError):
        Settings(**values)


@pytest.mark.anyio
async def test_dropped_write_is_not_replayed():
    agent = make_agent()
    agent.toolbox.healthy.side_effect = [True, False]
    agent.toolbox.call.side_effect = ConnectionError("lost acknowledgement")
    agent.reconnect = AsyncMock()
    with pytest.raises(ConnectionError):
        await agent.call_tool("index_paper", path="paper.pdf")
    agent.toolbox.call.assert_awaited_once()
    agent.reconnect.assert_not_awaited()


@pytest.mark.anyio
async def test_no_repeat_search_for_single_paper():
    agent = make_agent(agent_mode="fast")
    agent.toolbox.call.return_value = {"results": [
        {"filename": "only.pdf", "content": "passage", "chunk_id": 1}]}
    agent.fast_llm.ainvoke = AsyncMock(return_value=AIMessage(content='{"answer":"yes","sources":[1]}'))
    out = await agent.run("q", "English", "AI")
    assert not out["recommended_papers"]
    agent.toolbox.call.assert_awaited_once()
    assert 0 <= out["usage"]["search_ms"] <= out["usage"]["total_ms"]


@pytest.mark.anyio
async def test_queue_timeout_and_cancellation_release():
    agent = make_agent(max_inflight=1, request_timeout_s=0.1)
    agent._run_request = AsyncMock(return_value={"usage": {}})
    async with agent._slots:
        with pytest.raises(TimeoutError):
            await agent.run("queued", "English", "AI")
    agent._run_request.assert_not_awaited()
    started = asyncio.Event()

    async def blocked(*args):
        started.set()
        await asyncio.Event().wait()

    agent._run_request.side_effect = blocked
    task = asyncio.create_task(agent.run("cancel", "English", "AI"))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    agent._run_request.side_effect = None
    assert (await agent.run("next", "English", "AI"))["usage"]["queue_ms"] >= 0


@pytest.mark.anyio
async def test_loop_deadline_includes_health_check():
    agent = make_agent(agent_mode="loop", request_timeout_s=0.1)
    async def slow_health():
        await asyncio.sleep(1)
        raise AssertionError("health check exceeded the agent deadline")

    agent.toolbox.healthy.side_effect = slow_health
    with pytest.raises(TimeoutError):
        await agent.run("q", "English", "AI")
    agent.toolbox.healthy.assert_awaited_once()


@pytest.mark.anyio
async def test_cancel_during_start_releases_session():
    entered, closed = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def stalled(*args):
        entered.set()
        try:
            await asyncio.Event().wait()
            yield
        finally:
            closed.set()

    box = MCPToolbox("unused")
    with patch("agent.mcp_tools.MultiServerMCPClient") as client:
        client.return_value.session = stalled
        task = asyncio.create_task(box.start())
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert closed.is_set() and box._owner is None


@pytest.mark.anyio
async def test_stream_and_invoke_share_one_limit():
    agent = make_agent(agent_mode="fast", max_inflight=3)
    active = peak = 0

    async def work(query, *args):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            await asyncio.sleep(0.01)
            return {"answer": query, "usage": {}}
        finally:
            active -= 1

    agent._run_request = work

    async def request(i):
        args = (str(i), "English", "AI")
        if i % 2:
            events = [e async for e in agent.stream(*args)]
            return events[-1]["result"]
        return await agent.run(*args)

    outputs = await asyncio.gather(*(request(i) for i in range(30)))
    assert peak == 3 and active == 0
    assert [o["answer"] for o in outputs] == list(map(str, range(30)))
    assert max(o["usage"]["queue_ms"] for o in outputs) > 0
