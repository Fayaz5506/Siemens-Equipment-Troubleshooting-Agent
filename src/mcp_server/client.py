"""Official MCP stdio client with a persistent background ClientSession for fast tool calls."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import json
import os
import sys
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from src.config import PROJECT_ROOT


def _parse_tool_result(result: Any) -> Any:
    """Extract Python object from an MCP CallToolResult."""
    if getattr(result, "isError", False):
        err_texts = [
            getattr(c, "text", str(c)) for c in (getattr(result, "content", None) or [])
        ]
        raise RuntimeError(f"MCP tool error: {' '.join(err_texts)}")

    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        return structured

    content = getattr(result, "content", None) or []
    if not content:
        return []

    parsed_items: list[Any] = []
    for item in content:
        txt = getattr(item, "text", None)
        if txt is None:
            parsed_items.append(str(item))
            continue
        try:
            parsed_items.append(json.loads(txt))
        except json.JSONDecodeError:
            parsed_items.append(txt)

    if len(parsed_items) == 1:
        return parsed_items[0]
    return parsed_items


def _server_params() -> StdioServerParameters:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{PROJECT_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(PROJECT_ROOT)
    )
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server.server"],
        env=env,
        cwd=str(PROJECT_ROOT),
    )


@asynccontextmanager
async def open_mcp_session() -> AsyncIterator[ClientSession]:
    """Open an initialized MCP ClientSession over stdio transport."""
    params = _server_params()
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            yield session


class _PersistentMCPWorker:
    """Background daemon loop maintaining a single warm MCP stdio ClientSession."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call_lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._stop_event: asyncio.Event | None = None
        self._ready = threading.Event()
        self._init_error: BaseException | None = None

    def _start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._session is not None:
                return
            self._ready.clear()
            self._init_error = None
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="mcp-stdio-worker")
            self._thread.start()
            self._ready.wait(timeout=60)
            if self._init_error is not None:
                raise RuntimeError(f"Failed to start MCP stdio session: {self._init_error}")
            if self._session is None:
                raise RuntimeError("Timed out initializing MCP stdio session.")

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._session_lifecycle())
        finally:
            loop.close()
            self._loop = None
            self._session = None

    async def _session_lifecycle(self) -> None:
        self._stop_event = asyncio.Event()
        try:
            async with open_mcp_session() as session:
                self._session = session
                self._ready.set()
                await self._stop_event.wait()
        except BaseException as exc:
            self._init_error = exc
            self._ready.set()
        finally:
            self._session = None

    def call_tool(self, tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
        with self._call_lock:
            self._start()
            assert self._loop is not None and self._session is not None
            fut = asyncio.run_coroutine_threadsafe(
                self._session.call_tool(tool_name, arguments=arguments or {}),
                self._loop,
            )
            result = fut.result(timeout=60)
            return _parse_tool_result(result)

    def list_tools(self) -> list[str]:
        with self._call_lock:
            self._start()
            assert self._loop is not None and self._session is not None
            fut = asyncio.run_coroutine_threadsafe(self._session.list_tools(), self._loop)
            res = fut.result(timeout=30)
            return [t.name for t in getattr(res, "tools", [])]

    def close(self) -> None:
        if self._loop is not None and self._stop_event is not None:
            try:
                self._loop.call_soon_threadsafe(self._stop_event.set)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3)


_WORKER = _PersistentMCPWorker()
atexit.register(_WORKER.close)


async def call_mcp_tool(tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Invoke a single MCP tool over stdio and return its decoded JSON payload."""
    async with open_mcp_session() as session:
        result = await session.call_tool(tool_name, arguments=arguments or {})
        return _parse_tool_result(result)


async def call_mcp_tools_batch(
    calls: list[tuple[str, dict[str, Any]]],
) -> list[Any]:
    """Invoke multiple MCP tools sequentially within a single stdio session."""
    async with open_mcp_session() as session:
        outputs: list[Any] = []
        for tool_name, arguments in calls:
            result = await session.call_tool(tool_name, arguments=arguments)
            outputs.append(_parse_tool_result(result))
        return outputs


def call_mcp_tool_sync(tool_name: str, arguments: dict[str, Any] | None = None) -> Any:
    """Call an MCP tool over the persistent stdio ClientSession."""
    try:
        return _WORKER.call_tool(tool_name, arguments)
    except Exception:
        # Reset session once on transport failure and retry
        _WORKER.close()
        return _WORKER.call_tool(tool_name, arguments)


def list_mcp_tools_sync() -> list[str]:
    """List tool names exposed by the MCP stdio server."""
    return _WORKER.list_tools()


def call_mcp_tools_batch_sync(calls: list[tuple[str, dict[str, Any]]]) -> list[Any]:
    """Execute a batch of MCP tool calls using the persistent stdio ClientSession."""
    return [call_mcp_tool_sync(name, args) for name, args in calls]
