"""Tool execution layer: MCP session (real) or in-process registry (tests/offline)."""
import asyncio
import json


def _err(code, msg, retryable=False):
    return {"error": code, "message": msg, "retryable": retryable}


class ToolBox:
    """Calls tools through a connected mcp ClientSession, with timeout + tracing."""

    def __init__(self, session, tracer, timeout=180):
        self.session, self.tracer, self.timeout, self.tools = session, tracer, timeout, []

    async def load(self):
        if self.session is None:
            return self.tools
        try:
            res = await asyncio.wait_for(self.session.list_tools(), self.timeout)
        except asyncio.TimeoutError as e:
            raise TimeoutError(f"MCP list_tools timed out after {self.timeout}s.") from e
        raw_tools = getattr(res, "tools", None)
        if raw_tools is None:
            raise ValueError("MCP list_tools returned an invalid response without 'tools'.")
        self.tools = [
            {
                "name": t.name,
                "description": t.description or "",
                "inputSchema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None),
            }
            for t in raw_tools
        ]
        return self.tools

    def tool_names(self) -> set[str]:
        return {t["name"] for t in self.tools}

    def has_tool(self, name: str) -> bool:
        return any(t["name"] == name for t in self.tools)

    def missing_tools(self, required: set[str] | list[str] | tuple[str, ...]) -> list[str]:
        avail = self.tool_names()
        return sorted(set(required) - avail)

    async def _raw(self, name, args):
        res = await self.session.call_tool(name, args)
        if res is None or not hasattr(res, "content"):
            return _err("malformed_tool_output", f"tool '{name}' returned an invalid MCP response.")
        if getattr(res, "is_error", getattr(res, "isError", False)):
            err_txt = "".join(getattr(c, "text", "") for c in (res.content or []))
            return _err("mcp_call_failed", err_txt or f"tool '{name}' reported an MCP error.", True)
        txt = "".join(getattr(c, "text", "") for c in (res.content or []))
        if not txt.strip():
            return _err("malformed_tool_output", f"tool '{name}' returned empty output.")
        try:
            out = json.loads(txt)
        except Exception:
            return _err("malformed_tool_output", f"tool '{name}' returned non-JSON output.")
        return out if isinstance(out, dict) else {"value": out}

    async def call(self, name, args, agent="") -> dict:
        with self.tracer.span("tool", agent=agent, tool=name, args=args) as box:
            try:
                out = await asyncio.wait_for(self._raw(name, args), self.timeout)
            except asyncio.TimeoutError:
                out = _err("tool_timeout", f"tool '{name}' exceeded {self.timeout}s.", True)
            except Exception as e:
                out = _err("mcp_call_failed", f"call to '{name}' failed ({type(e).__name__}).", True)
            box["ok"] = "error" not in out
            if "error" in out:
                box["error"] = out["error"]
        return out


class RegistryToolBox(ToolBox):
    """In-process toolbox over {name: callable}. Used by tests and offline demos;
    behaves like the MCP one (same contract), without starting a server."""

    def __init__(self, registry: dict, tracer, schemas: list | None = None, timeout=180):
        super().__init__(None, tracer, timeout)
        self.registry = registry
        self.tools = schemas or []

    async def _raw(self, name, args):
        fn = self.registry.get(name)
        if fn is None:
            return _err("unknown_tool", f"no tool named '{name}'.")
        try:
            out = fn(**args)
        except TypeError as e:
            return _err("invalid_input", f"bad arguments for '{name}': {e}")
        return out if isinstance(out, dict) else {"value": out}
