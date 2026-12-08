"""Thin LiteLLM wrapper: API-key check, Ollama local support, timeout, retries, tracing."""
import asyncio
import json
import os
import re
from types import SimpleNamespace

_RETRY_NAMES = ("Timeout", "RateLimit", "ServiceUnavailable", "APIConnection", "InternalServer", "BadGateway")
_NATIVE_TOOLS_UNSUPPORTED: set[str] = set()


class MissingApiKey(Exception):
    pass


def check_api_key(model: str):
    """Raise MissingApiKey if the provider key is absent (value is never printed)."""
    if model.startswith(("ollama/", "ollama_chat/")):
        return
    if model.startswith("gemini/"):
        if not os.environ.get("GEMINI_API_KEY") and os.environ.get("API_KEY"):
            os.environ["GEMINI_API_KEY"] = os.environ["API_KEY"]      # legacy name used in the old README
        if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
            raise MissingApiKey("GEMINI_API_KEY is not set (copy .env.example to .env).")
    elif model.startswith("groq/") and not os.environ.get("GROQ_API_KEY"):
        raise MissingApiKey("GROQ_API_KEY is not set.")


def _extract_json_obj(text: str):
    """Best-effort extraction of a JSON object from LLM text."""
    s = (text or "").strip()
    if not s:
        return None
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    else:
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            s = s[start:end + 1]
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _prompt_tool_messages(messages: list, tools: list) -> list:
    """Convert OpenAI-style tool messages/schemas into plain prompt messages for models without native tool-calling."""
    called = {m.get("name") for m in messages if m.get("role") == "tool"}
    tool_lines = []
    for t in tools:
        fn = t.get("function", {})
        name = fn.get("name", "")
        if name in called:
            continue
        desc = (fn.get("description") or "").splitlines()[0]
        tool_lines.append(f"- {name}: {desc}")
    if tool_lines:
        instruction = (
            "\n\nRemaining tools to call (all required data/file arguments are bound by the system; pass {} as arguments):\n"
            + "\n".join(tool_lines)
            + "\nRespond ONLY with a single valid JSON object:\n"
            '  To call tools: {"tool_calls": [{"name": "<tool_name>", "arguments": {}}]}\n'
            '  When finished: {"done": true, "final": "<short response or DONE>"}'
        )
    else:
        instruction = '\n\nAll tools have been called. Respond ONLY with JSON: {"done": true, "final": "DONE"}'
    out = []
    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            out.append({"role": "system", "content": (m.get("content") or "") + (instruction if i == 0 else "")})
        elif role == "assistant" and m.get("tool_calls"):
            names = [c["function"]["name"] for c in m["tool_calls"]]
            out.append({"role": "assistant", "content": json.dumps({"tool_calls": [{"name": n, "arguments": {}} for n in names]})})
        elif role == "tool":
            out.append({"role": "user", "content": f"Tool '{m.get('name')}' result:\n{m.get('content')}"})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out


def _parse_prompt_tool_response(content: str, allowed_names: set[str]):
    """Turn a JSON tool-call response into an OpenAI-compatible message object."""
    obj = _extract_json_obj(content)
    calls = []
    if obj and isinstance(obj.get("tool_calls"), list):
        for idx, tc in enumerate(obj["tool_calls"]):
            if not isinstance(tc, dict):
                continue
            name = tc.get("name")
            if not name or name not in allowed_names:
                continue
            args = tc.get("arguments")
            if not isinstance(args, dict):
                args = {}
            calls.append(SimpleNamespace(
                id=f"call_{idx}_{name}",
                function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
            ))
    if calls:
        return SimpleNamespace(content="", tool_calls=calls)
    final_txt = str(obj.get("final") or "") if obj and "final" in obj else (content or "")
    return SimpleNamespace(content=final_txt.strip(), tool_calls=None)


class LLM:
    def __init__(self, cfg: dict, tracer):
        self.model = cfg["model"]
        self.temperature = cfg.get("temperature", 0)
        self.timeout = cfg.get("llm_timeout_s", 120)
        self.retries = int(cfg.get("llm_retries", 2))
        self.retry_wait = float(cfg.get("llm_retry_wait_s", 2))
        self.tracer = tracer
        self.api_base = cfg.get("api_base")
        self.pricing = cfg.get("llm_pricing") or {}
        if not self.api_base and self.model.startswith(("ollama/", "ollama_chat/")):
            self.api_base = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434")

    def cost(self, prompt_tokens, completion_tokens):
        """USD cost of one call: `llm_pricing` in config.yaml, else LiteLLM's price table; 0 for local
        Ollama; None when the price is unknown."""
        if self.model.startswith(("ollama/", "ollama_chat/")):
            return 0.0
        pin, pout = self.pricing.get("input_per_million"), self.pricing.get("output_per_million")
        if pin is None or pout is None:
            try:
                import litellm
                info = litellm.model_cost.get(self.model) or litellm.model_cost.get(self.model.split("/", 1)[-1]) or {}
            except ImportError:
                info = {}
            if info.get("input_cost_per_token") is None:
                return None
            pin, pout = info["input_cost_per_token"] * 1e6, info.get("output_cost_per_token", 0) * 1e6
        return round(((prompt_tokens or 0) * pin + (completion_tokens or 0) * pout) / 1e6, 8)

    async def _acompletion_with_retry(self, kw: dict, agent: str):
        import litellm
        litellm.disable_aiohttp_transport = True  # avoid aiodns IPv6 DNS failures on Windows
        last = None
        for attempt in range(self.retries + 1):
            with self.tracer.span("llm", agent=agent, model=self.model, attempt=attempt) as box:
                try:
                    resp = await litellm.acompletion(**kw)
                    u = getattr(resp, "usage", None)
                    box["prompt_tokens"] = getattr(u, "prompt_tokens", None)
                    box["completion_tokens"] = getattr(u, "completion_tokens", None)
                    box["cost_usd"] = self.cost(box["prompt_tokens"], box["completion_tokens"])
                    return resp.choices[0].message
                except Exception as e:
                    last = e
                    box["error"] = type(e).__name__
                    if not any(n in type(e).__name__ for n in _RETRY_NAMES) or attempt == self.retries:
                        raise
            await asyncio.sleep(min(self.retry_wait * 2 ** attempt, 60))   # rate limits reset per minute
        raise last

    async def complete(self, messages: list, tools: list | None = None, agent: str = ""):
        kw = {"model": self.model, "messages": messages, "temperature": self.temperature, "timeout": self.timeout}
        if self.api_base:
            kw["api_base"] = self.api_base
        if self.model.startswith(("ollama/", "ollama_chat/")):
            kw["max_tokens"] = 512
            kw["extra_body"] = {"options": {"repeat_penalty": 1.15}}

        if tools and self.model not in _NATIVE_TOOLS_UNSUPPORTED:
            try:
                return await self._acompletion_with_retry({**kw, "tools": tools, "tool_choice": "auto"}, agent)
            except Exception as e:
                if "does not support tools" not in str(e).lower():
                    raise
                _NATIVE_TOOLS_UNSUPPORTED.add(self.model)

        if tools:
            allowed = {t["function"]["name"] for t in tools if "function" in t}
            p_msgs = _prompt_tool_messages(messages, tools)
            p_kw = {**kw, "messages": p_msgs, "response_format": {"type": "json_object"}}
            msg = await self._acompletion_with_retry(p_kw, agent)
            return _parse_prompt_tool_response(getattr(msg, "content", "") or "", allowed)

        return await self._acompletion_with_retry(kw, agent)
