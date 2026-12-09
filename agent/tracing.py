"""JSONL tracing with secret redaction and per-tool latency."""
import json
import os
import re
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

_SECRET_KEY = re.compile(r"key|token|secret|password|authorization", re.I)
_COUNTERS = {"prompt_tokens", "completion_tokens", "total_tokens"}   # usage counts, not secrets
_ENV_SECRETS = ("GEMINI_API_KEY", "API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY")


def redact(obj, max_len=160):
    """Remove secrets, truncate long strings (article bodies never end up in traces)."""
    secrets = [os.environ[k] for k in _ENV_SECRETS if os.environ.get(k)]
    if isinstance(obj, dict):
        return {k: ("***" if _SECRET_KEY.search(str(k)) and k not in _COUNTERS else redact(v, max_len))
                for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [redact(v, max_len) for v in obj[:20]]
    if isinstance(obj, str):
        for s in secrets:
            obj = obj.replace(s, "***")
        return obj if len(obj) <= max_len else obj[:max_len] + f"…[{len(obj)} chars]"
    return obj


class Tracer:
    def __init__(self, path=None, run_id=None):
        self.path = Path(path) if path else None
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.events: list = []

    def event(self, **kw):
        ev = {"ts": round(time.time(), 3), "run": self.run_id, **redact(kw)}
        self.events.append(ev)
        if self.path:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
            except OSError:
                pass  # tracing must never break the analysis
        return ev

    @contextmanager
    def span(self, kind, **kw):
        t0 = time.perf_counter()
        box = {}
        try:
            yield box
        finally:
            self.event(kind=kind, latency_ms=round((time.perf_counter() - t0) * 1000, 1), **kw, **box)

    def summary(self) -> dict:
        tools = [e for e in self.events if e.get("kind") == "tool"]
        llm = [e for e in self.events if e.get("kind") == "llm"]
        def _to_int(v):
            try:
                return int(v or 0)
            except (TypeError, ValueError):
                return 0
        per_agent = {}
        for e in llm:                  # tokens per agent per request (LiteLLM usage)
            a = per_agent.setdefault(e.get("agent") or "?", {"appels": 0, "prompt_tokens": 0, "completion_tokens": 0,
                                                           "total_tokens": 0, "cout_usd": 0.0, "latence_ms": 0.0})
            p, c = _to_int(e.get("prompt_tokens")), _to_int(e.get("completion_tokens"))
            a["appels"] += 1
            a["prompt_tokens"] += p
            a["completion_tokens"] += c
            a["total_tokens"] += p + c
            a["latence_ms"] = round(a["latence_ms"] + e.get("latency_ms", 0), 1)
            if isinstance(e.get("cost_usd"), (int, float)):
                a["cout_usd"] = round(a["cout_usd"] + e["cost_usd"], 8)
        per_tool = {}
        for e in tools:
            per_tool[e.get("tool")] = round(per_tool.get(e.get("tool"), 0) + e["latency_ms"], 1)
        return {"run_id": self.run_id, "appels_outils": len(tools), "appels_llm": len(llm),
                "latence_outils_ms": round(sum(e["latency_ms"] for e in tools), 1),
                "latence_llm_ms": round(sum(e["latency_ms"] for e in llm), 1),
                "tokens": sum(_to_int(e.get("prompt_tokens")) + _to_int(e.get("completion_tokens")) for e in llm),
                "cout_usd": round(sum(e["cost_usd"] for e in llm if isinstance(e.get("cost_usd"), (int, float))), 6),
                "appels_llm_sans_prix": sum(1 for e in llm if not isinstance(e.get("cost_usd"), (int, float))),
                "tokens_par_agent": per_agent,
                "latence_par_outil_ms": per_tool,
                "outils": [e.get("tool") for e in tools]}
