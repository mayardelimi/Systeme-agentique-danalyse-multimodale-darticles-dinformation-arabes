"""CLI + MCP stdio client.

Examples
  python agent/client.py --article sanad_000006                 # multi-agent (config.yaml mode)
  python agent/client.py --article sanad_000006 --mode single   # single-agent fallback
  python agent/client.py --article sanad_000006 --mode deterministic   # no LLM
  python agent/client.py --text-file art.txt --title "..." --image photo.jpg
  python agent/client.py --text-file art.txt --instruction "Est-ce que l'image correspond ?"
  python agent/client.py --article sanad_000006 --interactive   # asks you when the agent is unsure
  python agent/client.py "free-form question"                   # legacy single loop
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml
from dotenv import load_dotenv

from agent.agent import analyze_article, tool_loop, Run
from agent.llm import LLM, MissingApiKey, check_api_key
from agent.toolbox import ToolBox
from agent.tracing import Tracer


def load_cfg(path=None):
    return yaml.safe_load(Path(path or ROOT / "agent" / "config.yaml").read_text(encoding="utf-8"))


_SECRET_ENV_FRAGMENTS = ("API_KEY", "SECRET", "TOKEN", "PASSWORD")


class McpConnectionError(RuntimeError):
    """Raised when the MCP client fails to start, connect, or discover tools."""


class Session:
    """async context manager: starts the MCP server (stdio) and yields a ToolBox."""

    def __init__(self, cfg, tracer):
        self.cfg, self.tracer = cfg, tracer
        self._cm = None
        self._sess = None

    async def __aenter__(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
        cmd = list(self.cfg.get("server_command", ["python", "server/server.py"]))
        if cmd[0] == "python":
            cmd[0] = sys.executable
        env = {k: v for k, v in os.environ.items()
               if not any(frag in k.upper() for frag in _SECRET_ENV_FRAGMENTS)}
        params = StdioServerParameters(
            command=cmd[0],
            args=[str(ROOT / a) if a.endswith(".py") else a for a in cmd[1:]],
            env=env,
            cwd=str(ROOT),
        )
        startup_timeout = float(self.cfg.get("mcp_startup_timeout_s", 30))
        try:
            self._cm = stdio_client(params)
            r, w = await self._cm.__aenter__()
            self._sess = ClientSession(r, w)
            await self._sess.__aenter__()
            await asyncio.wait_for(self._sess.initialize(), timeout=startup_timeout)
            self.toolbox = ToolBox(self._sess, self.tracer, self.cfg.get("tool_timeout_s", 180))
            await self.toolbox.load()
            return self.toolbox
        except Exception as e:
            try:
                await self.__aexit__(None, None, None)
            except Exception:
                pass
            raise McpConnectionError(f"Failed to connect to MCP server: {type(e).__name__}: {e}") from e

    async def __aexit__(self, *a):
        try:
            if self._sess is not None:
                await self._sess.__aexit__(*a)
        finally:
            self._sess = None
            if self._cm is not None:
                await self._cm.__aexit__(*a)
                self._cm = None


def make_llm(cfg, tracer):
    try:
        check_api_key(cfg["model"])
        return LLM(cfg, tracer)
    except MissingApiKey:
        return None


async def run_legacy(prompt, cfg):
    tracer = Tracer(ROOT / cfg.get("trace_path", "eval/trace.jsonl"))
    llm = make_llm(cfg, tracer)
    if llm is None:
        print("Missing API key: copy .env.example to .env and set GEMINI_API_KEY.", file=sys.stderr)
        return 2
    async with Session(cfg, tracer) as tb:
        run = Run({}, cfg)
        run.bindings = lambda: {}
        print(await tool_loop(tb, llm, run, "agent_unique", cfg["system_prompt"], prompt,
                              {t["name"] for t in tb.tools}, max_steps=cfg.get("max_steps", 8)))
    return 0


async def ask_in_terminal(question):
    """Human in the loop on the command line: print the question, read the option number (stderr/stdin,
    so stdout stays pure JSON). Empty input -> None (the agent keeps its cautious default)."""
    opts = question["options"]
    print("\n" + question["question"], file=sys.stderr)
    for i, o in enumerate(opts, 1):
        extra = f" ({o['confiance']:.0%})" if "confiance" in o else (f" : {o['detail']}" if o.get("detail") else "")
        print(f"  {i}. {o['label']}{extra}" + ("  [défaut]" if o["value"] == question["default"] else ""), file=sys.stderr)
    raw = (await asyncio.to_thread(input, "Votre choix (numéro, Entrée = défaut) : ")).strip()
    return opts[int(raw) - 1]["value"] if raw.isdigit() and 1 <= int(raw) <= len(opts) else None


async def run_article(args, cfg):
    tracer = Tracer(ROOT / cfg.get("trace_path", "eval/trace.jsonl"))
    llm = make_llm(cfg, tracer)
    article = None
    if args.text_file:
        article = {"id": "ad_hoc", "title": args.title, "text": Path(args.text_file).read_text(encoding="utf-8"),
                   "image_path": args.image, "source": None, "date": None}
    try:
        async with Session(cfg, tracer) as tb:
            res = await analyze_article(tb, llm, cfg, tracer, article_id=args.article, article=article,
                                        image_override=args.image if args.article else None, mode=args.mode,
                                        ask_human=ask_in_terminal if args.interactive else None,
                                        instruction=args.instruction,
                                        detect_instruction=bool(args.text_file) and args.instruction is None)
    except McpConnectionError as e:
        res = {"error": "mcp_connection_failed", "message": str(e), "retryable": True}
    out = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)
    return 1 if "error" in res else 0


def main():
    load_dotenv(ROOT / ".env")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prompt", nargs="?")
    ap.add_argument("--article"); ap.add_argument("--text-file"); ap.add_argument("--title")
    ap.add_argument("--image", help="local image path (overrides the article's image)")
    ap.add_argument("--mode", choices=["multi", "single", "deterministic"])
    ap.add_argument("--config"); ap.add_argument("--out")
    ap.add_argument("--instruction", help="user instruction, kept apart from the article (else detected in --text-file)")
    ap.add_argument("--interactive", action="store_true",
                    help="human in the loop: ask before releasing a quarantined article / on an uncertain category")
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.article or a.text_file:
        sys.exit(asyncio.run(run_article(a, cfg)))
    if a.prompt:
        sys.exit(asyncio.run(run_legacy(a.prompt, cfg)))
    ap.print_help()


if __name__ == "__main__":
    main()
