"""Shared helpers for the MCP tools: error contract, config loading, safe wrapper.

Error contract (unchanged from the original repo):
    {"error": <code>, "message": <text>, "retryable": <bool>}
"""
import functools
import os
from pathlib import Path

import yaml

SERVER_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = Path(os.environ.get("CONFIG_DIR", SERVER_DIR / "config"))
DATA_DIR = Path(os.environ.get("DATA_DIR", SERVER_DIR.parent / "data"))
CORPUS_PATH = Path(os.environ.get("CORPUS_PATH", DATA_DIR / "corpus.json"))
MUNICHUS_DIR = os.environ.get("MUNICHUS_DIR", "").strip()


class ToolError(Exception):
    """Raise inside a tool; safe_tool turns it into the error contract."""

    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


def error(code: str, message: str, retryable: bool = False) -> dict:
    return {"error": code, "message": message, "retryable": retryable}


def is_error(d) -> bool:
    return isinstance(d, dict) and "error" in d


_cfg_cache: dict = {}


def load_config(name: str) -> dict:
    """Load server/config/<name>.yaml (or the path in env <NAME>_CONFIG). Cached."""
    path = Path(os.environ.get(f"{name.upper()}_CONFIG", CONFIG_DIR / f"{name}.yaml"))
    key = str(path)
    if key not in _cfg_cache:
        try:
            _cfg_cache[key] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except Exception as e:
            raise ToolError("config_error", f"cannot read config '{name}' ({type(e).__name__}).")
    return _cfg_cache[key]


def safe_tool(fn):
    """Wrap a tool so no exception ever escapes as a stack trace."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except ToolError as e:
            return error(e.code, e.message, e.retryable)
        except Exception as e:  # never leak internals / secrets
            return error("internal_error", f"{fn.__name__} failed ({type(e).__name__}).")
    return wrapper
