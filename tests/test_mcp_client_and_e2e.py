"""Tests for MCP client connection/discovery/error handling and MUNIChus integration."""
import asyncio
import os
import unittest
from pathlib import Path

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

from agent.agent import analyze_article, validate_final
from agent.client import McpConnectionError, Session, load_cfg
from agent.toolbox import ToolBox
from agent.tracing import Tracer

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MUNICHUS = ROOT.parent / "datasets" / "munichus"
MUNICHUS_DIR = Path(os.environ.get("MUNICHUS_DIR", str(DEFAULT_MUNICHUS)))
HAVE_MUNICHUS = any(
    (MUNICHUS_DIR / p).is_file()
    for p in (
        "MUNIChus_Arabic_Pilot_300_Annotated_Claude.csv",
        "MUNIChus_Complete_Package/MUNIChus_Arabic_Pilot_300_Annotated_Claude.csv",
    )
)


class McpClientErrorHandling(unittest.TestCase):
    @unittest.skipUnless(HAVE_MCP, "mcp package not installed")
    def test_connection_error_raises_mcp_connection_error(self):
        cfg = {**load_cfg(), "server_command": ["python", "server/nonexistent_server.py"], "mcp_startup_timeout_s": 5}

        async def go():
            async with Session(cfg, Tracer(None)):
                pass

        with self.assertRaises(McpConnectionError):
            asyncio.run(go())

    def test_toolbox_load_timeout_and_invalid_response(self):
        class SlowSession:
            async def list_tools(self):
                await asyncio.sleep(2)

        class BadSession:
            async def list_tools(self):
                return object()

        async def go():
            tb_slow = ToolBox(SlowSession(), Tracer(None), timeout=0.05)
            with self.assertRaises(TimeoutError):
                await tb_slow.load()

            tb_bad = ToolBox(BadSession(), Tracer(None), timeout=1)
            with self.assertRaises(ValueError):
                await tb_bad.load()

        asyncio.run(go())

    def test_toolbox_discovery_helpers(self):
        tb = ToolBox(None, Tracer(None))
        tb.tools = [{"name": "ping", "description": "health", "inputSchema": {"type": "object"}}]
        self.assertEqual(tb.tool_names(), {"ping"})
        self.assertTrue(tb.has_tool("ping"))
        self.assertFalse(tb.has_tool("classify_text"))
        self.assertEqual(tb.missing_tools(["ping", "classify_text"]), ["classify_text"])


@unittest.skipUnless(HAVE_MCP and HAVE_MUNICHUS, "requires mcp and extracted MUNIChus dataset")
class MunichusMcpEndToEnd(unittest.TestCase):
    def test_munichus_article_retrieval_and_orchestration_over_real_mcp(self):
        cfg = load_cfg()
        os.environ["MUNICHUS_DIR"] = str(MUNICHUS_DIR)

        async def go():
            async with Session(cfg, Tracer(None)) as tb:
                self.assertEqual(tb.missing_tools(["get_article", "classify_text", "analyze_text",
                                                   "analyze_image", "calculate_similarity",
                                                   "check_coherence", "fuse_results"]), [])
                art = await tb.call("get_article", {"article_id": "AR00611"}, "test")
                self.assertNotIn("error", art)
                self.assertEqual(art["id"], "AR00611")
                self.assertTrue(art["text"])
                self.assertTrue(art["image_path"] and Path(art["image_path"]).is_file())

                res = await analyze_article(tb, None, cfg, Tracer(None), article_id="AR00611", mode="deterministic")
                self.assertNotIn("error", res)
                ok, errs = validate_final(res)
                self.assertTrue(ok, errs)
                self.assertEqual(res["article"]["id"], "AR00611")
                self.assertIn(res["coherence"]["statut"], ("coherence_elevee", "coherence_faible", "indeterminee"))
                self.assertTrue(res["meta"]["schema_valide"])

        asyncio.run(go())


if __name__ == "__main__":
    unittest.main()
