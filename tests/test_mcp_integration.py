"""Real MCP stdio tests: start server/server.py and call tools. Skipped if `mcp` is not installed."""
import asyncio
import unittest

try:
    import mcp  # noqa: F401
    HAVE_MCP = True
except ImportError:
    HAVE_MCP = False

from tests import support as S  # noqa: F401  (puts server/ on sys.path)

EXPECTED = {"ping", "get_article", "preprocess_text", "classify_text", "analyze_text", "analyze_image",
            "classify_image", "calculate_similarity", "check_coherence", "fuse_results"}


@unittest.skipUnless(HAVE_MCP, "mcp package not installed in this environment")
class McpServer(unittest.TestCase):
    def test_server_starts_registers_tools_and_answers(self):
        from agent.client import Session, load_cfg
        from agent.tracing import Tracer

        async def go():
            async with Session(load_cfg(), Tracer(None)) as tb:
                names = {t["name"] for t in tb.tools}
                self.assertTrue(EXPECTED <= names, EXPECTED - names)
                for t in tb.tools:
                    self.assertEqual(t["inputSchema"].get("type"), "object", t["name"])
                    self.assertGreater(len(t["description"]), 40, f"{t['name']}: description too vague")
                self.assertEqual((await tb.call("ping", {}))["ok"], True)
                self.assertEqual((await tb.call("get_article", {"article_id": "  "}))["error"], "invalid_input")
                self.assertEqual((await tb.call("analyze_image", {"image_path": "/no/such.png"}))["error"], "image_not_found")
                r = await tb.call("check_coherence", {"text_category": "finance", "visual_category": "sports",
                                                      "similarity": 0.05, "text_confidence": 0.9, "image_confidence": 0.9})
                self.assertEqual(r["statut"], "coherence_faible")
                self.assertEqual((await tb.call("check_coherence", {"similarity": 9}))["error"], "invalid_input")
                self.assertEqual((await tb.call("nonexistent_tool", {}))["error"], "mcp_call_failed")
        asyncio.run(go())


if __name__ == "__main__":
    unittest.main()
