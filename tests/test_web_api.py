"""Real FastAPI + real MCP stdio integration tests for the web backend."""
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from web.app import app

ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_CACHE = ROOT.parent / "datasets" / "munichus_test_cache" / "images"


class WebApiIntegration(unittest.TestCase):
    def test_health_and_validation_and_real_mcp_analysis(self):
        with TestClient(app) as client:
            r = client.get("/api/health")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertEqual(body["status"], "ok")
            self.assertIn("classify_text", body["mcp_tools"])
            self.assertIn("analyze_image", body["mcp_tools"])

            # Input validation: short content rejected with 400
            bad = client.post("/api/analyze", data={"title": "عنوان", "content": "قصير", "mode": "deterministic"})
            self.assertEqual(bad.status_code, 400)

            # Text-only real MCP deterministic analysis
            ar_text = (
                "أعلن البنك المركزي اليوم عن ارتفاع معدلات النمو الاقتصادي خلال الربع الأخير من العام الجاري "
                "مع تحسن ملحوظ في مؤشرات الاستثمار والتجارة الخارجية وزيادة الاحتياطي النقدي."
            )
            ok_text = client.post("/api/analyze", data={"title": "نمو اقتصادي جديد", "content": ar_text, "mode": "deterministic"})
            self.assertEqual(ok_text.status_code, 200)
            res = ok_text.json()
            self.assertTrue(res["meta"]["schema_valide"])
            self.assertEqual(res["coherence"]["statut"], "indeterminee")
            self.assertIsNone(res["analyse_image"])


if __name__ == "__main__":
    unittest.main()
