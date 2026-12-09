"""Real FastAPI + real MCP stdio integration tests for the web backend."""
import io
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from web.app import app

ROOT = Path(__file__).resolve().parent.parent
TEST_IMG_CACHE = ROOT.parent / "datasets" / "munichus_test_cache" / "images"


class WebApiIntegration(unittest.TestCase):
    def setUp(self):
        # Keep test analyses out of the real web UI history.
        self._hist_dir = tempfile.TemporaryDirectory()
        self._old_hist = os.environ.get("WEB_HISTORY_DIR")
        os.environ["WEB_HISTORY_DIR"] = self._hist_dir.name

    def tearDown(self):
        if self._old_hist is None:
            os.environ.pop("WEB_HISTORY_DIR", None)
        else:
            os.environ["WEB_HISTORY_DIR"] = self._old_hist
        self._hist_dir.cleanup()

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

            # No title, as sent by the web UI
            no_title = client.post("/api/analyze", data={"content": ar_text, "mode": "deterministic"})
            self.assertEqual(no_title.status_code, 200)

            # Neither text nor image
            empty = client.post("/api/analyze", data={"mode": "deterministic"})
            self.assertEqual(empty.status_code, 400)

            buf = io.BytesIO()
            Image.new("RGB", (224, 224), (40, 120, 60)).save(buf, "PNG")
            png = buf.getvalue()

            # Image only
            img_only = client.post("/api/analyze", data={"mode": "deterministic"},
                                   files={"image": ("a.png", png, "image/png")})
            self.assertEqual(img_only.status_code, 200)
            res = img_only.json()
            self.assertTrue(res["meta"]["schema_valide"])
            self.assertIsNone(res["categorie_texte"])
            self.assertIsNotNone(res["analyse_image"])
            self.assertEqual(res["coherence"]["statut"], "indeterminee")
            self.assertNotIn("calculate_similarity", res["meta"]["outils_completes_par_orchestrateur"])

            # Short text without title, with image: the text itself is compared with the image
            short = client.post("/api/analyze", data={"content": "فاز المنتخب الوطني بالمباراة النهائية أمس", "mode": "deterministic"},
                                files={"image": ("a.png", png, "image/png")})
            self.assertEqual(short.status_code, 200)
            self.assertIsNotNone(short.json()["coherence"]["similarite_clip"])

            # Server-side history: every successful analysis is stored, newest first
            items = client.get("/api/history").json()["items"]
            self.assertEqual(len(items), 4)
            short_id = short.json()["history_id"]
            self.assertEqual(items[0]["id"], short_id)
            entry = client.get(f"/api/history/{short_id}").json()
            self.assertTrue(entry["has_image"])
            self.assertEqual(entry["result"]["coherence"], short.json()["coherence"])
            img = client.get(f"/api/history/{short_id}/image")
            self.assertEqual(img.status_code, 200)
            self.assertEqual(img.headers["content-type"], "image/jpeg")
            text_id = ok_text.json()["history_id"]
            self.assertEqual(client.get(f"/api/history/{text_id}/image").status_code, 404)
            self.assertEqual(client.get("/api/history/..%2F..%2Fetc").status_code, 404)
            self.assertEqual(client.delete(f"/api/history/{short_id}").status_code, 200)
            self.assertEqual(client.get(f"/api/history/{short_id}").status_code, 404)
            self.assertEqual(len(client.get("/api/history").json()["items"]), 3)

    def test_one_text_box_with_instruction_is_split_in_the_backend(self):
        ar_text = (
            "أعلن البنك المركزي اليوم عن ارتفاع معدلات النمو الاقتصادي خلال الربع الأخير من العام الجاري "
            "مع تحسن ملحوظ في مؤشرات الاستثمار والتجارة الخارجية وزيادة الاحتياطي النقدي."
        )
        with TestClient(app) as client:
            plain = client.post("/api/analyze", data={"content": ar_text, "mode": "deterministic"})
            framed = client.post("/api/analyze", data={"content": "Résume cet article.\n" + ar_text,
                                                        "mode": "deterministic"})
            self.assertEqual(framed.status_code, 200)
            self.assertEqual(framed.json()["meta"]["consigne"]["texte"], "Résume cet article.")
            for k in ("categorie_texte", "analyse_texte", "coherence"):
                self.assertEqual(framed.json()[k], plain.json()[k])
            # explicit field: nothing is detected
            given = client.post("/api/analyze", data={"content": ar_text, "instruction": "Résume.",
                                                       "mode": "deterministic"})
            self.assertEqual(given.json()["meta"]["consigne"]["source"], "fournie")
            # uncertain split and no human connected (interactive=false): 409, nothing guessed
            unsure = client.post("/api/analyze", data={"content": "المقال التالي عن الاقتصاد.\n" + ar_text,
                                                        "mode": "deterministic"})
            self.assertEqual(unsure.status_code, 409)
            self.assertEqual(unsure.json()["error"], "input_split_uncertain")


if __name__ == "__main__":
    unittest.main()
