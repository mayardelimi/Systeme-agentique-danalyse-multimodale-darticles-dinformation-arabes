"""Correct tool-call metric, LLM cost, trace counters, uncertainty rule."""
import json
import unittest
from types import SimpleNamespace

from tests import support as S
from tests.test_agent import WorkflowBase
from agent.agent import analyze_article
from agent.llm import LLM
from agent.tracing import Tracer, redact
from eval.tool_calls import aggregate, expected_llm_tools, score_run

FULL = ["classify_text", "analyze_text", "analyze_image", "calculate_similarity", "check_coherence", "fuse_results"]


class Expected(unittest.TestCase):
    def test_routing_rule(self):
        self.assertEqual(expected_llm_tools("multi", True, True), FULL)
        self.assertEqual(expected_llm_tools("multi", True, False), ["classify_text", "analyze_text"])
        self.assertEqual(expected_llm_tools("multi", False, True, has_title=False), ["analyze_image"])
        self.assertEqual(expected_llm_tools("single", True, False), ["classify_text", "analyze_text", "fuse_results"])
        self.assertEqual(expected_llm_tools("multi", True, True, quarantined=True), [])
        self.assertEqual(expected_llm_tools("deterministic", True, True), [])
        # image path given but no file: similarity is pointless, not expected
        self.assertEqual(expected_llm_tools("multi", True, True, image_ok=False),
                         ["classify_text", "analyze_text", "analyze_image", "check_coherence", "fuse_results"])

    def test_score(self):
        ok = score_run({"outils_appeles_par_llm": FULL}, FULL)
        self.assertTrue(ok["correct"])
        skipped = score_run({"outils_appeles_par_llm": FULL[:2] + FULL[4:],
                             "outils_completes_par_orchestrateur": FULL[2:4]}, FULL)
        self.assertFalse(skipped["correct"])
        self.assertEqual(skipped["missing"], ["analyze_image", "calculate_similarity"])
        extra = score_run({"outils_appeles_par_llm": ["classify_text", "analyze_text", "analyze_image"]},
                          ["classify_text", "analyze_text"])
        self.assertEqual(extra["unexpected"], ["analyze_image"])
        refused = score_run({"outils_appeles_par_llm": ["classify_text", "analyze_text"],
                             "appels_refuses": [{"outil": "fuse_results"}]}, ["classify_text", "analyze_text"])
        self.assertFalse(refused["correct"])
        order = score_run({"outils_appeles_par_llm": ["check_coherence", "classify_text"]}, ["classify_text", "check_coherence"])
        self.assertFalse(order["order_ok"])
        agg = aggregate([ok, skipped, extra])
        self.assertAlmostEqual(agg["correct_tool_call_rate"], 0.3333, places=3)
        self.assertEqual(agg["runs_with_missing_calls"], 1)
        self.assertEqual(agg["runs_with_unnecessary_calls"], 1)


class OnRealWorkflow(WorkflowBase):
    """The metric must call a well-behaved LLM correct on the real orchestrator."""

    def test_well_behaved_llm_scores_correct(self):
        for aid, kw in (("t_sport", {}), ("t_sport", {"image_override": ""})):
            r, *_ = self.go(aid, **kw)
            has_img = bool(r["article"]["image_path"])
            sc = score_run(r["meta"], expected_llm_tools("multi", True, has_img))
            self.assertTrue(sc["correct"], (aid, kw, sc))

    def test_skipped_tool_is_counted_wrong(self):
        r, *_ = self.go("t_sport", llm=S.PolicyLLM(skip={"calculate_similarity"}))
        sc = score_run(r["meta"], expected_llm_tools("multi", True, True))
        self.assertFalse(sc["correct"])
        self.assertEqual(sc["missing"], ["calculate_similarity"])

    def test_missing_image_skipping_similarity_is_correct_and_not_forced(self):
        r, *_ = self.go("t_sport", llm=S.PolicyLLM(skip={"calculate_similarity"}),
                        image_override="/nonexistent/introuvable.jpg")
        self.assertNotIn("calculate_similarity", r["meta"]["outils_completes_par_orchestrateur"])
        sc = score_run(r["meta"], expected_llm_tools("multi", True, True, image_ok=False))
        self.assertTrue(sc["correct"], sc)

    def test_quarantined_article_scores_correct_with_no_llm_call(self):
        r, *_ = self.go("t_inject", "finance", 0.9)
        self.assertTrue(score_run(r["meta"], expected_llm_tools("multi", True, False, quarantined=True))["correct"])

    def test_tool_outside_agent_list_is_recorded_as_refused(self):
        class Rogue(S.PolicyLLM):
            async def complete(self, messages, tools=None, agent=""):
                if agent == "agent_texte" and tools and not any(m.get("role") == "tool" for m in messages):
                    self.calls.append(agent)
                    return SimpleNamespace(content="", tool_calls=[S._call(0, "classify_text"), S._call(1, "analyze_text"),
                                                                   S._call(2, "fuse_results")])
                return await super().complete(messages, tools, agent)
        r, *_ = self.go("t_sport", llm=Rogue())
        self.assertEqual(r["meta"]["appels_refuses"], [{"agent": "agent_texte", "outil": "fuse_results", "erreur": "tool_not_allowed"}])
        self.assertFalse(score_run(r["meta"], FULL)["correct"])


class Uncertainty(WorkflowBase):
    def test_low_confidence_asks_for_human_review(self):
        r, *_ = self.go("t_sport", "sports", 0.30)
        self.assertTrue(r["meta"]["revue_humaine_requise"])
        self.assertIn("confiance_texte_faible", r["meta"]["motifs_revue"])
        self.assertTrue(r["synthese"].startswith("Conclusion réservée"))
        self.assertTrue(any("vérification humaine" in a for a in r["alertes"]))

    def test_confident_result_needs_no_review(self):
        r, *_ = self.go("t_sport", "sports", 0.97)
        self.assertFalse(r["meta"]["revue_humaine_requise"])
        self.assertEqual(r["meta"]["motifs_revue"], [])
        self.assertFalse(r["synthese"].startswith("Conclusion réservée"))


class Cost(unittest.TestCase):
    def _llm(self, model, pricing=None):
        return LLM({"model": model, **({"llm_pricing": pricing} if pricing else {})}, Tracer(None))

    def test_cost_from_config_pricing(self):
        llm = self._llm("groq/openai/gpt-oss-20b", {"input_per_million": 1.0, "output_per_million": 2.0})
        self.assertAlmostEqual(llm.cost(1_000_000, 500_000), 2.0)

    def test_local_model_is_free_and_unknown_model_has_no_price(self):
        self.assertEqual(self._llm("ollama_chat/gemma2:2b").cost(1000, 1000), 0.0)
        self.assertIsNone(self._llm("nobody/unknown-model-xyz").cost(1000, 1000))

    def test_trace_keeps_token_counts_and_sums_cost(self):
        tr = Tracer(None)
        tr.event(kind="llm", latency_ms=10, prompt_tokens=100, completion_tokens=20, cost_usd=0.001, api_key="SECRET")
        tr.event(kind="llm", latency_ms=10, prompt_tokens=50, completion_tokens=5, cost_usd=None)
        s = tr.summary()
        self.assertEqual(s["tokens"], 175)
        self.assertAlmostEqual(s["cout_usd"], 0.001)
        self.assertEqual(s["appels_llm_sans_prix"], 1)
        self.assertNotIn("SECRET", json.dumps(tr.events))
        self.assertEqual(redact({"prompt_tokens": 7})["prompt_tokens"], 7)


if __name__ == "__main__":
    unittest.main()
