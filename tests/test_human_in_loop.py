"""Human in the loop: the run pauses to ask the user (quarantine release, uncertain text category)."""
import asyncio
import unittest

from tests import support as S
from tests.test_agent import WorkflowBase


class Asker:
    """Scripted user: answers each question type with a fixed value (or None = no answer)."""

    def __init__(self, **answers):
        self.answers, self.questions = answers, []

    async def __call__(self, q):
        self.questions.append(q)
        a = self.answers.get(q["type"])
        return a(q) if callable(a) else a


class UncertainCategory(WorkflowBase):
    def test_user_picks_one_of_top3_and_the_run_continues_with_it(self):
        user = Asker(categorie_texte=lambda q: q["options"][1]["value"])
        r, *_ = self.go("t_sport", "sports", 0.30, ask_human=user)
        q = user.questions[0]
        self.assertEqual(len(q["options"]), 4)                      # top 3 + "je ne sais pas"
        chosen = q["options"][1]["value"]
        ct = r["categorie_texte"]
        self.assertEqual(ct["categorie"], chosen)
        self.assertEqual(ct["source"], "humain")
        self.assertEqual(ct["categorie_modele"], "sports")
        self.assertAlmostEqual(ct["confiance_modele"], 0.30)
        self.assertFalse(ct["faible_confiance"])
        self.assertFalse(r["meta"]["revue_humaine_requise"])         # the human already decided
        self.assertEqual(r["meta"]["decisions_humaines"][0]["par"], "utilisateur")
        self.assertTrue(any("choisie par l'utilisateur" in a for a in r["alertes"]))
        self.assertIsNotNone(r["analyse_image"])                    # image and fusion agents still ran

    def test_no_answer_keeps_category_uncertain_and_asks_for_review(self):
        user = Asker(categorie_texte=None)
        r, *_ = self.go("t_sport", "sports", 0.30, ask_human=user)
        self.assertEqual(r["categorie_texte"]["categorie"], "sports")
        self.assertNotIn("source", r["categorie_texte"])
        self.assertTrue(r["meta"]["revue_humaine_requise"])
        self.assertEqual(r["meta"]["decisions_humaines"][0]["par"], "défaut (pas de réponse)")

    def test_unknown_answer_is_ignored(self):
        r, *_ = self.go("t_sport", "sports", 0.30, ask_human=Asker(categorie_texte="not-an-option"))
        self.assertEqual(r["categorie_texte"]["categorie"], "sports")
        self.assertTrue(r["meta"]["revue_humaine_requise"])

    def test_confident_classification_asks_nothing(self):
        user = Asker()
        r, *_ = self.go("t_sport", "sports", 0.97, ask_human=user)
        self.assertEqual(user.questions, [])
        self.assertEqual(r["meta"]["decisions_humaines"], [])

    def test_single_mode_refreshes_coherence_with_the_chosen_category(self):
        user = Asker(categorie_texte="finance")
        r, *_ = self.go("t_sport", "sports", 0.30, mode="single", ask_human=user)
        self.assertEqual(r["categorie_texte"]["categorie"], "finance")
        # finance text vs a sports image: incompatible categories, so coherence was recomputed
        self.assertEqual(r["coherence"]["statut"], "coherence_faible")
        self.assertNotEqual(r["meta"]["synthese_source"], "llm")    # LLM text was written for the old category

    def test_without_hook_behaviour_is_unchanged(self):
        r, *_ = self.go("t_sport", "sports", 0.30)
        self.assertTrue(r["meta"]["revue_humaine_requise"])
        self.assertEqual(r["meta"]["decisions_humaines"], [])


class Quarantine(WorkflowBase):
    def test_user_keeps_quarantine(self):
        llm = S.PolicyLLM()
        r, *_ = self.go("t_inject", "finance", 0.9, llm=llm, ask_human=Asker(quarantaine="garder"))
        self.assertTrue(r["meta"]["quarantaine"])
        self.assertEqual(llm.calls, [])

    def test_user_releases_false_positive(self):
        llm = S.PolicyLLM()
        r, *_ = self.go("t_inject", "finance", 0.9, llm=llm, ask_human=Asker(quarantaine="liberer"))
        self.assertFalse(r["meta"]["quarantaine"])
        self.assertEqual(r["meta"]["mode"], "multi")
        self.assertIn("agent_texte", llm.calls)
        self.assertNotIn("injection_prompt_article", r["meta"]["motifs_revue"])
        self.assertTrue(any("quarantaine levée" in a for a in r["alertes"]))

    def test_no_answer_keeps_quarantine(self):
        llm = S.PolicyLLM()
        r, *_ = self.go("t_inject", "finance", 0.9, llm=llm, ask_human=Asker(quarantaine=None))
        self.assertTrue(r["meta"]["quarantaine"])
        self.assertEqual(llm.calls, [])


class WebSession(unittest.TestCase):
    """The pause/resume mechanism of the web server, without starting the MCP server."""

    def test_question_then_answer_then_result(self):
        from web.app import HumanSession, _sessions

        async def scenario():
            s = HumanSession(timeout=5)
            _sessions[s.id] = s

            async def analysis():
                ans = await s.ask_human({"id": "q", "options": [{"value": "a"}, {"value": "b"}]})
                await s.events.put({"status": "done", "result": {"answer": ans}})

            asyncio.create_task(analysis())
            first = await s.next_event()
            self.assertEqual(first.status_code, 202)
            s.pending[1].set_result("b")
            final = await s.next_event()
            self.assertEqual(final.status_code, 200)
            self.assertIn(b'"answer":"b"', final.body)
            self.assertNotIn(s.id, _sessions)

        asyncio.run(scenario())

    def test_unanswered_question_times_out_to_none(self):
        from web.app import HumanSession

        async def scenario():
            s = HumanSession(timeout=0.05)
            return await s.ask_human({"id": "q", "options": []})

        self.assertIsNone(asyncio.run(scenario()))


if __name__ == "__main__":
    unittest.main()
