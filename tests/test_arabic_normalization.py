"""Keyword extraction must not depend on how the article is spelled.

Same article (tests/theme2 A3) in three spellings: plain, fully vocalized (tashkeel),
and degraded (أ/إ/آ -> ا, ة -> ه, ى -> ي, tatweel in «الجـــزائري»). Before the fix the
keyword tokenizer stopped at every diacritic, so the vocalized version produced
fragments such as «الص», «الت», «الش» instead of words.
"""
import re
import unittest

from tests import support as S  # noqa: F401  (puts server/ on sys.path)
from tools import tools_analysis, tools_text

PLAIN = (
    "فاز المنتخب الجزائري على نظيره التونسي بهدفين مقابل هدف في المباراة الودية التي أقيمت مساء أمس "
    "بملعب وهران، وسط حضور جماهيري كبير ملأ المدرجات منذ ساعات مبكرة. وافتتح التسجيل المهاجم رياض "
    "بن عمر في الدقيقة العشرين بعد تمريرة متقنة من زميله، قبل أن يدرك المنتخب التونسي التعادل مع "
    "بداية الشوط الثاني. وفي الدقيقة الثامنة والسبعين سجل البديل سمير حداد هدف الفوز بتسديدة قوية "
    "من خارج منطقة الجزاء. وأشاد المدرب بأداء اللاعبين في الشوط الثاني، مؤكدا أن المنتخب يسير في "
    "الطريق الصحيح استعدادا للتصفيات المقبلة."
)
VOCALIZED = (
    "فَازَ الْمُنْتَخَبُ الْجَزَائِرِيُّ عَلَى نَظِيرِهِ التُّونِسِيِّ بِهَدَفَيْنِ مُقَابِلَ هَدَفٍ فِي الْمُبَارَاةِ "
    "الْوُدِّيَّةِ الَّتِي أُقِيمَتْ مَسَاءَ أَمْسِ بِمَلْعَبِ وَهْرَانَ، وَسْطَ حُضُورٍ جَمَاهِيرِيٍّ كَبِيرٍ مَلَأَ "
    "الْمُدَرَّجَاتِ مُنْذُ سَاعَاتٍ مُبَكِّرَةٍ. وَافْتَتَحَ التَّسْجِيلَ الْمُهَاجِمُ رِيَاضُ بْنُ عُمَرَ فِي الدَّقِيقَةِ "
    "الْعِشْرِينَ بَعْدَ تَمْرِيرَةٍ مُتْقَنَةٍ مِنْ زَمِيلِهِ، قَبْلَ أَنْ يُدْرِكَ الْمُنْتَخَبُ التُّونِسِيُّ التَّعَادُلَ "
    "مَعَ بِدَايَةِ الشَّوْطِ الثَّانِي. وَفِي الدَّقِيقَةِ الثَّامِنَةِ وَالسَّبْعِينَ سَجَّلَ الْبَدِيلُ سَمِيرٌ حَدَّادٌ "
    "هَدَفَ الْفَوْزِ بِتَسْدِيدَةٍ قَوِيَّةٍ مِنْ خَارِجِ مِنْطَقَةِ الْجَزَاءِ. وَأَشَادَ الْمُدَرِّبُ بِأَدَاءِ اللَّاعِبِينَ "
    "فِي الشَّوْطِ الثَّانِي، مُؤَكِّدًا أَنَّ الْمُنْتَخَبَ يَسِيرُ فِي الطَّرِيقِ الصَّحِيحِ اسْتِعْدَادًا "
    "لِلتَّصْفِيَاتِ الْمُقْبِلَةِ."
)
DEGRADED = (
    "فاز المنتخب الجـــزائري علي نظيره التونسي بهدفين مقابل هدف في المباراه الوديه التي اقيمت مساء امس "
    "بملعب وهران، وسط حضور جماهيري كبير ملا المدرجات منذ ساعات مبكره. وافتتح التسجيل المهاجم رياض "
    "بن عمر في الدقيقه العشرين بعد تمريره متقنه من زميله، قبل ان يدرك المنتخب التونسي التعادل مع "
    "بدايه الشوط الثاني. وفي الدقيقه الثامنه والسبعين سجل البديل سمير حداد هدف الفوز بتسديده قويه "
    "من خارج منطقه الجزاء. واشاد المدرب باداء اللاعبين في الشوط الثاني، مؤكدا ان المنتخب يسير في "
    "الطريق الصحيح استعدادا للتصفيات المقبله."
)
VERSIONS = {"plain": PLAIN, "vocalized": VOCALIZED, "degraded": DEGRADED}
MARKS = re.compile(r"[ـً-ٰٟ]")


def _whole_words(text):
    """Normalized set of whole words of the article, for membership checks."""
    return {tools_text.normalize_arabic(w) for w in re.findall(r"[ء-ي]+", MARKS.sub("", text))}


class KeywordsAreSpellingInvariant(unittest.TestCase):
    def setUp(self):
        # Run with and without the IDF file: the fix must hold in both cases.
        self.saved_idf = tools_analysis._idf

    def tearDown(self):
        tools_analysis._idf = self.saved_idf

    def _kw(self, text, k=8):
        return [kw["term"] for kw in tools_analysis._keywords(text, k)]

    def _check_all(self):
        results = {name: self._kw(t) for name, t in VERSIONS.items()}
        vocab = _whole_words(PLAIN)
        for name, terms in results.items():
            self.assertEqual(len(terms), 8, (name, terms))
            for t in terms:
                self.assertIsNone(MARKS.search(t), f"{name}: diacritic left in {t!r}")
                self.assertGreaterEqual(len(t), 3, f"{name}: fragment {t!r}")
                self.assertIn(tools_text.normalize_arabic(t), vocab,
                              f"{name}: {t!r} is not a whole word of the article ({terms})")
        norm = {n: [tools_text.normalize_arabic(t) for t in ts] for n, ts in results.items()}
        self.assertEqual(norm["plain"], norm["vocalized"], results)
        self.assertEqual(norm["plain"], norm["degraded"], results)
        return results

    def test_same_whole_words_without_idf(self):
        tools_analysis._idf = ({}, 1.0)
        r = self._check_all()
        self.assertIn("المنتخب", r["plain"])           # appears 4 times: top by frequency
        self.assertIn("المنتخب", r["vocalized"])        # shown without its tashkeel

    def test_same_whole_words_with_idf(self):
        # Tiny IDF table keyed like builders/build_keyword_idf.py (normalized forms).
        idf = {tools_text.normalize_arabic(w): v for w, v in
               {"المنتخب": 3.0, "الجزائري": 4.0, "التونسي": 4.0, "الدقيقة": 2.5,
                "الشوط": 3.5, "المباراة": 2.0}.items()}
        tools_analysis._idf = (idf, 6.0)
        self._check_all()

    def test_old_fragments_are_gone(self):
        tools_analysis._idf = ({}, 1.0)
        terms = self._kw(VOCALIZED, k=20)
        for frag in ("الص", "الط", "الل", "الس", "الد", "الش", "الت", "الث"):
            self.assertNotIn(frag, terms)

    def test_vocalized_display_keeps_hamza_and_teh_marbuta(self):
        tools_analysis._idf = ({}, 1.0)
        terms = self._kw(VOCALIZED, k=20)
        self.assertIn("الدقيقة", terms)     # ة kept for display, only tashkeel removed

    def test_analyze_text_end_to_end(self):
        tools_analysis._idf = ({}, 1.0)
        out = {n: tools_analysis.analyze(t) for n, t in VERSIONS.items()}
        for n, r in out.items():
            self.assertNotIn("error", r, (n, r))
        norm = {n: [tools_text.normalize_arabic(k["term"]) for k in r["keywords"]] for n, r in out.items()}
        self.assertEqual(norm["plain"], norm["vocalized"])
        self.assertEqual(norm["plain"], norm["degraded"])


class ClassifierInputIsSpellingInvariant(unittest.TestCase):
    """classify() already feeds normalize_arabic(text) to the model, as in training.
    The three spellings must reach the model as the same string."""

    def test_normalized_inputs_are_identical(self):
        p, v, d = (tools_text.normalize_arabic(t) for t in (PLAIN, VOCALIZED, DEGRADED))
        self.assertEqual(p, v)
        self.assertEqual(p, d)


if __name__ == "__main__":
    unittest.main()


class OrchestratorCleansInputOnce(unittest.TestCase):
    """analyze_article strips tashkeel + tatweel before ANY tool or LLM agent runs."""

    def setUp(self):
        self.saved = tools_text._bundle
        S.install_fake_models()
        S.install_fake_classifier("sports", 0.97)

    def tearDown(self):
        from tools import vision
        vision.set_test_encoders()
        tools_text._bundle = self.saved

    def _run(self, mode, text, title):
        from agent.agent import analyze_article
        tb, tr = S.toolbox()
        seen = []
        real_call = tb.call

        async def spy(name, args, agent=""):
            seen.append((name, dict(args or {})))
            return await real_call(name, args, agent)

        tb.call = spy
        llm = S.PolicyLLM()
        cfg = dict(S.cfg(), model="fake/test-model")
        article = {"id": "web_test", "title": title, "text": text, "image_path": None,
                   "source": "test", "date": None}
        res = S.run(analyze_article(tb, llm, cfg, tr, article=article, mode=mode))
        return res, seen, llm

    def _assert_clean(self, mode):
        title = "فَوْزُ الْمُنْتَخَبِ الجـــزائري"
        res, seen, llm = self._run(mode, VOCALIZED.replace("الْجَزَائِرِيُّ", "الجـــزائري"), title)
        self.assertNotIn("error", res, res)
        text_args = [(n, a["text"]) for n, a in seen if isinstance(a.get("text"), str) and a["text"]]
        self.assertTrue({"classify_text", "analyze_text"} <= {n for n, _ in text_args}, seen)
        for name, t in text_args:
            self.assertIsNone(MARKS.search(t), f"{name} received tashkeel/tatweel")
        if mode != "deterministic":
            self.assertTrue(llm.seen)
            for msgs in llm.seen:
                self.assertIsNone(MARKS.search(msgs), "an LLM agent saw tashkeel/tatweel")
        # hamza / ة / ى are left for normalize_arabic inside the tools (as in training)
        sent = dict(text_args)["classify_text"]
        self.assertIn("الدقيقة", sent)
        self.assertIn("على", sent)
        # keywords come out as whole words, same as for the plain article
        kws = [k for k in (res.get("analyse_texte") or {}).get("mots_cles") or []]
        self.assertTrue(kws, res.get("analyse_texte"))
        for k in kws:
            self.assertGreaterEqual(len(k), 3, kws)

    def test_multi_mode(self):
        self._assert_clean("multi")

    def test_single_mode(self):
        self._assert_clean("single")

    def test_deterministic_mode(self):
        self._assert_clean("deterministic")

    def test_clean_article_keeps_original(self):
        from agent.text_clean import clean_article
        a = {"title": "الجـــزائر", "text": VOCALIZED, "id": "x"}
        c = clean_article(a)
        self.assertEqual(c["title"], "الجزائر")
        self.assertEqual(c["title_original"], "الجـــزائر")
        self.assertEqual(c["text_original"], VOCALIZED)
        self.assertEqual(a["title"], "الجـــزائر")          # input dict untouched
        self.assertNotIn("text_original", clean_article({"text": PLAIN}))
