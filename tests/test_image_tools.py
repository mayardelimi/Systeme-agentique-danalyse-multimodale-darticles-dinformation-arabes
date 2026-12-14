"""Tests des image tools (analyze_image, check_coherence).

Lancer (racine du projet, venv actif) :
    pytest -q                              # tests rapides, sans modèle CLIP
    $env:RUN_INTEGRATION="1"; pytest -q    # + test du vrai serveur MCP (PowerShell)

Les tests rapides remplacent CLIP par de faux embeddings : ils vérifient la logique
(règles, seuils, erreurs, format des sorties), pas la qualité de CLIP (voir eval/).
"""
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image import analyze as an
from image import clip_engine, coherence, compat, describe, prompts, validate, vision
from image.validate import DATA_DIR, ROOT, ImageError

# ----------------------------------------------------------------------------- aides


@pytest.fixture
def tmp_data():
    d = DATA_DIR / "_pytest_tmp"
    d.mkdir(parents=True, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)


def make_noise(path, gray=False):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    if gray:
        arr = np.stack([arr[..., 0]] * 3, axis=-1)
    Image.fromarray(arr).save(path)


def payload(res):
    """Extrait le dict JSON d'un résultat call_tool (selon la version de mcp)."""
    if isinstance(res, tuple):
        res = res[1] if isinstance(res[1], dict) else res[0]
    if isinstance(res, dict):
        return res
    return json.loads(res[0].text)


# ----------------------------------------------------------------------------- compat


def test_compat_identity():
    for c in compat.CATEGORIES:
        assert compat.is_compatible(c, c)


def test_compat_incompatible():
    assert not compat.is_compatible("finance", "sports")
    assert not compat.is_compatible("medical", "religion")
    assert not compat.is_compatible("sports", "tech")


def test_compat_neighbours_symmetric():
    for a, b in compat.NEIGHBOUR_PAIRS:
        assert compat.is_compatible(a, b) and compat.is_compatible(b, a)


def test_canonical_aliases():
    assert compat.canonical("Sports") == "sports"
    assert compat.canonical("économie") == "finance"
    assert compat.canonical(" technology ") == "tech"
    assert compat.canonical("xyz") is None
    assert compat.canonical(None) is None


# ----------------------------------------------------------------------------- règle de cohérence


@pytest.mark.parametrize("t,v,score,level,rule", [
    ("sports", "generic", 0.50, "indéterminée", "generic_image"),
    ("sports", "sports", 0.30, "élevée", "table_compatible_and_clip_high"),
    ("sports", "sports", 0.20, "indéterminée", "intermediate"),
    ("sports", "sports", 0.10, "faible", "clip_below_low_threshold"),
    ("finance", "sports", 0.90, "faible", "table_incompatible"),
    ("finance", "politics", 0.20, "indéterminée", "intermediate"),
])
def test_decide(t, v, score, level, rule):
    assert coherence.decide(t, v, score, 0.18, 0.26) == (level, rule)


@pytest.mark.parametrize("conf,level,rule", [
    (0.30, "indéterminée", "table_incompatible_low_visual_confidence"),   # catégorie trop incertaine
    (0.49, "indéterminée", "table_incompatible_low_visual_confidence"),
    (0.50, "faible", "table_incompatible"),                                # seuil inclus côté alerte
    (0.90, "faible", "table_incompatible"),
    (None, "faible", "table_incompatible"),                                # confiance inconnue : inchangé
])
def test_decide_low_visual_confidence(conf, level, rule):
    assert coherence.decide("finance", "sports", 0.9, 0.18, 0.26, visual_conf=conf) == (level, rule)


def test_low_visual_confidence_does_not_touch_other_rules():
    # compatible : la confiance ne change rien ; générique : toujours indéterminée
    assert coherence.decide("sports", "sports", 0.30, 0.18, 0.26, visual_conf=0.1)[0] == "élevée"
    assert coherence.decide("sports", "sports", 0.10, 0.18, 0.26, visual_conf=0.1)[0] == "faible"
    assert coherence.decide("sports", "generic", 0.30, 0.18, 0.26, visual_conf=0.1)[0] == "indéterminée"


def test_decide_low_rule_disabled():
    assert coherence.decide("sports", "sports", -5.0, float("-inf"), 0.26)[0] == "indéterminée"


def test_thresholds_file(tmp_path, monkeypatch):
    f = tmp_path / "t.json"
    monkeypatch.setattr(coherence, "THRESHOLDS_PATH", f)
    assert coherence.load_thresholds()["calibrated"] is False          # fichier absent
    f.write_text(json.dumps({"lo": None, "hi": 0.24, "score_mode": "raw"}))
    th = coherence.load_thresholds()
    assert th["calibrated"] and th["lo"] == float("-inf") and th["hi"] == 0.24
    f.write_text("{pas du json")
    assert coherence.load_thresholds()["calibrated"] is False          # fichier corrompu


@pytest.fixture
def fake_clip(monkeypatch):
    """CLIP simulé : l'image est le vecteur (1,0,0), le « texte » règle le score."""
    state = {"score": 0.3}
    monkeypatch.setattr(clip_engine, "embed_image", lambda p: np.array([1.0, 0.0, 0.0]))
    monkeypatch.setattr(clip_engine, "embed_texts",
                        lambda texts: np.array([[state["score"], np.sqrt(1 - state["score"] ** 2), 0.0]]))
    monkeypatch.setattr(coherence, "load_thresholds",
                        lambda: {"lo": 0.18, "hi": 0.26, "score_mode": "raw", "calibrated": True})
    return state


def test_check_levels(tmp_data, fake_clip):
    p = tmp_data / "x.jpg"
    make_noise(p)
    for score, level in ((0.30, "élevée"), (0.20, "indéterminée"), (0.10, "faible")):
        fake_clip["score"] = score
        r = coherence.check("sports", "sports", "عنوان", str(p))
        assert r["coherence"] == level and r["alert"] == (level == "faible")
        assert abs(r["clip_score"] - score) < 1e-3
    assert {"rule", "table_compatible", "thresholds", "score_mode"} <= set(r)


def test_check_table_incompatible_alert(tmp_data, fake_clip):
    p = tmp_data / "x.jpg"
    make_noise(p)
    r = coherence.check("finance", "sports", "عنوان", str(p))
    assert r["coherence"] == "faible" and r["alert"] and r["rule"] == "table_incompatible"


def test_check_low_visual_confidence(tmp_data, fake_clip):
    p = tmp_data / "x.jpg"
    make_noise(p)
    r = coherence.check("finance", "sports", "عنوان", str(p), visual_confidence=0.3)
    assert r["coherence"] == "indéterminée" and not r["alert"]
    assert r["rule"] == "table_incompatible_low_visual_confidence" and r["visual_confidence"] == 0.3
    r = coherence.check("finance", "sports", "عنوان", str(p), visual_confidence=0.8)
    assert r["coherence"] == "faible" and r["alert"]
    assert coherence.check("finance", "sports", "عنوان", str(p))["visual_confidence"] is None


@pytest.mark.parametrize("bad", [1.5, -0.1, "abc"])
def test_check_invalid_visual_confidence(tmp_data, fake_clip, bad):
    p = tmp_data / "x.jpg"
    make_noise(p)
    with pytest.raises(ImageError) as e:
        coherence.check("sports", "sports", "عنوان", str(p), visual_confidence=bad)
    assert e.value.code == "invalid_input"


def test_check_generic_is_indeterminate(tmp_data, fake_clip):
    p = tmp_data / "x.jpg"
    make_noise(p)
    r = coherence.check("sports", "generic", "عنوان", str(p))
    assert r["coherence"] == "indéterminée" and not r["alert"] and r["table_compatible"] is None


@pytest.mark.parametrize("t,v,title,code", [
    ("zzz", "sports", "عنوان", "invalid_input"),
    ("generic", "sports", "عنوان", "invalid_input"),
    ("sports", "zzz", "عنوان", "invalid_input"),
    ("sports", "sports", "   ", "invalid_input"),
])
def test_check_invalid_inputs(tmp_data, fake_clip, t, v, title, code):
    p = tmp_data / "x.jpg"
    make_noise(p)
    with pytest.raises(ImageError) as e:
        coherence.check(t, v, title, str(p))
    assert e.value.code == code


def test_check_missing_image(fake_clip):
    with pytest.raises(ImageError) as e:
        coherence.check("sports", "sports", "عنوان", "data/inexistante.jpg")
    assert e.value.code == "image_not_found"


# ----------------------------------------------------------------------------- validation de chemin


def test_validate_ok_and_relative(tmp_data):
    p = tmp_data / "a.jpg"
    make_noise(p)
    assert validate.resolve_image(str(p)) == p.resolve()
    assert validate.resolve_image("data/_pytest_tmp/a.jpg") == p.resolve()   # relatif à la racine


@pytest.mark.parametrize("bad", ["", "   ", None, 12])
def test_validate_empty(bad):
    with pytest.raises(ImageError) as e:
        validate.resolve_image(bad)
    assert e.value.code == "image_not_found"


def test_validate_not_found():
    with pytest.raises(ImageError) as e:
        validate.resolve_image("data/nope.jpg")
    assert e.value.code == "image_not_found" and e.value.retryable is False


def test_validate_path_not_allowed():
    for outside in (Path(__file__), ROOT / "requirements.txt", "../server/server.py"):
        with pytest.raises(ImageError) as e:
            validate.resolve_image(str(outside))
        assert e.value.code in ("path_not_allowed", "image_not_found")
    with pytest.raises(ImageError) as e:
        validate.resolve_image(str(Path(__file__)))
    assert e.value.code == "path_not_allowed"


def test_validate_unreadable(tmp_data):
    p = tmp_data / "broken.jpg"
    p.write_bytes(b"ceci n'est pas une image")
    with pytest.raises(ImageError) as e:
        validate.resolve_image(str(p))
    assert e.value.code == "image_unreadable"


def test_validate_too_large(tmp_data, monkeypatch):
    p = tmp_data / "big.jpg"
    make_noise(p)
    monkeypatch.setattr(validate, "MAX_BYTES", 10)
    with pytest.raises(ImageError) as e:
        validate.resolve_image(str(p))
    assert e.value.code == "image_too_large"


# ----------------------------------------------------------------------------- règles « generic »

CLIP_NO = {"is_generic": False, "generic_reason": None}
CLIP_YES = {"is_generic": True, "generic_reason": "document"}
F0 = {"largest_face_ratio": 0.0, "flat_ratio": 0.10, "mean_saturation": 0.30}
P = {"bias": 1.0, "clip_threshold": 0.5, "face_ratio": 0.05, "flat_ratio": 0.7, "bw_saturation": 0.05}


def test_generic_rules():
    assert an.generic_decision(CLIP_NO, {**F0, "largest_face_ratio": 0.08}, P) == (True, "portrait", "face_detector")
    assert an.generic_decision(CLIP_NO, {**F0, "flat_ratio": 0.80}, P) == (True, "logo", "flat_background")
    assert an.generic_decision(CLIP_NO, {**F0, "mean_saturation": 0.01}, P) == (True, "archive", "grayscale")
    assert an.generic_decision(CLIP_YES, F0, P) == (True, "document", "clip")
    assert an.generic_decision(CLIP_NO, F0, P) == (False, None, None)


def test_generic_rules_detector_missing_and_disabled():
    assert an.generic_decision(CLIP_NO, {**F0, "largest_face_ratio": None}, P) == (False, None, None)
    off = {**P, "face_ratio": None, "flat_ratio": None, "bw_saturation": None}
    assert an.generic_decision(CLIP_NO, {"largest_face_ratio": 0.5, "flat_ratio": 0.99, "mean_saturation": 0.0}, off)[0] is False


def test_clip_decide_bias():
    logits = {c: 0.0 for c in prompts.ALL_PROMPTS}
    logits["sports"], logits["generic:archive"] = 10.0, 10.5
    d0 = clip_engine.decide(logits, 0.0)
    assert d0["category"] == "sports" and d0["is_generic"] and d0["generic_reason"] == "archive"
    assert not clip_engine.decide(logits, 4.0)["is_generic"]


def test_vision_features(tmp_data):
    p = tmp_data / "n.jpg"
    make_noise(p)
    f = vision.features(p)
    assert f["width"] == f["height"] == 200 and f["flat_ratio"] < 0.2 and f["mean_saturation"] > 0.1
    g = tmp_data / "g.jpg"
    make_noise(g, gray=True)
    assert vision.features(g)["mean_saturation"] < 0.01
    flat = tmp_data / "f.jpg"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(flat)
    assert vision.features(flat)["flat_ratio"] > 0.9


# ----------------------------------------------------------------------------- analyze_image (CLIP simulé)


@pytest.fixture
def fake_analyze(monkeypatch):
    n = len(describe.CONCEPTS)
    emb = np.zeros(n)
    emb[0] = 1.0
    monkeypatch.setattr(describe, "_concept_matrix", lambda: np.eye(n))
    monkeypatch.setattr(clip_engine, "embed_image", lambda p: emb)
    monkeypatch.setattr(an, "params", lambda: dict(an.DEFAULT_PARAMS, calibrated=False))
    result = {"category": "sports", "confidence": 0.9, "top3": [("sports", 0.9), ("culture", 0.05), ("tech", 0.03)],
              "is_generic": False, "generic_prob": 0.01, "generic_reason": None}
    monkeypatch.setattr(clip_engine, "classify_image", lambda path, **kw: dict(result))
    return result


def test_analyze_output_format(tmp_data, fake_analyze):
    p = tmp_data / "photo.jpg"
    make_noise(p)
    r = an.analyze(str(p))
    assert r["visual_category"] == "sports" and not r["is_generic"] and not r["low_confidence"]
    assert r["description_fr"].startswith("Image montrant :")
    assert describe.CONCEPTS[0][2] in r["description_ar"]
    assert len(r["top3"]) == 3 and set(r["quality"]) == {"width", "height", "blur", "low_quality"}
    assert {"best_category", "generic_reason", "generic_source", "concepts", "n_faces", "model"} <= set(r)
    json.dumps(r, ensure_ascii=False)          # sérialisable en JSON


def test_analyze_grayscale_is_archive(tmp_data, fake_analyze):
    p = tmp_data / "bw.jpg"
    make_noise(p, gray=True)
    r = an.analyze(str(p))
    assert r["visual_category"] == "generic" and r["generic_reason"] == "archive" and r["generic_source"] == "grayscale"
    assert r["best_category"] == "sports"       # la meilleure catégorie reste visible
    assert r["description_fr"].startswith("Image générique")


def test_analyze_low_confidence(tmp_data, fake_analyze):
    fake_analyze["confidence"] = 0.3
    p = tmp_data / "photo.jpg"
    make_noise(p)
    assert an.analyze(str(p))["low_confidence"] is True


def test_analyze_errors(tmp_data):
    with pytest.raises(ImageError) as e:
        an.analyze("data/_pytest_tmp/absent.jpg")
    assert e.value.code == "image_not_found"
    bad = tmp_data / "bad.jpg"
    bad.write_bytes(b"x")
    with pytest.raises(ImageError) as e:
        an.analyze(str(bad))
    assert e.value.code == "image_unreadable"


# ----------------------------------------------------------------------------- outils MCP (enregistrement)


def test_tools_registered_and_described():
    from mcp.server.fastmcp import FastMCP
    from tools import tools_image

    m = FastMCP("test")
    tools_image.register(m)
    tools = {t.name: t for t in asyncio.run(m.list_tools())}
    assert {"analyze_image", "check_coherence"} <= set(tools)
    for name in ("analyze_image", "check_coherence"):
        d = tools[name].description
        assert len(d) > 120 and ("Do not" in d or "ONLY" in d or "only" in d)   # dit quand ne PAS l'appeler

    res = payload(asyncio.run(m.call_tool("analyze_image", {"image_path": "data/absente.jpg"})))
    assert res["error"] == "image_not_found" and res["retryable"] is False
    res = payload(asyncio.run(m.call_tool("check_coherence", {
        "text_category": "zzz", "visual_category": "sports", "summary_or_title": "x", "image_path": "data/absente.jpg"})))
    assert res["error"] == "invalid_input"


# ----------------------------------------------------------------------------- intégration : vrai serveur MCP en stdio


@pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1",
                    reason="définir RUN_INTEGRATION=1 (charge les vrais modèles, quelques dizaines de secondes)")
def test_server_stdio_roundtrip():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    imgs = sorted((ROOT / "data" / "test_images").glob("*.jpg"))
    if not imgs:
        pytest.skip("aucune image dans data/test_images")

    async def go():
        params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server" / "server.py")],
                                       env=dict(os.environ))  # le client MCP ne transmet sinon qu'un sous-ensemble
        async with stdio_client(params) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()
                names = {t.name for t in (await s.list_tools()).tools}
                a = json.loads((await s.call_tool("analyze_image", {"image_path": str(imgs[0])})).content[0].text)
                c = json.loads((await s.call_tool("check_coherence", {
                    "text_category": "sports", "visual_category": a["visual_category"],
                    "summary_or_title": "منتخب الجزائر يفوز في مباراة ودية", "image_path": str(imgs[0])})).content[0].text)
                e = json.loads((await s.call_tool("analyze_image", {"image_path": "data/absente.jpg"})).content[0].text)
                return names, a, c, e

    names, a, c, e = asyncio.run(go())
    assert {"analyze_image", "check_coherence"} <= names
    assert "visual_category" in a and "description_fr" in a
    assert c["coherence"] in ("élevée", "faible", "indéterminée") and isinstance(c["alert"], bool)
    assert e["error"] == "image_not_found"
