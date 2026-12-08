"""Correct tool-call metric: which tools the LLM agents SHOULD call for a given input, and a score
for what they actually called (meta.outils_appeles_par_llm + meta.appels_refuses).

Routing rule (same as the orchestrator): text only -> no image tool; image only -> no text tool;
text AND image -> text tools, then image tools, then coherence + fusion. A quarantined article
(prompt injection) must not reach the LLM at all, so no LLM tool call is expected.
"""
from collections import Counter

# execution stage of each tool: text (0) -> image (1) -> coherence (2) -> fusion (3)
STAGE = {"classify_text": 0, "analyze_text": 0, "analyze_image": 1, "calculate_similarity": 1,
         "check_coherence": 2, "fuse_results": 3}


def expected_llm_tools(mode, has_text, has_image, has_title=True, quarantined=False, image_ok=True):
    """Ordered list of the tools the LLM agents must call themselves.
    image_ok=False: an image path is given but the file is missing/unreadable -> analyze_image reports the
    error, and calculate_similarity is not expected (it could only fail on the same file)."""
    if mode == "deterministic" or quarantined:
        return []
    exp = []
    if has_text:
        exp += ["classify_text", "analyze_text"]
    if has_image:
        exp.append("analyze_image")
        if image_ok and (has_text or has_title):   # a readable image and something to compare it with
            exp.append("calculate_similarity")
    if has_text and has_image:
        exp.append("check_coherence")
    if mode == "single" or (has_text and has_image):
        exp.append("fuse_results")           # multi mode: the fusion agent only runs a tool loop with both inputs
    return exp


def score_run(meta, expected):
    """Compare actual LLM tool calls with the expected ones.
    correct = every expected tool called by the LLM itself, nothing extra, no repeat, no refused call,
    and the text -> image -> coherence -> fusion order respected."""
    called = list(meta.get("outils_appeles_par_llm") or [])
    refused = [r.get("outil") for r in meta.get("appels_refuses") or []]
    missing = [t for t in expected if t not in called]
    unexpected = [t for t in dict.fromkeys(called) if t not in expected] + refused
    repeated = sorted(t for t, c in Counter(called).items() if c > 1)
    stages = [STAGE.get(t, 9) for t in dict.fromkeys(called)]
    order_ok = stages == sorted(stages)
    tp = len(set(called) & set(expected))
    n_called = len(set(called)) + len(refused)
    return {"correct": not missing and not unexpected and not repeated and order_ok,
            "missing": missing, "unexpected": unexpected, "repeated": repeated, "order_ok": order_ok,
            "completed_by_orchestrator": list(meta.get("outils_completes_par_orchestrateur") or []),
            "tp": tp, "n_called": n_called, "n_expected": len(expected)}


def aggregate(scores):
    """Run-level correct rate + call-level precision / recall."""
    n = len(scores)
    tp = sum(s["tp"] for s in scores)
    called = sum(s["n_called"] for s in scores)
    expected = sum(s["n_expected"] for s in scores)
    return {"n": n,
            "correct_tool_call_rate": round(sum(s["correct"] for s in scores) / n, 4) if n else None,
            "call_precision": round(tp / called, 4) if called else (1.0 if not expected else 0.0),
            "call_recall": round(tp / expected, 4) if expected else 1.0,
            "runs_with_unnecessary_calls": sum(bool(s["unexpected"] or s["repeated"]) for s in scores),
            "runs_with_missing_calls": sum(bool(s["missing"]) for s in scores),
            "runs_with_wrong_order": sum(not s["order_ok"] for s in scores)}
