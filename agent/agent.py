import json

from agent import prompting as P
from agent.guards import detect_injection, guard_synthesis, injection_excerpts
from agent.input_split import arabic_ratio, apply_labels, split_input
from agent.llm import MissingApiKey, _extract_json_obj, check_api_key
from agent.trail import decision_trail


def _ok(d):
    return isinstance(d, dict) and "error" not in d


def clean_schema(s):
    """Make an MCP JSON schema acceptable to Gemini/LiteLLM (no null-anyOf, titles, defaults)."""
    if isinstance(s, list):
        return [clean_schema(x) for x in s]
    if not isinstance(s, dict):
        return s
    if "anyOf" in s:
        non_null = [x for x in s["anyOf"] if x.get("type") != "null"]
        if len(non_null) == 1:
            merged = {**{k: v for k, v in s.items() if k != "anyOf"}, **non_null[0]}
            return clean_schema(merged)
    return {k: clean_schema(v) for k, v in s.items() if k not in ("title", "default", "$defs")}


def _short(desc, n):
    """First sentence of a tool description, at most n chars (shorter schemas = fewer prompt tokens)."""
    d = (desc or "").strip().split("\n\n")[0].replace("\n", " ")
    if not n or len(d) <= n:
        return d
    cut = d[:n]
    dot = cut.rfind(". ")
    return cut[:dot + 1] if dot > n // 3 else cut.rstrip() + "…"


def llm_tools(all_tools, allowed, hidden=None, desc_chars=0):
    """OpenAI-style tool list for `allowed` tools, hiding system-bound parameters."""
    hidden = hidden or {}
    out = []
    for t in all_tools:
        if t["name"] not in allowed:
            continue
        sch = clean_schema(t["inputSchema"] or {"type": "object", "properties": {}})
        props = {k: v for k, v in sch.get("properties", {}).items() if k not in hidden.get(t["name"], ())}
        sch = {**sch, "type": "object", "properties": props,
               "required": [r for r in sch.get("required", []) if r in props]}
        out.append({"type": "function", "function": {"name": t["name"], "description": _short(t["description"], desc_chars),
                                                      "parameters": sch}})
    return out


# ----------------------------------------------------------------- run state
class Run:
    """Everything produced by tools in one analysis (single source of truth)."""

    def __init__(self, article, cfg):
        self.article, self.cfg = article, cfg
        self.res = {}                 # tool name -> last result
        self.called_by_llm, self.completed_by_orchestrator, self.alertes = [], [], []
        self.llm_synthese = None      # candidate synthesis written by the LLM (checked by guard_synthesis)
        self.quarantine = False       # prompt injection in the article: no LLM call at all
        self.review_reasons = []      # why a human must check this result (empty = no review needed)
        self.rejected = []            # tool calls refused by the orchestrator (not allowed / bad arguments)
        self.human_decisions = []     # questions asked to the user during the run, with the answers
        self.instruction = None       # the user's instruction, separated from the article (user messages only)
        self.instruction_meta = {"texte": None, "source": "aucune"}
        self.language = None          # language gate on the article only
        self.tool_log = []            # every tool run, in order: who ran it and the result (decision trail)

    def flag_review(self, reason):
        if reason not in self.review_reasons:
            self.review_reasons.append(reason)

    # lazy getters used to bind tool arguments
    def text(self): return self.article.get("text")
    def cat(self): return self.res.get("classify_text")
    def ana(self): return self.res.get("analyze_text")
    def img(self): return self.res.get("analyze_image") or self.res.get("classify_image")
    def sim(self):
        r = self.res.get("calculate_similarity")
        return r.get("similarite") if _ok(r) else None
    def sim_text(self):
        parts = [self.article.get("title") or ""]
        a = self.ana()
        if _ok(a) and a.get("summary"):
            parts.append(a["summary"])
        t = ". ".join(p for p in parts if p).strip() or (self.text() or "").strip()
        return t[: int(self.cfg.get("similarity_text_max_chars", 300))]
    def needs_coherence(self):
        """Text-image coherence only makes sense when both inputs are present."""
        return bool((self.text() or "").strip() and self.article.get("image_path"))
    def article_meta(self):
        return {k: self.article.get(k) for k in ("id", "title", "source", "date", "image_path")}

    def bindings(self):
        c, i = self.cat, self.img
        g = lambda f, k: (lambda: (f().get(k) if _ok(f()) else None))
        has_img = lambda: self.article.get("image_path")
        return {
            "classify_text": {"text": self.text},
            "analyze_text": {"text": self.text},
            "preprocess_text": {"text": self.text},
            "analyze_image": {"image_path": has_img, "with_caption": True},
            "classify_image": {"image_path": has_img},
            "calculate_similarity": {"text": self.sim_text, "image_path": has_img},
            "check_coherence": {"text_category": g(c, "category"), "text_confidence": g(c, "confidence"),
                                "visual_category": g(i, "categorie_visuelle"), "image_confidence": g(i, "confiance"),
                                "similarity": self.sim},
            "fuse_results": {"article": self.article_meta, "categorie_texte": c, "analyse_texte": self.ana,
                             "analyse_image": i, "similarite": self.sim,
                             "coherence": lambda: self.res.get("check_coherence"),
                             "pretraitement": lambda: self.res.get("_pretraitement"),
                             "alertes": lambda: list(self.alertes)},
        }


async def exec_tool(toolbox, run: Run, name, llm_args=None, agent="", by_llm=False):
    """Execute one tool: system-bound args override whatever the LLM sent."""
    schema = next((t["inputSchema"] for t in toolbox.tools if t["name"] == name), None)
    props = (schema or {}).get("properties")
    args = {k: v for k, v in (llm_args or {}).items() if props is None or k in props}
    for k, v in run.bindings().get(name, {}).items():
        if props is None or k in props:
            val = v() if callable(v) else v
            if val is not None or k in args:
                args[k] = val
    if name in ("analyze_image", "calculate_similarity", "classify_image") and not args.get("image_path"):
        res = {"error": "image_not_found", "message": "this article has no image.", "retryable": False}
    else:
        res = await toolbox.call(name, args, agent)
    run.res[name] = res
    (run.called_by_llm if by_llm else run.completed_by_orchestrator).append(name)
    run.tool_log.append({"outil": name, "agent": agent, "par_llm": by_llm, "resultat": res})
    return res


async def call_logged(toolbox, run, name, args, agent):
    """Code-called tool outside the bindings (preprocess_text): traced in the decision trail too."""
    res = await toolbox.call(name, args, agent)
    run.tool_log.append({"outil": name, "agent": agent, "par_llm": False, "resultat": res})
    return res


async def tool_loop(toolbox, llm, run, agent, system, user, allowed, required=(), max_steps=6):
    """Generic tool-calling loop restricted to `allowed` tools. Returns final assistant text."""
    hidden = {n: tuple(b) for n, b in run.bindings().items()}
    tools = llm_tools(toolbox.tools, allowed, hidden, int((run.cfg.get("prompt_budget") or {}).get("tool_description_chars", 0)))
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    final = ""
    for _step in range(max_steps):
        try:
            m = await llm.complete(msgs, tools, agent)
        except Exception as e:
            run.alertes.append(f"Erreur LLM ({agent} : {type(e).__name__}) : repli vers l'exécution déterministe.")
            break
        calls = getattr(m, "tool_calls", None) or []
        if not calls:
            final = (getattr(m, "content", "") or "").strip()
            break
        msgs.append({"role": "assistant", "content": getattr(m, "content", None) or "",
                     "tool_calls": [{"id": c.id, "type": "function",
                                     "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
                                    for c in calls]})
        if all(c.function.name in run.res and _ok(run.res[c.function.name]) for c in calls):
            # Avoid infinite repeat loops on small local models; orchestrator's ensure() handles any remaining tools
            if any(c.function.name in allowed for c in calls) and _step > 0:
                break
        for c in calls:
            name = c.function.name
            if name not in allowed:
                res = {"error": "tool_not_allowed", "message": f"'{name}' is not available to this agent.", "retryable": False}
                run.rejected.append({"agent": agent, "outil": name, "erreur": "tool_not_allowed"})
            else:
                try:
                    a = json.loads(c.function.arguments or "{}")
                    if not isinstance(a, dict):
                        raise ValueError
                    res = await exec_tool(toolbox, run, name, a, agent, by_llm=True)
                except (ValueError, json.JSONDecodeError):
                    res = {"error": "invalid_tool_arguments", "message": "arguments were not a JSON object.", "retryable": False}
                    run.rejected.append({"agent": agent, "outil": name, "erreur": "invalid_tool_arguments"})
            msgs.append({"role": "tool", "tool_call_id": c.id, "name": name, "content": P.tool_result_for_llm(name, res, run.cfg)})
        if required and all(r in run.res and (_ok(run.res[r]) or not run.res[r].get("retryable")) for r in required):
            break          # everything needed is done: skip the final LLM round (saves quota)
    return final


async def ensure(toolbox, run, names, agent, alert=True):
    """Orchestrator completes tools an agent skipped (alert only if an LLM agent skipped them)."""
    for n in names:
        if n not in run.res:
            await exec_tool(toolbox, run, n, None, agent)
            if alert:
                run.alertes.append(f"Outil « {n} » non appelé par l'agent : exécuté par l'orchestrateur.")


IMAGE_UNUSABLE = {"image_not_found", "unsupported_image_format"}


async def ensure_image(toolbox, run, allowed, alert):
    """analyze_image first; calculate_similarity only if the image could be read (comparing a missing
    image with the text would just fail again, so an agent that skips it is right)."""
    await ensure(toolbox, run, [n for n in ("analyze_image",) if n in allowed], "orchestrateur", alert)
    if (run.res.get("analyze_image") or {}).get("error") in IMAGE_UNUSABLE:
        return
    await ensure(toolbox, run, [n for n in ("calculate_similarity",) if n in allowed], "orchestrateur", alert)


# --------------------------------------------------------------- the agents
def llm_rounds(cfg, mode):
    """multi mode runs an LLM tool-choice round per agent unless `llm_tool_rounds: false`: the tools of each
    agent are then code-called (their choice is fixed by the input) and the LLM only writes the synthesis."""
    return mode == "multi" and cfg.get("llm_tool_rounds", True)


async def text_agent(toolbox, llm, run, cfg, mode):
    pre = await call_logged(toolbox, run, "preprocess_text", {"text": run.text()}, "agent_texte")
    if _ok(pre):
        run.res["_pretraitement"] = {"nb_mots": len(run.text().split()),
                                     "nb_caracteres_normalises": len(pre.get("normalized_text", ""))}
    allowed = {"classify_text", "analyze_text"}
    if llm_rounds(cfg, mode):
        await tool_loop(toolbox, llm, run, "agent_texte", cfg["prompts"]["text_agent"], P.text_user(run, cfg), allowed,
                        required=allowed, max_steps=cfg.get("max_steps", 4))
    await ensure(toolbox, run, ["classify_text", "analyze_text"], "orchestrateur", llm_rounds(cfg, mode))


async def image_agent(toolbox, llm, run, cfg, mode):
    allowed = {"analyze_image"}
    if run.sim_text():                 # nothing to compare the image with on image-only input
        allowed.add("calculate_similarity")
    if llm_rounds(cfg, mode):
        await tool_loop(toolbox, llm, run, "agent_image", cfg["prompts"]["image_agent"],
                        P.image_user(run, cfg, "calculate_similarity" in allowed),
                        allowed, required=allowed, max_steps=cfg.get("max_steps", 4))
    await ensure_image(toolbox, run, allowed, llm_rounds(cfg, mode))


async def fusion_agent(toolbox, llm, run, cfg, mode):
    allowed = {"check_coherence", "fuse_results"}
    both = run.needs_coherence()
    # single input: nothing to compare, so no tool-calling round; fuse_results fills the coherence block itself
    if llm_rounds(cfg, mode) and both:
        await tool_loop(toolbox, llm, run, "agent_fusion", cfg["prompts"]["fusion_agent"],
                        P.fusion_user(run, cfg), allowed, required=allowed, max_steps=cfg.get("max_steps", 4))
    await ensure(toolbox, run, ["check_coherence", "fuse_results"] if both else ["fuse_results"],
                 "orchestrateur", llm_rounds(cfg, mode) and both)
    fused = run.res.get("fuse_results")
    if mode == "multi" and _ok(fused):
        desc = (fused.get("analyse_image") or {}).get("description")
        if desc and detect_injection(desc):
            run.alertes.append("Contenu suspect : motif d'injection de prompt détecté dans la description d'image ; "
                               "ignorée pour la synthèse. Revue humaine requise.")
            run.flag_review("injection_prompt_image")
        run.llm_synthese = await write_synthesis(llm, cfg, fused, "agent_fusion", run)


async def write_synthesis(llm, cfg, fused, agent, run):
    resume = (fused.get("analyse_texte") or {}).get("resume")
    if resume and detect_injection(resume):          # the extractive summary is article text: never forward injections
        resume = "[résumé omis : motif d'injection de prompt détecté]"
    desc = (fused.get("analyse_image") or {}).get("description")
    if desc and detect_injection(desc):
        desc = "[description omise : motif d'injection de prompt détecté]"
    brief = {"categorie_texte": fused.get("categorie_texte"), "resume": resume,
             "description_image": desc,
             "coherence": {k: fused["coherence"].get(k) for k in ("statut", "explication", "similarite_clip")},
             "alertes": fused.get("alertes")}
    try:
        m = await llm.complete([{"role": "system", "content": cfg["prompts"]["fusion_synthesis"]},
                                {"role": "user", "content": P.synthesis_user(run, cfg, brief)}],
                               None, agent)
        return (getattr(m, "content", "") or "").strip()
    except Exception:
        return ""


async def single_agent(toolbox, llm, run, cfg):
    allowed = {"classify_text", "analyze_text", "analyze_image", "calculate_similarity", "check_coherence", "fuse_results"}
    has_text = bool((run.text() or "").strip())
    if not has_text:
        allowed -= {"classify_text", "analyze_text"}
        if not run.sim_text():
            allowed.discard("calculate_similarity")
    if not run.needs_coherence():
        allowed.discard("check_coherence")
    if not run.article.get("image_path"):          # no image: do not even offer the image tools (fewer tokens)
        allowed -= {"analyze_image", "calculate_similarity"}
    final = await tool_loop(toolbox, llm, run, "agent_unique", cfg["prompts"]["single_agent"],
                            P.single_user(run, cfg, allowed), allowed, max_steps=cfg.get("max_steps", 4) + 4)
    pre = await call_logged(toolbox, run, "preprocess_text", {"text": run.text()}, "orchestrateur") if has_text else None
    if _ok(pre):
        run.res["_pretraitement"] = {"nb_mots": len(run.text().split()),
                                     "nb_caracteres_normalises": len(pre.get("normalized_text", ""))}
    if run.article.get("image_path"):
        await ensure_image(toolbox, run, allowed, True)
    await ensure(toolbox, run, [n for n in ("classify_text", "analyze_text", "check_coherence", "fuse_results")
                                if n != "check_coherence" or n in allowed], "orchestrateur")
    # fuse_results may have been called before the other tools: refresh it with the complete state
    if "fuse_results" in run.called_by_llm and "fuse_results" not in run.completed_by_orchestrator:
        await exec_tool(toolbox, run, "fuse_results", None, "orchestrateur")
    run.llm_synthese = final


# -------------------------------------------------------------- orchestrator
# Section of the final JSON -> MCP tool that produced it. Any other section is built by fuse_results itself.
SECTION_TOOL = {"categorie_texte": "classify_text", "analyse_texte": "analyze_text",
                "analyse_image": "analyze_image", "coherence": "check_coherence"}


def validate_final(d):
    try:
        from agent.schema import validate_result
    except ImportError:
        return None, ["pydantic_not_installed"]
    return validate_result(d)


# ------------------------------------------------------- human in the loop
async def ask(ask_human, run, question):
    """Ask the user one question mid-run. No hook, no answer (timeout) or an unknown answer -> the default,
    i.e. the cautious behaviour the agent would have had without a human."""
    if ask_human is None:                    # no human connected (batch, eval, API): nothing is asked
        return question["default"], False
    values = [o["value"] for o in question["options"]]
    try:
        answer = await ask_human(question)
    except Exception:
        answer = None
    by = "utilisateur" if answer in values else "défaut (pas de réponse)"
    if answer not in values:
        answer = question["default"]
    run.human_decisions.append({"type": question["type"], "question": question["question"],
                                "options": values, "reponse": answer, "par": by})
    return answer, by == "utilisateur"


async def ask_release_quarantine(ask_human, run, hits):
    """Prompt injection detected: the user decides whether the LLM may read this article anyway."""
    q = {"id": "quarantaine", "type": "quarantaine",
         "question": "Un motif d'injection de prompt a été détecté dans l'article. Le LLM doit-il quand même le lire ?",
         "contexte": {"extraits": injection_excerpts(run.article.get("title"), run.text())[:3]},
         "options": [{"value": "garder", "label": "Garder en quarantaine",
                      "detail": "Outils déterministes uniquement, aucun appel au LLM (recommandé)."},
                     {"value": "liberer", "label": "Libérer l'article",
                      "detail": "C'est un faux positif : analyse normale avec le LLM."}],
         "default": "garder"}
    answer, by_user = await ask(ask_human, run, q)
    return answer == "liberer" and by_user


async def ask_text_category(ask_human, toolbox, run):
    """Low-confidence text category: the user picks the right one among the model's top 3.
    The choice replaces the category for the rest of the run (coherence, fusion, synthesis)."""
    ct = run.res.get("classify_text")
    if not (_ok(ct) and ct.get("low_confidence") and ct.get("top3")):
        return False
    top3 = ct["top3"]
    q = {"id": "categorie_texte", "type": "categorie_texte",
         "question": f"Le modèle hésite sur la catégorie du texte (confiance {ct.get('confidence', 0):.2f}). "
                     "Laquelle est la bonne ?",
         "contexte": {"titre": run.article.get("title"), "extrait": (run.text() or "")[:300]},
         "options": [{"value": o["category"], "label": o["category"], "confiance": o["confidence"]} for o in top3]
                    + [{"value": "incertain", "label": "Aucune / je ne sais pas",
                        "detail": "Garder la catégorie incertaine et demander une revue."}],
         "default": "incertain"}
    answer, by_user = await ask(ask_human, run, q)
    if not by_user or answer == "incertain":
        return False
    run.res["classify_text"] = {**ct, "category": answer, "confidence": 1.0, "low_confidence": False,
                                "source": "humain", "confiance_modele": ct.get("confidence"),
                                "categorie_modele": ct.get("category")}
    run.alertes.append(f"Catégorie du texte choisie par l'utilisateur : « {answer} » "
                       f"(le modèle proposait « {ct.get('category')} » avec une confiance de {ct.get('confidence', 0):.2f}).")
    return True


# ------------------------------------------------- instruction / article separation
def _split_detail(sp):
    instr = sp.instruction or "aucune"
    debut = (sp.article or "")[:90] + ("…" if len(sp.article or "") > 90 else "")
    return f"Consigne : « {instr} » · Article : « {debut} »"


async def ask_split(ask_human, run, sp):
    """The split between instruction and article is uncertain: show both parts and let the user confirm or pick
    another split. No answer -> nothing is guessed: the run stops before any tool runs."""
    options = [{"value": "confirmer", "label": "Oui, c'est bien séparé", "detail": _split_detail(sp)}]
    for k, alt in enumerate(sp.alternatives[:2]):
        label = "Tout est l'article (aucune consigne)" if alt.instruction is None else "Seulement cette consigne"
        options.append({"value": f"alternative_{k}", "label": label, "detail": _split_detail(alt)})
    options.append({"value": "annuler", "label": "Annuler", "detail": "Je reformule mon message."})
    q = {"id": "separation_consigne", "type": "separation_consigne",
         "question": "Je ne suis pas sûr d'avoir bien séparé votre consigne de l'article. Est-ce correct ?",
         "contexte": sp.public(), "options": options, "default": "annuler"}
    answer, by_user = await ask(ask_human, run, q)
    if not by_user or answer == "annuler":
        return None
    if answer == "confirmer":
        return sp
    return sp.alternatives[int(answer.rsplit("_", 1)[1])]


async def llm_confirm_split(llm, sp, text):
    """Optional: ask the LLM to label ONLY the borderline edge chunks (never the middle of the article)."""
    idx = [i for i, c in enumerate(sp.chunks) if c.label == "borderline" and (c in sp.head or c in sp.tail)]
    if not idx:
        return sp
    items = {str(n): sp.chunks[i].text[:300] for n, i in enumerate(idx)}
    msgs = [{"role": "system", "content": "Tu étiquettes des fragments pris au début ou à la fin d'un message. "
                                          "Pour chaque fragment, réponds \"instruction\" s'il s'adresse à l'assistant "
                                          "(demande, consigne) ou \"article\" s'il fait partie de l'article de presse. "
                                          "Réponds uniquement en JSON : {\"etiquettes\": {\"0\": \"...\"}}."},
            {"role": "user", "content": "<fragments>" + json.dumps(items, ensure_ascii=False) + "</fragments>"}]
    try:
        m = await llm.complete(msgs, None, "separation_entree")
    except Exception:
        return sp
    labels = (_extract_json_obj(getattr(m, "content", "") or "") or {}).get("etiquettes") or {}
    mapped = {idx[int(k)]: v for k, v in labels.items() if str(k).isdigit() and int(k) < len(idx)}
    return apply_labels(sp, text, mapped) if mapped else sp


async def resolve_input(run, llm, cfg, ask_human, mode, instruction, detect):
    """Separate the user's instruction from the article. Returns None when done, or an error dict when the
    split is uncertain and nobody confirmed it (then no tool has run)."""
    text = run.article.get("text") or ""
    if instruction is not None:                       # already separated by the caller
        run.instruction = instruction.strip()[:600] or None
        run.instruction_meta = {"texte": run.instruction, "source": "fournie" if run.instruction else "aucune"}
        return None
    if not detect or not text.strip():
        return None
    sp = split_input(text)
    scfg = cfg.get("input_split") or {}
    if sp.status == "uncertain" and scfg.get("llm_confirm_edges") and llm is not None and mode != "deterministic":
        sp = await llm_confirm_split(llm, sp, text)
    by = "regles" if sp.source == "regles" else "regles+llm"
    if sp.status == "uncertain":
        chosen = await ask_split(ask_human, run, sp)
        if chosen is None:
            return {"error": "input_split_uncertain", "retryable": False,
                    "message": "Séparation consigne / article incertaine et non confirmée : aucune analyse lancée. "
                               "Renvoyez l'article seul (et la consigne dans le champ « instruction »).",
                    "separation": sp.public(),
                    "alternatives": [a.public() for a in sp.alternatives]}
        sp, by = chosen, "utilisateur"
    run.article["text"] = sp.article
    run.instruction = sp.instruction
    run.instruction_meta = {"texte": sp.instruction, "source": "detectee" if sp.instruction else "aucune",
                            "confirmee_par": by, "separation": sp.public()}
    return None


def language_gate(run, cfg):
    """Arabic-script ratio of the ARTICLE only (the instruction may be in any language). Warns, never refuses."""
    text = (run.text() or "").strip()
    if not text:
        return
    thr = float((cfg.get("language_gate") or {}).get("min_arabic_ratio", 0.5))
    ratio = arabic_ratio(text)
    run.language = {"ratio_arabe": round(ratio, 3), "seuil": thr, "conforme": ratio >= thr}
    if ratio < thr:
        run.alertes.append(f"Avertissement langue : l'article ne semble pas rédigé en arabe (lettres arabes : "
                           f"{ratio:.0%}, seuil {thr:.0%}). Les outils de texte sont prévus pour l'arabe : "
                           "résultats à interpréter avec prudence.")


def uncertainty_reasons(final, run):
    """Low-confidence or out-of-scope results on which the agent must not conclude on its own."""
    out = []
    ct, ai = final.get("categorie_texte"), final.get("analyse_image")
    if ct and ct.get("faible_confiance"):
        out.append("confiance_texte_faible")
    if ct is None and (run.text() or "").strip():
        out.append("texte_non_classe")          # e.g. not Arabic: out of scope, no category
    if ai and ai.get("faible_confiance"):
        out.append("confiance_image_faible")
    if (final.get("coherence") or {}).get("regle") == "confiance_faible" and not out:
        out.append("confiance_faible")
    return out


def finalize(run, tracer, mode, use_llm_synthesis=True):
    """Final JSON from the current fuse_results output (None if fusion failed)."""
    fused = run.res.get("fuse_results")
    if not _ok(fused):
        return None
    final = dict(fused)
    statut = final["coherence"]["statut"]
    img = final.get("analyse_image") or {}
    txt, src = guard_synthesis(statut, run.llm_synthese if use_llm_synthesis else None,
                               img.get("description"), final["synthese"])
    resume = (final.get("analyse_texte") or {}).get("resume")
    if resume and detect_injection(resume):          # the deterministic draft quotes the summary: never echo an injection
        txt = txt.replace(resume, "[résumé omis : contenu suspect]")
    uncertain = uncertainty_reasons(final, run)
    alertes = list(run.alertes)
    if uncertain:
        # uncertainty rule: do not conclude, ask for a human check instead
        txt = ("Conclusion réservée : confiance insuffisante (" + ", ".join(uncertain) + "), "
               "vérification humaine requise. " + txt)
        alertes.append("Confiance insuffisante : l'agent ne conclut pas et demande une vérification humaine.")
    if run.quarantine:
        txt = "Analyse réalisée sans LLM (contenu suspect) : résultat à faire vérifier par un humain. " + txt
    reasons = run.review_reasons + [u for u in uncertain if u not in run.review_reasons]
    ct = run.res.get("classify_text") or {}
    if final.get("categorie_texte") and ct.get("source") == "humain":
        final["categorie_texte"] = {**final["categorie_texte"], "source": "humain",
                                    "categorie_modele": ct.get("categorie_modele"),
                                    "confiance_modele": ct.get("confiance_modele")}
    final["synthese"] = txt
    final["alertes"] = list(dict.fromkeys(final["alertes"] + alertes))
    final["meta"] = {**(final.get("meta") or {}), "synthese_source": src, "mode": mode,
                     "quarantaine": run.quarantine, "revue_humaine_requise": bool(reasons),
                     "motifs_revue": reasons, "appels_refuses": run.rejected,
                     "outils_appeles_par_llm": run.called_by_llm,
                     "outils_completes_par_orchestrateur": run.completed_by_orchestrator,
                     "decisions_humaines": run.human_decisions,
                     "consigne": run.instruction_meta, "langue_article": run.language,
                     "trace": tracer.summary()}
    return {"parcours_decision": decision_trail(run, final), **final}


async def repair_schema(toolbox, run, errs, attempt):
    """Send each invalid section back to the tool that produced it, then re-run fuse_results.
    Attempt 0 re-runs the tool; on the next attempt its output is replaced by an error, so
    fuse_results leaves the section empty (null) with an alert instead of keeping bad values."""
    from agent.schema import failing_sections
    tools = sorted({SECTION_TOOL[s] for s in failing_sections(errs) if s in SECTION_TOOL})
    for t in tools:
        if attempt == 0:
            await exec_tool(toolbox, run, t, None, "orchestrateur")
        else:
            run.res[t] = {"error": "invalid_tool_output", "retryable": False,
                          "message": f"sortie de {t} non conforme au schéma, même après un nouvel essai."}
    # check_coherence uses the text and image results: refresh it if one of them changed
    if run.needs_coherence() and "check_coherence" in run.res and "check_coherence" not in tools \
            and {"classify_text", "analyze_image"} & set(tools):
        await exec_tool(toolbox, run, "check_coherence", None, "orchestrateur")
    run.alertes.append(f"JSON final non conforme au schéma ({'; '.join(errs)[:300]}) : "
                       f"renvoyé à {', '.join(tools) or 'fuse_results'} (tentative {attempt + 1}).")
    await exec_tool(toolbox, run, "fuse_results", None, "orchestrateur")
    return tools or ["fuse_results"]


async def analyze_article(toolbox, llm, cfg, tracer, article_id=None, article=None, image_override=None, mode=None,
                          ask_human=None, instruction=None, detect_instruction=False):
    """Full workflow. Returns the final French JSON (dict) or an {error,...} dict.
    ask_human: optional async callback(question dict) -> chosen option value (or None). When given, the run
    pauses to ask the user (1) whether to release a quarantined article and (2) which of the top-3 text
    categories is right when the classifier is not confident. Without it, the cautious default applies.
    instruction: the user's instruction, already separated from article["text"].
    detect_instruction: the text box may hold an instruction around the article (web UI, CLI --text-file): the
    edges are inspected and trimmed; an uncertain split is confirmed by the user before any tool runs."""
    mode = mode or cfg.get("mode", "multi")
    notes = []
    if mode in ("multi", "single"):
        try:
            if llm is None:
                raise MissingApiKey("no LLM configured.")
            check_api_key(cfg["model"])
        except MissingApiKey as e:
            notes.append(f"LLM indisponible ({e}) : exécution en mode déterministe (sans LLM).")
            mode = "deterministic"
    with tracer.span("analysis", agent="orchestrateur", mode=mode, article_id=article_id or (article or {}).get("id")):
        if article is None:
            article = await toolbox.call("get_article", {"article_id": article_id}, "orchestrateur")
            if not _ok(article):
                return {"error": article.get("error", "get_article_failed"), "message": article.get("message"),
                        "retryable": article.get("retryable", False), "article_id": article_id}
        article = dict(article)
        if image_override is not None:
            article["image_path"] = image_override or None
        run = Run(article, cfg)
        run.alertes += notes
        err = await resolve_input(run, llm if mode != "deterministic" else None, cfg, ask_human, mode,
                                  instruction, detect_instruction)
        if err:
            return err
        language_gate(run, cfg)
        if not (article.get("text") or "").strip():
            run.alertes.append("Texte de l'article absent : analyse du texte impossible.")
            run.res["classify_text"] = run.res["analyze_text"] = {"error": "invalid_input", "message": "article text is missing.", "retryable": False}
        hits = detect_injection(article.get("title"), article.get("text"))     # the article only, never the instruction
        # no LLM in deterministic mode: nothing to release, so nothing to ask
        if hits and mode != "deterministic" and await ask_release_quarantine(ask_human, run, hits):
            run.alertes.append("Motif d'injection de prompt détecté, mais l'utilisateur a jugé l'article sûr : "
                               "quarantaine levée, analyse normale.")
        elif hits:
            # Quarantine: the deterministic tools cannot be steered by text, so the analysis still runs,
            # but no LLM sees anything from this article and a human must check the result.
            run.quarantine = True
            run.flag_review("injection_prompt_article")
            run.alertes.append("Contenu suspect : motif d'injection de prompt détecté dans l'article. Analyse mise en "
                               "quarantaine : aucun appel au LLM, outils déterministes uniquement ; revue humaine requise.")
            mode = "deterministic"
        if mode == "single":
            await single_agent(toolbox, llm, run, cfg)
            # the single agent runs all tools in one loop: ask afterwards, then redo coherence + fusion
            if await ask_text_category(ask_human, toolbox, run):
                run.llm_synthese = None      # written for the old category
                for n in (["check_coherence"] if run.needs_coherence() else []) + ["fuse_results"]:
                    await exec_tool(toolbox, run, n, None, "orchestrateur")
        else:
            if "classify_text" not in run.res:
                await text_agent(toolbox, llm, run, cfg, mode)
                # ask before the image and fusion agents, so they all work with the right category
                await ask_text_category(ask_human, toolbox, run)
            if article.get("image_path"):
                await image_agent(toolbox, llm, run, cfg, mode)
            else:
                run.alertes.append("Aucune image associée à l'article : analyse d'image ignorée.")
            await fusion_agent(toolbox, llm, run, cfg, mode)
        final = finalize(run, tracer, mode)
        if final is None:
            fused = run.res.get("fuse_results")
            return {"error": "fusion_failed", "message": (fused or {}).get("message", "fuse_results did not run."), "retryable": False}
        ok, errs = validate_final(final)
        repairs = []
        for attempt in range(int(cfg.get("schema_repair_attempts", 2))):
            if ok is not False:
                break
            repairs.append({"tentative": attempt + 1, "erreurs": errs,
                            "outils": await repair_schema(toolbox, run, errs, attempt)})
            # the LLM synthesis was written from the invalid data: keep only the deterministic draft
            final = finalize(run, tracer, mode, use_llm_synthesis=False)
            if final is None:
                return {"error": "fusion_failed", "message": "fuse_results failed during schema repair.", "retryable": False}
            ok, errs = validate_final(final)
        final["meta"]["schema_valide"] = ok
        if repairs:
            final["meta"]["reparations_schema"] = repairs
        if errs:
            final["meta"]["schema_erreurs"] = errs
        final["parcours_decision"] = decision_trail(run, final)     # include the schema repairs, if any
        return final
