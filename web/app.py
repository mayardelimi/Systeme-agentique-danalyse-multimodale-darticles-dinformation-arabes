"""FastAPI web server wrapping the existing MCP multi-agent orchestrator.

Reuses agent.client.Session, agent.agent.analyze_article, and server/server.py
without duplicating any AI logic or exposing API keys to the browser.

Run:
    uvicorn web.app:app --host 127.0.0.1 --port 8000
"""
import asyncio
import os
import re
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import analyze_article  # noqa: E402
from agent.client import McpConnectionError, Session, load_cfg, make_llm  # noqa: E402
from agent.tracing import Tracer  # noqa: E402
from web.history import HistoryStore  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024

_state: dict = {
    "cfg": None,
    "session": None,
    "toolbox": None,
    "lock": None,
    "mcp_error": None,
    "history": None,
}

_ID_RE = re.compile(r"^[0-9a-f]{12}$")


class HumanSession:
    """One analysis that may pause to ask the user a question (human in the loop).

    The analysis runs as a background task. When the agent calls ask_human(), the question is pushed to
    `events` and the agent waits on a future. The HTTP request that is waiting on `events` (the first
    /api/analyze call, then each /answer call) returns the question to the browser; the browser's answer
    resolves the future and the same task continues. No state needs to be saved between requests.
    Unanswered questions fall back to the cautious default after `timeout` seconds."""

    def __init__(self, timeout: float):
        self.id = uuid.uuid4().hex
        self.timeout = timeout
        self.events: asyncio.Queue = asyncio.Queue()
        self.pending: Optional[tuple] = None         
        self.task: Optional[asyncio.Task] = None

    async def ask_human(self, question: dict):
        fut = asyncio.get_running_loop().create_future()
        self.pending = (question, fut)
        await self.events.put({"status": "question", "session_id": self.id, "question": question})
        try:
            return await asyncio.wait_for(fut, self.timeout)
        except asyncio.TimeoutError:
            return None
        finally:
            self.pending = None

    async def next_event(self) -> JSONResponse:
        ev = await self.events.get()
        if ev["status"] == "question":
            return JSONResponse(status_code=202, content=ev)
        _sessions.pop(self.id, None)
        return JSONResponse(status_code=ev.get("http_status", 200), content=ev["result"])


_sessions: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ROOT / ".env")
    cfg = load_cfg()
    _state["cfg"] = cfg
    _state["lock"] = asyncio.Lock()
    _state["history"] = HistoryStore(Path(os.environ.get("WEB_HISTORY_DIR") or ROOT / "data" / "web_history"))
    sess = Session(cfg, Tracer(ROOT / cfg.get("trace_path", "eval/trace.jsonl")))
    try:
        tb = await sess.__aenter__()
        _state["session"] = sess
        _state["toolbox"] = tb
        _state["mcp_error"] = None
    except McpConnectionError as e:
        _state["mcp_error"] = str(e)
    try:
        yield
    finally:
        if _state["session"] is not None:
            await _state["session"].__aexit__(None, None, None)
            _state["session"] = None
            _state["toolbox"] = None
        if _state["history"] is not None:
            _state["history"].close()
            _state["history"] = None


app = FastAPI(
    title="Système agentique d'analyse multimodale d'articles arabes",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health():
    tb = _state.get("toolbox")
    cfg = _state.get("cfg") or load_cfg()
    if tb is None:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "error": _state.get("mcp_error") or "MCP session unavailable"},
        )
    return {
        "status": "ok",
        "model": cfg.get("model"),
        "default_mode": cfg.get("mode", "multi"),
        "mcp_tools": [t["name"] for t in tb.tools],
    }


@app.post("/api/analyze")
async def analyze(
    title: str = Form(""),
    content: str = Form(""),
    source: Optional[str] = Form(None),
    published_date: Optional[str] = Form(None),
    mode: Optional[str] = Form(None),
    interactive: bool = Form(False),
    instruction: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
):
    """`content` may hold an instruction before and/or after the article (one text box): the orchestrator
    separates them and asks the user when unsure. API callers that already separated them send the article in
    `content` and the instruction in `instruction` (then nothing is detected)."""
    title_clean = title.strip()
    content_clean = content.strip()
    has_image = image is not None and bool(image.filename)
    if not content_clean and not has_image:
        raise HTTPException(status_code=400, detail="Fournissez un texte, une image, ou les deux.")
    if content_clean and len(content_clean.split()) < 5:
        raise HTTPException(status_code=400, detail="Le contenu de l'article doit contenir au moins 5 mots.")

    cfg = _state.get("cfg") or load_cfg()
    selected_mode = (mode or cfg.get("mode", "multi")).strip().lower()
    if selected_mode not in ("multi", "single", "deterministic"):
        raise HTTPException(status_code=400, detail=f"Mode invalide: {selected_mode}")

    tb = _state.get("toolbox")
    if tb is None:
        raise HTTPException(status_code=503, detail=_state.get("mcp_error") or "Serveur MCP indisponible.")

    tmp_path: Optional[Path] = None
    data: Optional[bytes] = None
    try:
        if has_image:
            ext = Path(image.filename).suffix.lower()
            if ext not in ALLOWED_EXT:
                raise HTTPException(
                    status_code=400,
                    detail=f"Format d'image non supporté ({ext}). Formats acceptés: {sorted(ALLOWED_EXT)}",
                )
            data = await image.read()
            if len(data) > MAX_IMAGE_BYTES:
                raise HTTPException(status_code=400, detail="L'image dépasse la taille maximale de 15 Mo.")
            if not data:
                raise HTTPException(status_code=400, detail="Le fichier image est vide.")
            fd, tmp_name = tempfile.mkstemp(prefix="mcp_upload_", suffix=ext)
            os.close(fd)
            tmp_path = Path(tmp_name)
            tmp_path.write_bytes(data)

        article = {
            "id": f"web_{uuid.uuid4().hex[:8]}",
            "title": title_clean,
            "text": content_clean,
            "image_path": str(tmp_path.resolve()) if tmp_path else None,
            "source": source.strip() if source and source.strip() else "WebUI",
            "date": published_date.strip() if published_date and published_date.strip() else None,
        }

        hitl = (cfg.get("human_in_the_loop") or {})
        session = HumanSession(float(hitl.get("timeout_s", 300)))
        ask = session.ask_human if interactive and hitl.get("enabled", True) else None
        _sessions[session.id] = session
        session.task = asyncio.create_task(
            _run_analysis(session, tb, cfg, article, selected_mode, ask, content_clean, data, tmp_path, instruction))
        tmp_path = None                      # the task owns the temporary image from now on
        return await session.next_event()
    finally:
        _unlink(tmp_path)


def _unlink(path: Optional[Path]) -> None:
    if path is not None and path.exists():
        try:
            path.unlink()
        except OSError:
            pass


async def _run_analysis(session, tb, cfg, article, mode, ask, text, image_bytes, tmp_path, instruction=None):
    try:
        tracer = Tracer(ROOT / cfg.get("trace_path", "eval/trace.jsonl"))
        llm = make_llm(cfg, tracer) if mode != "deterministic" else None
        async with _state["lock"]:
            tb.tracer = tracer
            result = await analyze_article(tb, llm, cfg, tracer, article=article, mode=mode, ask_human=ask,
                                           instruction=instruction, detect_instruction=instruction is None)
        if "error" in result:
            status = 409 if result["error"] == "input_split_uncertain" else 500
            await session.events.put({"status": "done", "http_status": status, "result": result})
            return
        store: Optional[HistoryStore] = _state.get("history")
        if store is not None:
            try:
                entry = await asyncio.to_thread(store.add, text=text, mode=mode, result=result, image_bytes=image_bytes)
                result = {**result, "history_id": entry["id"]}
            except Exception:  # history is best-effort; never fail the analysis because of it
                pass
        await session.events.put({"status": "done", "result": result})
    except Exception as e:
        await session.events.put({"status": "done", "http_status": 500,
                                  "result": {"error": type(e).__name__, "message": str(e)[:300]}})
    finally:
        _unlink(tmp_path)
        # nobody may come back for the result (tab closed): forget the session later
        asyncio.get_running_loop().call_later(session.timeout + 60, _sessions.pop, session.id, None)


@app.post("/api/analyze/{session_id}/answer")
async def answer(session_id: str, payload: dict = Body(...)):
    session: Optional[HumanSession] = _sessions.get(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session inconnue ou expirée.")
    if session.pending is None:
        raise HTTPException(status_code=409, detail="Aucune question en attente pour cette session.")
    question, fut = session.pending
    if payload.get("question_id") != question.get("id"):
        raise HTTPException(status_code=409, detail="Cette question n'est plus en attente.")
    values = [o["value"] for o in question["options"]]
    if payload.get("answer") not in values:
        raise HTTPException(status_code=400, detail=f"Réponse invalide. Choix possibles : {values}")
    if not fut.done():
        fut.set_result(payload["answer"])
    return await session.next_event()


def _history_store() -> HistoryStore:
    store = _state.get("history")
    if store is None:
        raise HTTPException(status_code=503, detail="Historique indisponible.")
    return store


def _check_id(entry_id: str) -> None:
    if not _ID_RE.match(entry_id):
        raise HTTPException(status_code=404, detail="Analyse introuvable.")


@app.get("/api/history")
async def history_list(limit: int = 200):
    return {"items": _history_store().list(limit=max(1, min(limit, 1000)))}


@app.get("/api/history/{entry_id}")
async def history_get(entry_id: str):
    _check_id(entry_id)
    entry = _history_store().get(entry_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    return entry


@app.get("/api/history/{entry_id}/image")
async def history_image(entry_id: str):
    _check_id(entry_id)
    path = _history_store().image_path(entry_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Image introuvable.")
    return FileResponse(path, media_type="image/jpeg")


@app.delete("/api/history/{entry_id}")
async def history_delete(entry_id: str):
    _check_id(entry_id)
    if not _history_store().delete(entry_id):
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    return {"deleted": entry_id}
