"""FastAPI web server wrapping the existing MCP multi-agent orchestrator.

Reuses agent.client.Session, agent.agent.analyze_article, and server/server.py
without duplicating any AI logic or exposing API keys to the browser.

Run:
    uvicorn web.app:app --host 127.0.0.1 --port 8000
"""
import asyncio
import os
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.agent import analyze_article  # noqa: E402
from agent.client import McpConnectionError, Session, load_cfg, make_llm  # noqa: E402
from agent.tracing import Tracer  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024

_state: dict = {
    "cfg": None,
    "session": None,
    "toolbox": None,
    "lock": None,
    "mcp_error": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_dotenv(ROOT / ".env")
    cfg = load_cfg()
    _state["cfg"] = cfg
    _state["lock"] = asyncio.Lock()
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
    title: str = Form(...),
    content: str = Form(...),
    source: Optional[str] = Form(None),
    published_date: Optional[str] = Form(None),
    mode: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
):
    title_clean = title.strip()
    content_clean = content.strip()
    if not title_clean:
        raise HTTPException(status_code=400, detail="Le titre de l'article est obligatoire.")
    if not content_clean or len(content_clean.split()) < 5:
        raise HTTPException(status_code=400, detail="Le contenu de l'article doit contenir au moins 5 mots.")

    cfg = _state.get("cfg") or load_cfg()
    selected_mode = (mode or cfg.get("mode", "multi")).strip().lower()
    if selected_mode not in ("multi", "single", "deterministic"):
        raise HTTPException(status_code=400, detail=f"Mode invalide: {selected_mode}")

    tb = _state.get("toolbox")
    if tb is None:
        raise HTTPException(status_code=503, detail=_state.get("mcp_error") or "Serveur MCP indisponible.")

    tmp_path: Optional[Path] = None
    try:
        if image is not None and image.filename:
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

        tracer = Tracer(ROOT / cfg.get("trace_path", "eval/trace.jsonl"))
        llm = make_llm(cfg, tracer) if selected_mode != "deterministic" else None

        async with _state["lock"]:
            tb.tracer = tracer
            result = await analyze_article(tb, llm, cfg, tracer, article=article, mode=selected_mode)

        if "error" in result:
            return JSONResponse(status_code=500, content=result)
        return JSONResponse(status_code=200, content=result)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
