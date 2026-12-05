"""Server-side history of web UI analyses (SQLite + image thumbnails).

Each successful /api/analyze call is stored with its input text, mode, the
full agent result and a downscaled copy of the uploaded image, so the
history survives page reloads, browser changes and server restarts.

Location: $WEB_HISTORY_DIR, defaulting to <repo>/data/web_history/.
"""
import io
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PIL import Image

THUMB_MAX_SIDE = 768

_SCHEMA = """
CREATE TABLE IF NOT EXISTS analyses (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    mode        TEXT NOT NULL,
    text        TEXT NOT NULL,
    has_image   INTEGER NOT NULL,
    categorie   TEXT,
    coherence   TEXT,
    result      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
"""


class HistoryStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self.img_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.root / "history.db", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _image_path(self, entry_id: str) -> Path:
        return self.img_dir / f"{entry_id}.jpg"

    def add(self, *, text: str, mode: str, result: dict, image_bytes: Optional[bytes] = None) -> dict:
        entry_id = uuid.uuid4().hex[:12]
        has_image = False
        if image_bytes:
            try:
                with Image.open(io.BytesIO(image_bytes)) as im:
                    im = im.convert("RGB")
                    im.thumbnail((THUMB_MAX_SIDE, THUMB_MAX_SIDE))
                    im.save(self._image_path(entry_id), "JPEG", quality=85)
                has_image = True
            except Exception:  # unreadable image: keep the entry without it
                has_image = False

        ct = result.get("categorie_texte") or {}
        ai = result.get("analyse_image") or {}
        categorie = ct.get("categorie") or ai.get("categorie_visuelle")
        coherence = (result.get("coherence") or {}).get("statut")
        created = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            self._db.execute(
                "INSERT INTO analyses (id, created_at, mode, text, has_image, categorie, coherence, result)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (entry_id, created, mode, text, int(has_image), categorie, coherence,
                 json.dumps(result, ensure_ascii=False)),
            )
            self._db.commit()
        return self._summary_dict(entry_id, created, mode, text, has_image, categorie, coherence)

    @staticmethod
    def _summary_dict(entry_id, created, mode, text, has_image, categorie, coherence) -> dict:
        return {
            "id": entry_id,
            "created_at": created,
            "mode": mode,
            "title": (text[:80] if text else ""),
            "has_image": bool(has_image),
            "categorie": categorie,
            "coherence": coherence,
        }

    def list(self, limit: int = 200) -> list:
        with self._lock:
            rows = self._db.execute(
                "SELECT id, created_at, mode, text, has_image, categorie, coherence"
                " FROM analyses ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._summary_dict(r["id"], r["created_at"], r["mode"], r["text"], r["has_image"],
                                   r["categorie"], r["coherence"]) for r in rows]

    def get(self, entry_id: str) -> Optional[dict]:
        with self._lock:
            r = self._db.execute("SELECT * FROM analyses WHERE id = ?", (entry_id,)).fetchone()
        if r is None:
            return None
        d = self._summary_dict(r["id"], r["created_at"], r["mode"], r["text"], r["has_image"],
                               r["categorie"], r["coherence"])
        d["text"] = r["text"]
        d["result"] = json.loads(r["result"])
        return d

    def image_path(self, entry_id: str) -> Optional[Path]:
        p = self._image_path(entry_id)
        return p if p.is_file() else None

    def delete(self, entry_id: str) -> bool:
        with self._lock:
            cur = self._db.execute("DELETE FROM analyses WHERE id = ?", (entry_id,))
            self._db.commit()
        self._image_path(entry_id).unlink(missing_ok=True)
        return cur.rowcount > 0
