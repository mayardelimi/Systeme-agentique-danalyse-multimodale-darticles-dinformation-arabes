"""Validation d'un chemin d'image : anti path-traversal, taille, lisibilité."""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = (ROOT / "data").resolve()
MAX_BYTES = 15 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 50_000_000  # protège des bombes de décompression


class ImageError(Exception):
    def __init__(self, code: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable


def resolve_image(image_path) -> Path:
    if not isinstance(image_path, str) or not image_path.strip():
        raise ImageError("image_not_found", "image_path is empty.")
    p = Path(image_path.strip()).expanduser()
    if not p.is_absolute():
        # relatif : d'abord à la racine du projet (data/test_images/x.jpg), puis à data/
        p = next((c for c in (ROOT / p, DATA_DIR / p) if c.is_file()), ROOT / p)
    p = p.resolve()
    if not p.is_relative_to(DATA_DIR):
        raise ImageError("path_not_allowed", "image_path must be inside the data/ folder.")
    if not p.is_file():
        raise ImageError("image_not_found", f"No file at '{image_path}'.")
    if p.stat().st_size > MAX_BYTES:
        raise ImageError("image_too_large", "image file is larger than 15 MB.")
    try:
        with Image.open(p) as im:
            im.verify()
    except Exception:
        raise ImageError("image_unreadable", "file is not a readable image.")
    return p
