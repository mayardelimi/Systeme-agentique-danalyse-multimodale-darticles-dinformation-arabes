"""Caractéristiques d'image classiques (aucun modèle, aucun LLM)."""
import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # OpenCV optionnel : visages et flou seront alors None
    cv2 = None

_face_cascade = None


def _faces(gray: np.ndarray):
    global _face_cascade
    if cv2 is None:
        return None
    if _face_cascade is None:
        try:
            _face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        except Exception:
            _face_cascade = False
    if _face_cascade is False or _face_cascade.empty():
        _face_cascade = False   # détecteur indisponible : visages = inconnus (None)
        return None
    h, w = gray.shape
    scale = 640 / max(h, w) if max(h, w) > 640 else 1.0
    if scale < 1.0:
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    boxes = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40))
    gh, gw = gray.shape
    return [(bw * bh) / (gw * gh) for (_, _, bw, bh) in boxes]


def features(path) -> dict:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    h, w = rgb.shape[:2]
    arr = rgb.astype(np.float32)

    mx, mn = arr.max(axis=2), arr.min(axis=2)
    mean_sat = float(((mx - mn) / (mx + 1e-6)).mean())

    # fond uni : part de la couleur la plus fréquente (4 bits par canal, image réduite)
    small = np.asarray(Image.fromarray(rgb).resize((64, 64)))
    codes = ((small[..., 0] >> 4).astype(int) << 8) | ((small[..., 1] >> 4).astype(int) << 4) | (small[..., 2] >> 4)
    flat_ratio = float(np.bincount(codes.ravel()).max() / codes.size)

    blur = n_faces = largest_face = None
    if cv2 is not None:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        ratios = _faces(gray)
        if ratios is not None:
            n_faces = len(ratios)
            largest_face = float(max(ratios)) if ratios else 0.0

    return {
        "width": int(w), "height": int(h),
        "mean_saturation": round(mean_sat, 4),
        "flat_ratio": round(flat_ratio, 4),
        "blur": None if blur is None else round(blur, 1),
        "n_faces": n_faces,
        "largest_face_ratio": None if largest_face is None else round(largest_face, 4),
    }
