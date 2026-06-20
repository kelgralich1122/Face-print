"""
FacePrint — Image Utilities
Validation, temp storage, and cleanup helpers.
"""

import os
import uuid
import time
from pathlib import Path

import numpy as np

from core.config import settings
from core.logger import logger


def validate_image(image_bytes: bytes, content_type: str | None) -> None:
    """Validate image size and MIME type. Raises ValueError on failure."""

    # Size check
    max_bytes = settings.MAX_IMAGE_SIZE_MB * 1024 * 1024
    if len(image_bytes) > max_bytes:
        raise ValueError(f"Image too large: {len(image_bytes)//1024//1024}MB (max {settings.MAX_IMAGE_SIZE_MB}MB)")

    if len(image_bytes) < 1024:
        raise ValueError("Image file is too small or corrupt")

    # MIME type check
    allowed = settings.ALLOWED_MIME_TYPES
    if content_type and content_type not in allowed:
        raise ValueError(f"Unsupported image type: {content_type}. Allowed: {allowed}")

    # Magic bytes check (independent of content_type header)
    magic = image_bytes[:12]
    valid_magic = (
        magic[:3] == b"\xff\xd8\xff"          or   # JPEG
        magic[:8] == b"\x89PNG\r\n\x1a\n"     or   # PNG
        magic[:4] in (b"RIFF", b"WEBP")       or   # WEBP
        magic[:6] in (b"GIF87a", b"GIF89a")        # GIF
    )
    if not valid_magic:
        raise ValueError("File does not appear to be a valid image")


def save_temp_image(image_bytes: bytes, request_id: str) -> Path:
    """Save raw image bytes to a temp file. Returns the path."""
    settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)

    # Determine extension from magic bytes
    magic = image_bytes[:4]
    if magic[:3] == b"\xff\xd8\xff":
        ext = ".jpg"
    elif magic[:4] == b"\x89PNG":
        ext = ".png"
    elif b"WEBP" in image_bytes[:12]:
        ext = ".webp"
    else:
        ext = ".jpg"

    path = settings.TEMP_DIR / f"upload_{request_id}_{int(time.time())}{ext}"
    path.write_bytes(image_bytes)
    logger.debug(f"Saved temp image: {path} ({len(image_bytes)//1024}KB)")
    return path


def cleanup_temp(path: Path) -> None:
    """Delete temp file after analysis is complete."""
    try:
        if path.exists():
            path.unlink()
            logger.debug(f"Cleaned up: {path}")
    except Exception as e:
        logger.warning(f"Failed to clean up {path}: {e}")


def cleanup_old_temps(max_age_seconds: int = 3600) -> int:
    """Sweep temp directory and remove files older than max_age_seconds."""
    removed = 0
    now = time.time()
    for f in settings.TEMP_DIR.glob("upload_*"):
        if now - f.stat().st_mtime > max_age_seconds:
            f.unlink(missing_ok=True)
            removed += 1
    if removed:
        logger.info(f"Swept {removed} old temp files")
    return removed


def resize_for_model(img_bgr: np.ndarray, max_size: int = 1920) -> np.ndarray:
    """Downscale image if it exceeds max_size on either dimension, preserving aspect ratio."""
    import cv2
    h, w = img_bgr.shape[:2]
    if max(h, w) <= max_size:
        return img_bgr
    scale = max_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def enhance_image(img_bgr: np.ndarray) -> np.ndarray:
    """Light preprocessing: denoise + CLAHE contrast enhancement."""
    import cv2
    # Denoise
    denoised = cv2.fastNlMeansDenoisingColored(img_bgr, None, 6, 6, 7, 21)
    # CLAHE on L channel only
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
