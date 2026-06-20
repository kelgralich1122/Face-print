"""
FacePrint — Configuration
All settings read from environment variables with sane defaults.
"""

from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── Paths ────────────────────────────────────────────────────────────────
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    TEMP_DIR: Path = BASE_DIR / "tmp"
    VECTOR_INDEX_PATH: Path = BASE_DIR / "data" / "celebrity_index.faiss"
    CELEB_METADATA_PATH: Path = BASE_DIR / "data" / "celebrities.json"

    # ── Server ───────────────────────────────────────────────────────────────
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ALLOWED_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:3001", "*"]

    # ── AI Models ────────────────────────────────────────────────────────────
    # InsightFace model pack: buffalo_l (most accurate) | buffalo_s (faster)
    INSIGHTFACE_MODEL: str = "buffalo_l"
    INSIGHTFACE_CTX: int = 0          # GPU device ID; -1 = CPU

    # OpenCLIP: ViT-L/14 (best quality) | ViT-B/32 (faster)
    CLIP_MODEL: str = "ViT-L-14"
    CLIP_PRETRAIN: str = "laion2b_s32b_b82k"

    # YOLOv11 weights (auto-downloaded on first run)
    YOLO_WEIGHTS: str = "yolo11n-pose.pt"
    YOLO_CONF: float = 0.35           # Person detection confidence threshold
    YOLO_IOU: float = 0.45

    # MediaPipe Pose
    MEDIAPIPE_COMPLEXITY: Literal[0, 1, 2] = 1   # 0=fast, 1=balanced, 2=accurate
    MEDIAPIPE_MIN_DETECT: float = 0.5
    MEDIAPIPE_MIN_TRACK: float = 0.5

    # ── Vector Search ─────────────────────────────────────────────────────────
    # FAISS or milvus
    VECTOR_BACKEND: Literal["faiss", "milvus"] = "faiss"
    EMBEDDING_DIM: int = 1024         # ArcFace R100 output dim (512 for buffalo_s)

    # FAISS index type: Flat (exact, slow) | IVFFlat (ANN, fast) | HNSW (best ANN)
    FAISS_INDEX_TYPE: Literal["Flat", "IVFFlat", "HNSW"] = "HNSW"
    FAISS_HNSW_M: int = 32            # HNSW connections per node
    FAISS_NPROBE: int = 64            # IVFFlat search probes

    # Milvus (only used when VECTOR_BACKEND=milvus)
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION: str = "celebrities"

    # ── Similarity Weights ───────────────────────────────────────────────────
    WEIGHT_FACE: float = 0.50
    WEIGHT_BODY: float = 0.25
    WEIGHT_APPEARANCE: float = 0.15
    WEIGHT_HAIR: float = 0.05
    WEIGHT_STYLE: float = 0.05

    # ── Upload Limits ─────────────────────────────────────────────────────────
    MAX_IMAGE_SIZE_MB: int = 10
    ALLOWED_MIME_TYPES: list[str] = ["image/jpeg", "image/png", "image/webp", "image/gif"]

    # ── Database (PostgreSQL) ─────────────────────────────────────────────────
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/faceprint"

    # ── Redis Cache ───────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_TTL_SECONDS: int = 3600

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = 30

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()

# Ensure directories exist
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
settings.TEMP_DIR.mkdir(parents=True, exist_ok=True)
