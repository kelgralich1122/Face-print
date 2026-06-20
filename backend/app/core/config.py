"""
FacePrint — Configuration
"""
from pydantic_settings import BaseSettings
from typing import List
import os


class Settings(BaseSettings):
    # Server
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    WORKERS: int = 1  # Set >1 for production (models are loaded per worker)

    # CORS — add your frontend URL here
    CORS_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:3000",
    ]

    # Storage
    UPLOAD_DIR: str = "uploads"
    MAX_IMAGE_SIZE_MB: int = 10

    # Vector database
    # Options: "faiss" (local) | "milvus" (production cluster)
    VECTOR_DB: str = "faiss"
    FAISS_INDEX_PATH: str = "data/celebrity_index.faiss"
    FAISS_METADATA_PATH: str = "data/celebrity_metadata.json"

    # Milvus (if VECTOR_DB = "milvus")
    MILVUS_HOST: str = "localhost"
    MILVUS_PORT: int = 19530
    MILVUS_COLLECTION: str = "celebrities"

    # PostgreSQL
    DATABASE_URL: str = "postgresql+asyncpg://faceprint:faceprint@localhost:5432/faceprint"

    # Redis cache
    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL_SECONDS: int = 3600

    # AI Models
    # InsightFace model — "buffalo_l" (best) | "buffalo_m" (faster)
    INSIGHTFACE_MODEL: str = "buffalo_l"

    # OpenCLIP model
    CLIP_MODEL: str = "ViT-L-14"
    CLIP_PRETRAINED: str = "laion2b_s32b_b82k"

    # YOLO person detection model path (auto-downloaded if missing)
    YOLO_MODEL: str = "yolov8n.pt"  # or yolo11n.pt if using Ultralytics v8.3+

    # Similarity weights (must sum to 1.0)
    WEIGHT_FACE: float = 0.50
    WEIGHT_BODY: float = 0.25
    WEIGHT_APPEARANCE: float = 0.15
    WEIGHT_HAIR: float = 0.05
    WEIGHT_STYLE: float = 0.05

    # Result limits
    TOP_K_RESULTS: int = 100
    DEFAULT_RESULTS: int = 20

    # GPU
    USE_GPU: bool = True  # Set False to force CPU

    class Config:
        env_file = ".env"
        case_sensitive = True


settings = Settings()
