"""
FacePrint — Celebrity Lookalike Discovery Engine
FastAPI Backend — Main Application
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import logging
import os

from app.api.routes import router
from app.core.config import settings
from app.core.pipeline import pipeline_manager

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, release on shutdown."""
    logger.info("🚀 FacePrint starting — loading AI models...")
    await pipeline_manager.load_models()
    logger.info("✅ All models loaded. Ready.")
    yield
    logger.info("🛑 Shutting down — releasing resources...")
    await pipeline_manager.unload_models()


app = FastAPI(
    title="FacePrint API",
    description="Celebrity Lookalike Discovery Engine — 9-stage AI pipeline",
    version="2.4.1",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")

# Serve uploaded images if local storage is used
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=settings.UPLOAD_DIR), name="uploads")


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": pipeline_manager.models_ready,
        "version": "2.4.1",
    }
