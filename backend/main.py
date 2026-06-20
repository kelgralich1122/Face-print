"""
FacePrint — Celebrity Lookalike Discovery Engine
FastAPI Backend — Production AI Pipeline
"""

import time
import uuid
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from core.config import settings
from core.logger import logger
from services.pipeline import AnalysisPipeline
from services.celebrity_db import CelebrityDatabase
from models.schemas import AnalysisResponse, HealthResponse, CelebrityProfile
from utils.image import validate_image, save_temp_image, cleanup_temp

# ── Global singletons ────────────────────────────────────────────────────────
pipeline: AnalysisPipeline | None = None
celeb_db: CelebrityDatabase | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load models once. Shutdown: release GPU memory."""
    global pipeline, celeb_db

    logger.info("⚡ FacePrint starting up — loading AI models...")
    t0 = time.time()

    pipeline = AnalysisPipeline()
    await pipeline.load_models()

    celeb_db = CelebrityDatabase(settings.VECTOR_INDEX_PATH, settings.CELEB_METADATA_PATH)
    await celeb_db.load()

    logger.info(f"✅ All models loaded in {time.time()-t0:.2f}s — {celeb_db.size:,} celebrities indexed")
    yield

    logger.info("🔴 Shutting down — releasing resources...")
    if pipeline:
        pipeline.unload()


# ── App ──────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FacePrint API",
    description="Celebrity & Lookalike Discovery Engine — AI Pipeline",
    version="2.4.1",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ───────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    return HealthResponse(
        status="ok",
        models_loaded=pipeline is not None and pipeline.ready,
        celebrities_indexed=celeb_db.size if celeb_db else 0,
        version="2.4.1",
    )


# ── Core Analysis Endpoint ───────────────────────────────────────────────────
@app.post("/api/analyze", response_model=AnalysisResponse, tags=["Analysis"])
async def analyze(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    top_k: int = Query(default=20, ge=1, le=100, description="Number of matches to return"),
    gender_filter: str = Query(default="all", description="all | male | female | non-binary"),
    category_filter: str = Query(default="all", description="all | actor | athlete | model | musician | influencer"),
    region_filter: str = Query(default="global", description="global | north_america | europe | asia | africa | latin_america"),
    min_similarity: float = Query(default=0.0, ge=0.0, le=100.0),
):
    if not pipeline or not pipeline.ready:
        raise HTTPException(503, "AI pipeline not ready — models still loading")
    if not celeb_db or not celeb_db.loaded:
        raise HTTPException(503, "Celebrity database not ready")

    # Validate & save upload
    image_bytes = await file.read()
    validate_image(image_bytes, file.content_type)

    request_id = str(uuid.uuid4())[:8]
    temp_path = save_temp_image(image_bytes, request_id)
    background_tasks.add_task(cleanup_temp, temp_path)

    logger.info(f"[{request_id}] Analyzing {file.filename} ({len(image_bytes)//1024}KB) top_k={top_k}")

    try:
        result = await pipeline.run(
            image_path=temp_path,
            request_id=request_id,
            celeb_db=celeb_db,
            top_k=top_k,
            filters={
                "gender": gender_filter,
                "category": category_filter,
                "region": region_filter,
                "min_similarity": min_similarity,
            },
        )
    except Exception as e:
        logger.error(f"[{request_id}] Pipeline error: {e}", exc_info=True)
        raise HTTPException(500, f"Analysis failed: {str(e)}")

    logger.info(f"[{request_id}] Done — top match: {result.matches[0].name} ({result.matches[0].similarity_score:.1f}%) in {result.analysis_time_ms}ms")
    return result


# ── Celebrity Profile ─────────────────────────────────────────────────────────
@app.get("/api/celebrity/{celeb_id}", response_model=CelebrityProfile, tags=["Celebrities"])
async def get_celebrity(celeb_id: str):
    if not celeb_db:
        raise HTTPException(503, "Database not ready")
    profile = celeb_db.get_profile(celeb_id)
    if not profile:
        raise HTTPException(404, f"Celebrity {celeb_id!r} not found")
    return profile


# ── Search ────────────────────────────────────────────────────────────────────
@app.get("/api/celebrities/search", tags=["Celebrities"])
async def search_celebrities(
    q: str = Query(..., min_length=1),
    limit: int = Query(default=10, ge=1, le=50),
):
    if not celeb_db:
        raise HTTPException(503, "Database not ready")
    results = celeb_db.search_by_name(q, limit=limit)
    return {"query": q, "results": results, "count": len(results)}


# ── Index Stats ───────────────────────────────────────────────────────────────
@app.get("/api/stats", tags=["System"])
async def stats():
    if not celeb_db:
        raise HTTPException(503, "Database not ready")
    return {
        "total_celebrities": celeb_db.size,
        "categories": celeb_db.category_counts(),
        "regions": celeb_db.region_counts(),
        "index_type": settings.VECTOR_BACKEND,
        "embedding_dim": settings.EMBEDDING_DIM,
        "models": {
            "face": "InsightFace buffalo_l (ArcFace R100)",
            "body": "MediaPipe Pose (33 landmarks)",
            "clip": "OpenCLIP ViT-L/14 (LAION-2B)",
            "detector": "YOLOv11n-pose",
        },
    }
