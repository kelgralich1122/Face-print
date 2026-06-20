"""
FacePrint — Pydantic Schemas
Request/response models for all API endpoints.
"""

from __future__ import annotations
from typing import Optional
from pydantic import BaseModel, Field


# ── Detection Results ─────────────────────────────────────────────────────────

class BoundingBox(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float


class FaceDetection(BaseModel):
    detected: bool
    bounding_box: Optional[BoundingBox] = None
    quality_score: float = Field(0.0, ge=0.0, le=100.0, description="InsightFace quality estimate")
    age_estimate: Optional[int] = None
    gender_estimate: Optional[str] = None    # "male" | "female"


class BodyDetection(BaseModel):
    detected: bool
    bounding_box: Optional[BoundingBox] = None
    pose_confidence: float = 0.0
    body_type: Optional[str] = None          # slim | athletic | curvy | muscular | plus-size
    height_estimate_cm: Optional[float] = None


class BodyMeasurements(BaseModel):
    shoulder_width_ratio: Optional[float] = None
    waist_hip_ratio: Optional[float] = None
    leg_torso_ratio: Optional[float] = None
    arm_span_ratio: Optional[float] = None
    posture: Optional[str] = None            # upright | slouched | tilted


# ── Feature Vectors ───────────────────────────────────────────────────────────

class FeatureVectors(BaseModel):
    face_embedding_dim: int
    body_embedding_dim: int
    clip_embedding_dim: int
    face_quality: float
    body_detected: bool


# ── Match Result ──────────────────────────────────────────────────────────────

class CelebrityMatch(BaseModel):
    rank: int
    celeb_id: str
    name: str
    category: str                            # actor | athlete | model | musician | influencer
    nationality: str
    known_for: str
    image_url: Optional[str] = None
    thumbnail_url: Optional[str] = None

    # Overall weighted score
    similarity_score: float = Field(..., ge=0.0, le=100.0)

    # Per-component scores
    face_score: float = Field(..., ge=0.0, le=100.0)
    body_score: float = Field(..., ge=0.0, le=100.0)
    appearance_score: float = Field(..., ge=0.0, le=100.0)
    hair_score: float = Field(..., ge=0.0, le=100.0)
    style_score: float = Field(..., ge=0.0, le=100.0)

    # Feature-level explanation
    face_features: dict[str, float] = Field(default_factory=dict)
    body_features: dict[str, float] = Field(default_factory=dict)

    # Human-readable reasons
    reasons: list[str] = Field(default_factory=list)


# ── Pipeline Timing ───────────────────────────────────────────────────────────

class PipelineTiming(BaseModel):
    person_detection_ms: float
    face_detection_ms: float
    face_embedding_ms: float
    body_landmark_ms: float
    clip_embedding_ms: float
    feature_assembly_ms: float
    vector_search_ms: float
    scoring_ms: float
    total_ms: float


# ── Main Response ─────────────────────────────────────────────────────────────

class AnalysisResponse(BaseModel):
    request_id: str
    analysis_time_ms: float
    vectors_searched: int

    # Input analysis
    face: FaceDetection
    body: BodyDetection
    body_measurements: Optional[BodyMeasurements] = None
    features: FeatureVectors
    timing: PipelineTiming

    # Matches
    matches: list[CelebrityMatch]
    total_matches_found: int

    # Applied filters
    filters_applied: dict[str, str] = Field(default_factory=dict)


# ── Celebrity Profile ──────────────────────────────────────────────────────────

class CelebrityProfile(BaseModel):
    celeb_id: str
    name: str
    category: str
    nationality: str
    gender: str
    birth_year: Optional[int] = None
    known_for: str
    tags: list[str] = Field(default_factory=list)
    image_count: int = 0
    indexed: bool = True


# ── Health ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    celebrities_indexed: int
    version: str
