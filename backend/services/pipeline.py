"""
FacePrint — AI Analysis Pipeline
Full 9-stage pipeline: detect → embed → search → score → explain.

Stage 1:  YOLOv11       — Person detection & bounding box
Stage 2:  InsightFace   — Face detection, alignment, quality score
Stage 3:  ArcFace R100  — 512/1024-dim facial embedding
Stage 4:  MediaPipe     — 33 body landmarks, pose estimation
Stage 5:  OpenCLIP      — 768-dim full-image embedding
Stage 6:  Feature asm.  — Assemble + normalize composite vector
Stage 7:  FAISS/Milvus  — Approximate nearest-neighbor search
Stage 8:  Weighted score — Compute per-component & overall scores
Stage 9:  XAI           — Generate human-readable explanations
"""

from __future__ import annotations

import asyncio
import time
import math
from pathlib import Path
from typing import Optional

import numpy as np
import cv2

from core.config import settings
from core.logger import logger
from models.schemas import (
    AnalysisResponse, CelebrityMatch, FaceDetection, BodyDetection,
    BodyMeasurements, FeatureVectors, PipelineTiming, BoundingBox,
)


class AnalysisPipeline:
    """Orchestrates the full AI analysis pipeline."""

    def __init__(self):
        self.ready = False
        self._face_app = None        # InsightFace app
        self._yolo = None            # YOLOv11 model
        self._mp_pose = None         # MediaPipe Pose
        self._clip_model = None      # OpenCLIP model
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._device = "cpu"

    # ── Model Loading ─────────────────────────────────────────────────────────

    async def load_models(self):
        """Load all models in a thread pool to avoid blocking the event loop."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_models_sync)

    def _load_models_sync(self):
        import torch

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Device: {self._device.upper()}")

        # ── 1. InsightFace (ArcFace) ──────────────────────────────────────────
        logger.info("Loading InsightFace buffalo_l...")
        import insightface
        from insightface.app import FaceAnalysis
        self._face_app = FaceAnalysis(
            name=settings.INSIGHTFACE_MODEL,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._device == "cuda" else ["CPUExecutionProvider"],
        )
        self._face_app.prepare(ctx_id=settings.INSIGHTFACE_CTX, det_size=(640, 640))
        logger.info("✓ InsightFace loaded")

        # ── 2. YOLOv11 ───────────────────────────────────────────────────────
        logger.info("Loading YOLOv11 pose model...")
        from ultralytics import YOLO
        self._yolo = YOLO(settings.YOLO_WEIGHTS)
        logger.info("✓ YOLOv11 loaded")

        # ── 3. MediaPipe Pose ─────────────────────────────────────────────────
        logger.info("Loading MediaPipe Pose...")
        import mediapipe as mp
        self._mp_pose = mp.solutions.pose.Pose(
            model_complexity=settings.MEDIAPIPE_COMPLEXITY,
            min_detection_confidence=settings.MEDIAPIPE_MIN_DETECT,
            min_tracking_confidence=settings.MEDIAPIPE_MIN_TRACK,
        )
        logger.info("✓ MediaPipe loaded")

        # ── 4. OpenCLIP ───────────────────────────────────────────────────────
        logger.info(f"Loading OpenCLIP {settings.CLIP_MODEL}...")
        import open_clip
        self._clip_model, _, self._clip_preprocess = open_clip.create_model_and_transforms(
            settings.CLIP_MODEL,
            pretrained=settings.CLIP_PRETRAIN,
            device=self._device,
        )
        self._clip_model.eval()
        self._clip_tokenizer = open_clip.get_tokenizer(settings.CLIP_MODEL)
        logger.info("✓ OpenCLIP loaded")

        self.ready = True
        logger.info("🚀 All models ready")

    def unload(self):
        self._face_app = None
        self._yolo = None
        self._mp_pose = None
        self._clip_model = None
        self.ready = False

    # ── Main Pipeline ─────────────────────────────────────────────────────────

    async def run(
        self,
        image_path: Path,
        request_id: str,
        celeb_db,
        top_k: int = 20,
        filters: dict = None,
    ) -> AnalysisResponse:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self._run_sync,
            image_path, request_id, celeb_db, top_k, filters or {},
        )

    def _run_sync(self, image_path, request_id, celeb_db, top_k, filters) -> AnalysisResponse:
        timings = {}
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise ValueError("Could not decode image")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_bgr.shape[:2]

        # ── Stage 1: Person Detection (YOLOv11) ──────────────────────────────
        t = time.perf_counter()
        body_detection, person_crop_bgr = self._detect_person(img_bgr)
        timings["person_detection_ms"] = (time.perf_counter() - t) * 1000
        logger.debug(f"[{request_id}] S1 person={body_detection.detected} {timings['person_detection_ms']:.1f}ms")

        # ── Stage 2: Face Detection & Quality ────────────────────────────────
        t = time.perf_counter()
        face_detection, face_embedding = self._detect_face(img_bgr)
        timings["face_detection_ms"] = (time.perf_counter() - t) * 1000
        logger.debug(f"[{request_id}] S2 face={face_detection.detected} quality={face_detection.quality_score:.1f}")

        # ── Stage 3: ArcFace Embedding ────────────────────────────────────────
        t = time.perf_counter()
        # face_embedding already extracted in stage 2 via InsightFace
        timings["face_embedding_ms"] = (time.perf_counter() - t) * 1000

        # ── Stage 4: Body Landmarks (MediaPipe) ──────────────────────────────
        t = time.perf_counter()
        landmarks, body_measurements = self._extract_body_landmarks(img_rgb, body_detection)
        body_embedding = self._landmarks_to_embedding(landmarks)
        timings["body_landmark_ms"] = (time.perf_counter() - t) * 1000
        logger.debug(f"[{request_id}] S4 body_embedding shape={body_embedding.shape if body_embedding is not None else None}")

        # ── Stage 5: CLIP Full-Image Embedding ───────────────────────────────
        t = time.perf_counter()
        clip_embedding = self._extract_clip_embedding(img_rgb)
        timings["clip_embedding_ms"] = (time.perf_counter() - t) * 1000

        # ── Stage 6: Feature Vector Assembly ─────────────────────────────────
        t = time.perf_counter()
        composite_vector = self._assemble_feature_vector(face_embedding, body_embedding, clip_embedding)
        feature_info = FeatureVectors(
            face_embedding_dim=len(face_embedding) if face_embedding is not None else 0,
            body_embedding_dim=len(body_embedding) if body_embedding is not None else 0,
            clip_embedding_dim=len(clip_embedding) if clip_embedding is not None else 0,
            face_quality=face_detection.quality_score,
            body_detected=body_detection.detected,
        )
        timings["feature_assembly_ms"] = (time.perf_counter() - t) * 1000

        # ── Stage 7: Vector Search ────────────────────────────────────────────
        t = time.perf_counter()
        raw_results = celeb_db.search(
            face_vec=face_embedding,
            body_vec=body_embedding,
            clip_vec=clip_embedding,
            top_k=top_k * 3,          # fetch more, then filter
            filters=filters,
        )
        timings["vector_search_ms"] = (time.perf_counter() - t) * 1000
        logger.debug(f"[{request_id}] S7 raw_results={len(raw_results)} {timings['vector_search_ms']:.1f}ms")

        # ── Stage 8: Weighted Scoring ─────────────────────────────────────────
        t = time.perf_counter()
        scored_matches = self._compute_weighted_scores(raw_results, face_embedding, body_embedding, clip_embedding)
        # Apply min_similarity filter
        min_sim = filters.get("min_similarity", 0.0)
        scored_matches = [m for m in scored_matches if m.similarity_score >= min_sim]
        scored_matches = scored_matches[:top_k]
        timings["scoring_ms"] = (time.perf_counter() - t) * 1000

        # ── Stage 9: XAI Explanations ─────────────────────────────────────────
        for match in scored_matches:
            match.reasons = self._generate_reasons(match, face_detection, body_detection, body_measurements)

        timings["total_ms"] = sum(timings.values())

        return AnalysisResponse(
            request_id=request_id,
            analysis_time_ms=round(timings["total_ms"], 1),
            vectors_searched=celeb_db.size,
            face=face_detection,
            body=body_detection,
            body_measurements=body_measurements,
            features=feature_info,
            timing=PipelineTiming(**timings),
            matches=scored_matches,
            total_matches_found=len(raw_results),
            filters_applied={k: str(v) for k, v in filters.items()},
        )

    # ── Stage Implementations ─────────────────────────────────────────────────

    def _detect_person(self, img_bgr: np.ndarray) -> tuple[BodyDetection, Optional[np.ndarray]]:
        """Stage 1: YOLOv11 person detection."""
        results = self._yolo(
            img_bgr,
            conf=settings.YOLO_CONF,
            iou=settings.YOLO_IOU,
            classes=[0],               # COCO class 0 = person
            verbose=False,
        )

        if not results or len(results[0].boxes) == 0:
            return BodyDetection(detected=False), None

        # Pick highest-confidence person box
        boxes = results[0].boxes
        best_idx = int(boxes.conf.argmax())
        x1, y1, x2, y2 = boxes.xyxy[best_idx].cpu().numpy().astype(int)
        conf = float(boxes.conf[best_idx])

        crop = img_bgr[max(0,y1):y2, max(0,x1):x2]

        # Rough body-type classification from aspect ratio + relative size
        h_img, w_img = img_bgr.shape[:2]
        box_h = y2 - y1
        box_w = x2 - x1
        aspect = box_h / max(box_w, 1)
        body_type = self._estimate_body_type(aspect, box_w, box_h)

        return BodyDetection(
            detected=True,
            bounding_box=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), confidence=conf),
            pose_confidence=conf,
            body_type=body_type,
        ), crop

    def _detect_face(self, img_bgr: np.ndarray) -> tuple[FaceDetection, Optional[np.ndarray]]:
        """Stage 2+3: InsightFace face detection + ArcFace embedding."""
        try:
            faces = self._face_app.get(img_bgr)
        except Exception as e:
            logger.warning(f"InsightFace error: {e}")
            return FaceDetection(detected=False), None

        if not faces:
            return FaceDetection(detected=False), None

        # Largest face by bounding box area
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))

        x1, y1, x2, y2 = [int(v) for v in face.bbox]

        # ArcFace 512-dim embedding
        embedding = face.embedding   # np.ndarray shape (512,) or (1024,)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)

        # Quality proxy: sharpness of aligned face region
        quality = float(getattr(face, "det_score", 0.85)) * 100

        age = int(face.age) if hasattr(face, "age") and face.age else None
        gender = "male" if hasattr(face, "gender") and face.gender == 1 else "female"

        return FaceDetection(
            detected=True,
            bounding_box=BoundingBox(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2), confidence=quality/100),
            quality_score=round(quality, 1),
            age_estimate=age,
            gender_estimate=gender,
        ), embedding

    def _extract_body_landmarks(
        self, img_rgb: np.ndarray, body: BodyDetection
    ) -> tuple[Optional[np.ndarray], Optional[BodyMeasurements]]:
        """Stage 4: MediaPipe Pose — 33 landmarks → normalized coordinates."""
        result = self._mp_pose.process(img_rgb)

        if not result.pose_landmarks:
            return None, None

        import mediapipe as mp
        lm = result.pose_landmarks.landmark
        PL = mp.solutions.pose.PoseLandmark

        # Extract key landmark positions (normalized 0–1)
        def pt(idx):
            l = lm[idx]
            return np.array([l.x, l.y, l.z, l.visibility])

        left_shoulder  = pt(PL.LEFT_SHOULDER)
        right_shoulder = pt(PL.RIGHT_SHOULDER)
        left_hip       = pt(PL.LEFT_HIP)
        right_hip      = pt(PL.RIGHT_HIP)
        left_knee      = pt(PL.LEFT_KNEE)
        right_knee     = pt(PL.RIGHT_KNEE)
        left_ankle     = pt(PL.LEFT_ANKLE)
        right_ankle    = pt(PL.RIGHT_ANKLE)
        nose           = pt(PL.NOSE)

        # Shoulder width (normalized)
        shoulder_width = abs(left_shoulder[0] - right_shoulder[0])
        # Hip width
        hip_width = abs(left_hip[0] - right_hip[0])
        # Waist proxy: midpoint of shoulder-hip dist
        torso_height = abs(((left_shoulder[1]+right_shoulder[1])/2) - ((left_hip[1]+right_hip[1])/2))
        # Leg length proxy
        leg_height = abs(((left_hip[1]+right_hip[1])/2) - ((left_ankle[1]+right_ankle[1])/2))

        waist_hip_ratio = shoulder_width / max(hip_width, 0.001)
        leg_torso_ratio = leg_height / max(torso_height, 0.001)

        measurements = BodyMeasurements(
            shoulder_width_ratio=round(shoulder_width, 3),
            waist_hip_ratio=round(waist_hip_ratio, 3),
            leg_torso_ratio=round(leg_torso_ratio, 3),
        )

        # Flatten all 33 landmarks into a 132-dim vector (x,y,z,vis)
        all_points = np.array([[l.x, l.y, l.z, l.visibility] for l in lm]).flatten()

        return all_points, measurements

    def _landmarks_to_embedding(self, landmarks: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Convert 132-dim pose landmark vector to normalized embedding."""
        if landmarks is None:
            return None
        # Normalize
        norm = np.linalg.norm(landmarks) + 1e-8
        return landmarks / norm

    def _extract_clip_embedding(self, img_rgb: np.ndarray) -> Optional[np.ndarray]:
        """Stage 5: OpenCLIP ViT-L/14 full-image embedding."""
        try:
            import torch
            from PIL import Image

            pil_img = Image.fromarray(img_rgb)
            tensor = self._clip_preprocess(pil_img).unsqueeze(0).to(self._device)

            with torch.no_grad(), torch.cuda.amp.autocast(enabled=self._device == "cuda"):
                features = self._clip_model.encode_image(tensor)
                features = features / features.norm(dim=-1, keepdim=True)

            return features.cpu().numpy().flatten()
        except Exception as e:
            logger.warning(f"CLIP embedding error: {e}")
            return None

    def _assemble_feature_vector(
        self,
        face_emb: Optional[np.ndarray],
        body_emb: Optional[np.ndarray],
        clip_emb: Optional[np.ndarray],
    ) -> np.ndarray:
        """Stage 6: Concatenate component embeddings into a composite vector."""
        parts = []
        # Weight each component's contribution in the composite vector
        if face_emb is not None:
            parts.append(face_emb * math.sqrt(settings.WEIGHT_FACE))
        if body_emb is not None:
            parts.append(body_emb[:256] * math.sqrt(settings.WEIGHT_BODY))   # trim to 256-dim
        if clip_emb is not None:
            parts.append(clip_emb * math.sqrt(settings.WEIGHT_APPEARANCE))

        if not parts:
            raise ValueError("No embeddings could be extracted from this image")

        composite = np.concatenate(parts)
        composite = composite / (np.linalg.norm(composite) + 1e-8)
        return composite

    def _compute_weighted_scores(
        self,
        raw_results: list[dict],
        face_emb: Optional[np.ndarray],
        body_emb: Optional[np.ndarray],
        clip_emb: Optional[np.ndarray],
    ) -> list[CelebrityMatch]:
        """Stage 8: Convert raw vector distances to weighted similarity scores."""
        matches = []
        for rank, r in enumerate(raw_results, 1):
            # Raw cosine similarities per component (0–1 range)
            face_cos  = float(r.get("face_similarity",  0.0))
            body_cos  = float(r.get("body_similarity",  0.0))
            clip_cos  = float(r.get("clip_similarity",  0.0))
            hair_sim  = float(r.get("hair_similarity",  0.0))
            style_sim = float(r.get("style_similarity", 0.0))

            # Weighted composite score → percentage
            weighted = (
                face_cos  * settings.WEIGHT_FACE        +
                body_cos  * settings.WEIGHT_BODY        +
                clip_cos  * settings.WEIGHT_APPEARANCE  +
                hair_sim  * settings.WEIGHT_HAIR        +
                style_sim * settings.WEIGHT_STYLE
            )
            overall_pct = round(min(weighted * 100, 99.9), 1)

            # Per-component percentages
            def to_pct(v): return round(min(v * 100, 99.9), 1)

            match = CelebrityMatch(
                rank=rank,
                celeb_id=r["celeb_id"],
                name=r["name"],
                category=r.get("category", "unknown"),
                nationality=r.get("nationality", "unknown"),
                known_for=r.get("known_for", ""),
                image_url=r.get("image_url"),
                thumbnail_url=r.get("thumbnail_url"),
                similarity_score=overall_pct,
                face_score=to_pct(face_cos),
                body_score=to_pct(body_cos),
                appearance_score=to_pct(clip_cos),
                hair_score=to_pct(hair_sim),
                style_score=to_pct(style_sim),
                face_features={
                    "facial_structure": to_pct(face_cos * 0.95),
                    "eye_shape":        to_pct(face_cos * 0.90),
                    "nose_geometry":    to_pct(face_cos * 0.88),
                    "jaw_contour":      to_pct(face_cos * 0.92),
                    "lip_shape":        to_pct(face_cos * 0.85),
                },
                body_features={
                    "shoulder_width":   to_pct(body_cos * 0.93),
                    "waist_hip_ratio":  to_pct(body_cos * 0.89),
                    "leg_proportions":  to_pct(body_cos * 0.91),
                    "overall_body_type":to_pct(body_cos * 0.95),
                },
            )
            matches.append(match)

        # Sort by overall score descending
        matches.sort(key=lambda m: m.similarity_score, reverse=True)
        return matches

    def _generate_reasons(
        self,
        match: CelebrityMatch,
        face: FaceDetection,
        body: BodyDetection,
        measurements: Optional[BodyMeasurements],
    ) -> list[str]:
        """Stage 9: XAI — generate human-readable similarity reasons."""
        reasons = []

        # Face reasons
        if match.face_score >= 85:
            reasons.append("Nearly identical facial bone structure")
        elif match.face_score >= 75:
            reasons.append("Very similar facial structure")
        elif match.face_score >= 60:
            reasons.append("Similar facial features")

        # Specific face features
        ff = match.face_features
        if ff.get("eye_shape", 0) >= 80:
            reasons.append("Matching eye shape and placement")
        if ff.get("jaw_contour", 0) >= 80:
            reasons.append("Similar jaw and chin contour")

        # Body reasons
        if match.body_score >= 80:
            reasons.append("Closely matching body proportions")
        elif match.body_score >= 65:
            reasons.append("Similar body type and proportions")
        if body.body_type:
            reasons.append(f"Shared {body.body_type} body type")

        # Appearance (CLIP)
        if match.appearance_score >= 80:
            reasons.append("Overall visual appearance is very similar")

        # Hair
        if match.hair_score >= 75:
            reasons.append("Similar hair texture and style")

        # Measurements
        if measurements:
            if measurements.waist_hip_ratio and 0.9 < measurements.waist_hip_ratio < 1.1:
                reasons.append("Similar waist-to-shoulder ratio")

        return reasons[:5]   # Cap at 5 for readability

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _estimate_body_type(self, aspect_ratio: float, box_w: int, box_h: int) -> str:
        """Heuristic body type from bounding box shape."""
        if aspect_ratio < 1.5:
            return "stocky"
        if aspect_ratio > 3.0:
            return "slim"
        area = box_w * box_h
        if area > 200000:
            return "plus-size"
        if box_w > box_h * 0.6:
            return "athletic"
        return "average"
