"""
FacePrint — AI Pipeline Manager

Orchestrates the 9-stage analysis pipeline:
  1. Image validation & preprocessing
  2. Person detection (YOLOv8)
  3. Face detection & alignment (InsightFace)
  4. Facial embedding extraction (ArcFace)
  5. Body landmark extraction (MediaPipe Pose)
  6. Body feature vector computation
  7. Full-image embedding (OpenCLIP)
  8. Composite feature vector assembly
  9. FAISS vector search & weighted scoring
"""

import asyncio
import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)


class PipelineManager:
    """Singleton that owns all loaded AI models."""

    def __init__(self):
        self.models_ready = False
        self._face_app = None       # InsightFace FaceAnalysis
        self._yolo = None           # Ultralytics YOLO
        self._pose = None           # MediaPipe Pose
        self._clip_model = None     # OpenCLIP model
        self._clip_preprocess = None
        self._clip_tokenizer = None
        self._vector_db = None      # FAISS or Milvus wrapper
        self._device = "cpu"

    # ──────────────────────────────────────────────
    # Startup / shutdown
    # ──────────────────────────────────────────────

    async def load_models(self):
        """Load all models in a thread pool (they are CPU/GPU bound)."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_models_sync)

    def _load_models_sync(self):
        import torch

        self._device = "cuda" if (settings.USE_GPU and torch.cuda.is_available()) else "cpu"
        logger.info(f"Device: {self._device.upper()}")

        self._load_yolo()
        self._load_insightface()
        self._load_mediapipe()
        self._load_clip()
        self._load_vector_db()

        self.models_ready = True
        logger.info("All models loaded ✓")

    def _load_yolo(self):
        from ultralytics import YOLO
        logger.info("Loading YOLOv8 person detector…")
        self._yolo = YOLO(settings.YOLO_MODEL)
        logger.info("YOLOv8 ✓")

    def _load_insightface(self):
        import insightface
        from insightface.app import FaceAnalysis
        logger.info(f"Loading InsightFace ({settings.INSIGHTFACE_MODEL})…")
        ctx_id = 0 if self._device == "cuda" else -1
        self._face_app = FaceAnalysis(
            name=settings.INSIGHTFACE_MODEL,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._device == "cuda"
            else ["CPUExecutionProvider"],
        )
        self._face_app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        logger.info("InsightFace (ArcFace) ✓")

    def _load_mediapipe(self):
        import mediapipe as mp
        logger.info("Loading MediaPipe Pose…")
        self._pose = mp.solutions.pose.Pose(
            static_image_mode=True,
            model_complexity=2,  # 0=lite, 1=full, 2=heavy
            enable_segmentation=True,
            min_detection_confidence=0.5,
        )
        logger.info("MediaPipe Pose ✓")

    def _load_clip(self):
        import open_clip
        import torch
        logger.info(f"Loading OpenCLIP ({settings.CLIP_MODEL})…")
        self._clip_model, _, self._clip_preprocess = open_clip.create_model_and_transforms(
            settings.CLIP_MODEL,
            pretrained=settings.CLIP_PRETRAINED,
            device=self._device,
        )
        self._clip_model.eval()
        self._clip_tokenizer = open_clip.get_tokenizer(settings.CLIP_MODEL)
        logger.info("OpenCLIP ✓")

    def _load_vector_db(self):
        from app.services.vector_db import VectorDatabase
        logger.info(f"Loading vector database ({settings.VECTOR_DB})…")
        self._vector_db = VectorDatabase()
        self._vector_db.load()
        logger.info(f"Vector DB ✓  ({self._vector_db.total_vectors:,} vectors indexed)")

    async def unload_models(self):
        self._face_app = None
        self._yolo = None
        if self._pose:
            self._pose.close()
        self._clip_model = None
        self._vector_db = None
        self.models_ready = False

    # ──────────────────────────────────────────────
    # Public pipeline entry point
    # ──────────────────────────────────────────────

    async def analyze(self, image_bytes: bytes, top_k: int = 20) -> dict:
        """Run the full 9-stage pipeline. Returns ranked results dict."""
        if not self.models_ready:
            raise RuntimeError("Models not loaded yet. Try again in a moment.")

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._analyze_sync, image_bytes, top_k)

    def _analyze_sync(self, image_bytes: bytes, top_k: int) -> dict:
        import cv2
        import numpy as np

        t_start = time.perf_counter()
        timings = {}

        # ── Stage 1: Decode & preprocess ──────────────
        t = time.perf_counter()
        img_bgr = self._decode_image(image_bytes)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w = img_bgr.shape[:2]
        timings["preprocess_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Stage 2: Person detection ──────────────────
        t = time.perf_counter()
        person_box = self._detect_person(img_bgr)
        timings["person_detection_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if person_box is None:
            return {"error": "no_person", "message": "No person detected in image. Please upload a clear photo with a visible person."}

        # ── Stage 3 & 4: Face detection + ArcFace embedding ──
        t = time.perf_counter()
        face_result = self._extract_face_embedding(img_bgr)
        timings["face_embedding_ms"] = round((time.perf_counter() - t) * 1000, 1)
        if face_result is None:
            return {"error": "no_face", "message": "No face detected. Please use a photo where the face is clearly visible."}

        face_embedding, face_meta = face_result  # shape (512,)

        # ── Stage 5 & 6: Body landmarks + feature vector ──
        t = time.perf_counter()
        body_vector, body_meta = self._extract_body_features(img_rgb, person_box)
        timings["body_features_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Stage 7: CLIP full-image embedding ────────
        t = time.perf_counter()
        clip_embedding = self._extract_clip_embedding(img_rgb)
        timings["clip_embedding_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Stage 8: Assemble composite vector ────────
        t = time.perf_counter()
        composite = self._assemble_composite_vector(face_embedding, body_vector, clip_embedding)
        timings["vector_assembly_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Stage 9: Vector search + weighted scoring ──
        t = time.perf_counter()
        raw_matches = self._vector_db.search(
            face_vec=face_embedding,
            body_vec=body_vector,
            clip_vec=clip_embedding,
            composite_vec=composite,
            top_k=top_k,
        )
        timings["vector_search_ms"] = round((time.perf_counter() - t) * 1000, 1)

        # ── Build response ─────────────────────────────
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)

        results = []
        for rank, match in enumerate(raw_matches, 1):
            results.append({
                "rank": rank,
                "name": match["name"],
                "category": match.get("category", "Celebrity"),
                "nationality": match.get("nationality", ""),
                "known_for": match.get("known_for", ""),
                "image_url": match.get("image_url", ""),
                "wikipedia_url": match.get("wikipedia_url", ""),
                "similarity_score": round(match["overall_score"] * 100, 1),
                "face_score": round(match["face_score"] * 100, 1),
                "body_score": round(match["body_score"] * 100, 1),
                "appearance_score": round(match["appearance_score"] * 100, 1),
                "hair_score": round(match.get("hair_score", match["appearance_score"]) * 100, 1),
                "style_score": round(match.get("style_score", match["appearance_score"]) * 100, 1),
                "reasons": match.get("reasons", []),
            })

        return {
            "success": True,
            "analysis_time_ms": total_ms,
            "timings": timings,
            "vectors_searched": self._vector_db.total_vectors,
            "image_meta": {
                "width": w,
                "height": h,
                "face_detected": True,
                "face_confidence": round(face_meta.get("det_score", 0.0) * 100, 1),
                "person_box": person_box,
                "body_type": body_meta.get("body_type", "unknown"),
                "estimated_gender": face_meta.get("gender", "unknown"),
                "estimated_age": face_meta.get("age", 0),
                "pose_landmarks_found": body_meta.get("landmarks_found", False),
            },
            "matches": results,
        }

    # ──────────────────────────────────────────────
    # Stage implementations
    # ──────────────────────────────────────────────

    def _decode_image(self, image_bytes: bytes):
        import cv2
        import numpy as np
        arr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Cannot decode image. Unsupported format.")
        # Resize if too large (preserve aspect)
        max_dim = 1280
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return img

    def _detect_person(self, img_bgr) -> Optional[list]:
        """Returns [x1, y1, x2, y2] bounding box of the largest person, or None."""
        results = self._yolo(img_bgr, classes=[0], verbose=False)  # class 0 = person
        boxes = []
        for r in results:
            for box in r.boxes:
                if box.conf[0] > 0.4:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    area = (x2 - x1) * (y2 - y1)
                    boxes.append((area, [int(x1), int(y1), int(x2), int(y2)]))
        if not boxes:
            return None
        # Return largest person box
        boxes.sort(key=lambda b: b[0], reverse=True)
        return boxes[0][1]

    def _extract_face_embedding(self, img_bgr):
        """
        Returns (embedding_512, face_meta) or None if no face found.
        InsightFace detects faces, aligns them, and returns ArcFace embeddings.
        """
        faces = self._face_app.get(img_bgr)
        if not faces:
            return None
        # Use the face with highest detection score
        face = max(faces, key=lambda f: f.det_score)
        embedding = face.embedding  # np.ndarray shape (512,)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)  # L2 normalize
        meta = {
            "det_score": float(face.det_score),
            "gender": "male" if face.gender == 1 else "female",
            "age": int(face.age) if hasattr(face, "age") else 0,
            "bbox": face.bbox.tolist(),
        }
        return embedding, meta

    def _extract_body_features(self, img_rgb, person_box: list):
        """
        Uses MediaPipe Pose to extract 33 3D landmarks, then computes
        a normalized body proportion feature vector.
        Returns (body_vector_64, body_meta).
        """
        import mediapipe as mp
        import numpy as np

        x1, y1, x2, y2 = person_box
        crop = img_rgb[y1:y2, x1:x2]

        results = self._pose.process(crop)

        if not results.pose_landmarks:
            # Return zero vector — body scoring will be low but won't crash
            return np.zeros(64, dtype=np.float32), {"landmarks_found": False, "body_type": "unknown"}

        lm = results.pose_landmarks.landmark
        mp_pose = mp.solutions.pose.PoseLandmark

        def pt(lm_id):
            p = lm[lm_id]
            return np.array([p.x, p.y, p.z], dtype=np.float32)

        # Key landmarks
        l_shoulder = pt(mp_pose.LEFT_SHOULDER)
        r_shoulder = pt(mp_pose.RIGHT_SHOULDER)
        l_hip = pt(mp_pose.LEFT_HIP)
        r_hip = pt(mp_pose.RIGHT_HIP)
        l_knee = pt(mp_pose.LEFT_KNEE)
        r_knee = pt(mp_pose.RIGHT_KNEE)
        l_ankle = pt(mp_pose.LEFT_ANKLE)
        r_ankle = pt(mp_pose.RIGHT_ANKLE)
        nose = pt(mp_pose.NOSE)
        l_wrist = pt(mp_pose.LEFT_WRIST)
        r_wrist = pt(mp_pose.RIGHT_WRIST)

        # Derived measurements
        shoulder_width = float(np.linalg.norm(l_shoulder - r_shoulder))
        hip_width = float(np.linalg.norm(l_hip - r_hip))
        torso_len = float(np.linalg.norm(((l_shoulder + r_shoulder) / 2) - ((l_hip + r_hip) / 2)))
        leg_len = float(np.linalg.norm(((l_hip + r_hip) / 2) - ((l_ankle + r_ankle) / 2)))
        arm_len = float(np.linalg.norm(((l_shoulder + r_shoulder) / 2) - ((l_wrist + r_wrist) / 2)))
        total_h = float(np.linalg.norm(nose - ((l_ankle + r_ankle) / 2))) + 1e-8

        sw_ratio = shoulder_width / (hip_width + 1e-8)
        leg_ratio = leg_len / (total_h + 1e-8)
        torso_ratio = torso_len / (total_h + 1e-8)
        arm_ratio = arm_len / (total_h + 1e-8)

        # Body type classification (simplified)
        if sw_ratio > 1.2:
            body_type = "athletic_inverted_triangle"
        elif hip_width > shoulder_width * 1.1:
            body_type = "curvy_pear"
        elif abs(sw_ratio - 1.0) < 0.1:
            body_type = "rectangular"
        else:
            body_type = "slim"

        # Build 64-dim feature vector from all landmarks + ratios
        raw_coords = np.array([[lm[i].x, lm[i].y, lm[i].z] for i in range(33)], dtype=np.float32).flatten()  # 99
        ratio_feats = np.array([sw_ratio, leg_ratio, torso_ratio, arm_ratio,
                                 shoulder_width, hip_width, torso_len, leg_len], dtype=np.float32)

        # PCA-like: just use the 56 most stable landmark coords + 8 ratios = 64
        body_vec = np.concatenate([raw_coords[:56], ratio_feats])
        body_vec = body_vec / (np.linalg.norm(body_vec) + 1e-8)

        return body_vec, {"landmarks_found": True, "body_type": body_type,
                          "shoulder_width": shoulder_width, "hip_width": hip_width,
                          "leg_ratio": leg_ratio}

    def _extract_clip_embedding(self, img_rgb) -> np.ndarray:
        """Extract OpenCLIP ViT-L/14 image embedding."""
        import torch
        from PIL import Image as PILImage

        pil = PILImage.fromarray(img_rgb)
        tensor = self._clip_preprocess(pil).unsqueeze(0).to(self._device)
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=(self._device == "cuda")):
            emb = self._clip_model.encode_image(tensor)
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.squeeze(0).cpu().float().numpy()  # shape (768,) for ViT-L

    def _assemble_composite_vector(self, face_vec, body_vec, clip_vec) -> np.ndarray:
        """
        Weighted concatenation of all sub-embeddings into one composite vector
        used for approximate nearest-neighbour pre-filtering.
        """
        w_f = settings.WEIGHT_FACE
        w_b = settings.WEIGHT_BODY
        w_c = settings.WEIGHT_APPEARANCE + settings.WEIGHT_HAIR + settings.WEIGHT_STYLE

        # Pad/trim to equal length then weight
        size = 256
        def pad(v, n):
            if len(v) >= n:
                return v[:n]
            return np.pad(v, (0, n - len(v)))

        composite = (
            w_f * pad(face_vec, size) +
            w_b * pad(body_vec, size) +
            w_c * pad(clip_vec, size)
        )
        composite = composite / (np.linalg.norm(composite) + 1e-8)
        return composite.astype(np.float32)


pipeline_manager = PipelineManager()
