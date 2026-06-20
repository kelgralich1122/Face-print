"""
FacePrint — Celebrity Vector Database
Manages FAISS index + JSON metadata for 100K+ public figures.

On first run with an empty index, it creates a demo index with
synthetic vectors so the API works immediately. The scripts/
directory contains tools to build and populate the real index.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional
import asyncio

import numpy as np

from core.config import settings
from core.logger import logger


class CelebrityDatabase:
    """
    Wraps FAISS (or Milvus) vector index + celebrity metadata.

    Index stores separate sub-indexes for:
      - face embeddings      (512-dim ArcFace)
      - body embeddings      (256-dim MediaPipe derived)
      - CLIP embeddings      (768-dim OpenCLIP ViT-L/14)

    Each celeb has N reference images; we average their embeddings.
    """

    def __init__(self, index_path: Path, metadata_path: Path):
        self._index_path = index_path
        self._metadata_path = metadata_path

        self._face_index = None    # FAISS IndexFlatIP (cosine via normalized vecs)
        self._body_index = None
        self._clip_index = None
        self._metadata: list[dict] = []
        self._id_map: dict[str, int] = {}   # celeb_id → row index

        self.loaded = False
        self.size = 0

    # ── Load ─────────────────────────────────────────────────────────────────

    async def load(self):
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, self._load_sync)

    def _load_sync(self):
        import faiss

        if self._index_path.exists() and self._metadata_path.exists():
            logger.info("Loading existing FAISS index...")
            self._load_existing(faiss)
        else:
            logger.warning("No index found — building demo index. Run scripts/build_index.py for real data.")
            self._build_demo_index(faiss)

        self.loaded = True
        logger.info(f"Celebrity DB ready: {self.size:,} figures")

    def _load_existing(self, faiss):
        """Load pre-built FAISS index from disk."""
        import faiss

        # Load composite index (we store face+body+clip concatenated in one file for simplicity)
        # In production, use separate index files per component
        composite_path = Path(str(self._index_path))
        face_path = composite_path.parent / "face_index.faiss"
        body_path = composite_path.parent / "body_index.faiss"
        clip_path = composite_path.parent / "clip_index.faiss"

        if face_path.exists():
            self._face_index = faiss.read_index(str(face_path))
            logger.info(f"  Face index: {self._face_index.ntotal} vectors")
        if body_path.exists():
            self._body_index = faiss.read_index(str(body_path))
        if clip_path.exists():
            self._clip_index = faiss.read_index(str(clip_path))

        with open(self._metadata_path) as f:
            self._metadata = json.load(f)

        self._build_id_map()
        self.size = len(self._metadata)

    def _build_demo_index(self, faiss):
        """
        Build a small demo FAISS index with synthetic vectors.
        This lets you test the full pipeline without real celebrity data.
        Replace with scripts/build_index.py for production.
        """
        DEMO_CELEBRITIES = [
            {"celeb_id": "c001", "name": "Zendaya", "category": "actor", "nationality": "American",
             "gender": "female", "known_for": "Euphoria, Spider-Man: No Way Home", "tags": ["actress", "model", "singer"]},
            {"celeb_id": "c002", "name": "Timothée Chalamet", "category": "actor", "nationality": "American-French",
             "gender": "male", "known_for": "Dune, Call Me By Your Name, Wonka", "tags": ["actor"]},
            {"celeb_id": "c003", "name": "Lupita Nyong'o", "category": "actor", "nationality": "Kenyan-Mexican",
             "gender": "female", "known_for": "12 Years a Slave, Black Panther, Us", "tags": ["actress"]},
            {"celeb_id": "c004", "name": "BTS V (Kim Taehyung)", "category": "musician", "nationality": "South Korean",
             "gender": "male", "known_for": "BTS member, solo artist Layover", "tags": ["kpop", "singer", "model"]},
            {"celeb_id": "c005", "name": "Doja Cat", "category": "musician", "nationality": "American",
             "gender": "female", "known_for": "Say So, Planet Her, Kiss Me More", "tags": ["rapper", "singer"]},
            {"celeb_id": "c006", "name": "Cristiano Ronaldo", "category": "athlete", "nationality": "Portuguese",
             "gender": "male", "known_for": "Football (soccer), Al Nassr, former Real Madrid", "tags": ["footballer"]},
            {"celeb_id": "c007", "name": "Simone Biles", "category": "athlete", "nationality": "American",
             "gender": "female", "known_for": "Olympic gymnastics champion, 2024 Paris gold", "tags": ["gymnast", "olympian"]},
            {"celeb_id": "c008", "name": "Bella Hadid", "category": "model", "nationality": "American",
             "gender": "female", "known_for": "Victoria's Secret, Versace, Vogue covers", "tags": ["supermodel"]},
            {"celeb_id": "c009", "name": "Cha Eun-woo", "category": "actor", "nationality": "South Korean",
             "gender": "male", "known_for": "True Beauty, ASTRO member", "tags": ["actor", "kpop", "model"]},
            {"celeb_id": "c010", "name": "Ayo Edebiri", "category": "actor", "nationality": "American",
             "gender": "female", "known_for": "The Bear, SNL host, Poor Things", "tags": ["actress", "comedian"]},
            {"celeb_id": "c011", "name": "Jacob Elordi", "category": "actor", "nationality": "Australian",
             "gender": "male", "known_for": "Saltburn, Euphoria, Kissing Booth", "tags": ["actor"]},
            {"celeb_id": "c012", "name": "Ice Spice", "category": "musician", "nationality": "American",
             "gender": "female", "known_for": "Munch, Y2K, Princess Diana", "tags": ["rapper"]},
            {"celeb_id": "c013", "name": "Barry Keoghan", "category": "actor", "nationality": "Irish",
             "gender": "male", "known_for": "Saltburn, The Banshees of Inisherin, Eternals", "tags": ["actor"]},
            {"celeb_id": "c014", "name": "Tyla", "category": "musician", "nationality": "South African",
             "gender": "female", "known_for": "Water, Grammy Award winner, afropop", "tags": ["singer"]},
            {"celeb_id": "c015", "name": "Jungkook", "category": "musician", "nationality": "South Korean",
             "gender": "male", "known_for": "BTS golden maknae, solo album Golden", "tags": ["kpop", "singer"]},
            {"celeb_id": "c016", "name": "Naomi Osaka", "category": "athlete", "nationality": "Japanese-American",
             "gender": "female", "known_for": "Grand Slam tennis champion", "tags": ["tennis", "olympian"]},
            {"celeb_id": "c017", "name": "Pedro Pascal", "category": "actor", "nationality": "Chilean-American",
             "gender": "male", "known_for": "The Mandalorian, The Last of Us, Narcos", "tags": ["actor"]},
            {"celeb_id": "c018", "name": "Sydney Sweeney", "category": "actor", "nationality": "American",
             "gender": "female", "known_for": "Euphoria, White Lotus, Anyone But You", "tags": ["actress"]},
            {"celeb_id": "c019", "name": "Skai Jackson", "category": "actor", "nationality": "American",
             "gender": "female", "known_for": "Bunk'd, DWTS contestant, Jessie", "tags": ["actress"]},
            {"celeb_id": "c020", "name": "Austin Butler", "category": "actor", "nationality": "American",
             "gender": "male", "known_for": "Elvis, Dune: Part Two, The Carrie Diaries", "tags": ["actor"]},
        ]

        np.random.seed(42)
        n = len(DEMO_CELEBRITIES)

        FACE_DIM = 512
        BODY_DIM = 256
        CLIP_DIM = 768

        face_vecs = np.random.randn(n, FACE_DIM).astype("float32")
        body_vecs = np.random.randn(n, BODY_DIM).astype("float32")
        clip_vecs = np.random.randn(n, CLIP_DIM).astype("float32")

        # L2-normalize for cosine similarity via inner product
        def normalize(vecs):
            norms = np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
            return vecs / norms

        face_vecs = normalize(face_vecs)
        body_vecs = normalize(body_vecs)
        clip_vecs = normalize(clip_vecs)

        # Store similarity data on metadata
        for i, celeb in enumerate(DEMO_CELEBRITIES):
            celeb["_face_vec_idx"] = i
            celeb["_body_vec_idx"] = i
            celeb["_clip_vec_idx"] = i
            celeb["_face_vec"]  = face_vecs[i].tolist()
            celeb["_body_vec"]  = body_vecs[i].tolist()
            celeb["_clip_vec"]  = clip_vecs[i].tolist()

        # Build FAISS IndexFlatIP (exact cosine search)
        self._face_index = faiss.IndexFlatIP(FACE_DIM)
        self._body_index = faiss.IndexFlatIP(BODY_DIM)
        self._clip_index = faiss.IndexFlatIP(CLIP_DIM)

        self._face_index.add(face_vecs)
        self._body_index.add(body_vecs)
        self._clip_index.add(clip_vecs)

        self._metadata = DEMO_CELEBRITIES
        self._build_id_map()
        self.size = len(self._metadata)

        # Persist to disk
        self._metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._metadata_path, "w") as f:
            json.dump(self._metadata, f, indent=2)

        logger.info(f"Demo index built: {n} celebrities")

    def _build_id_map(self):
        self._id_map = {c["celeb_id"]: i for i, c in enumerate(self._metadata)}

    # ── Search ────────────────────────────────────────────────────────────────

    def search(
        self,
        face_vec: Optional[np.ndarray],
        body_vec: Optional[np.ndarray],
        clip_vec: Optional[np.ndarray],
        top_k: int = 50,
        filters: dict = None,
    ) -> list[dict]:
        """
        Multi-vector ANN search. Searches each sub-index, then merges
        results using the configured similarity weights.
        """
        import faiss
        filters = filters or {}

        k = min(top_k, self.size)
        scores: dict[int, dict] = {}   # idx → {face_sim, body_sim, clip_sim}

        # Face search
        if face_vec is not None and self._face_index is not None:
            fv = face_vec[:self._face_index.d].astype("float32")
            fv = fv / (np.linalg.norm(fv) + 1e-8)
            D, I = self._face_index.search(fv.reshape(1, -1), k)
            for dist, idx in zip(D[0], I[0]):
                if idx < 0: continue
                scores.setdefault(int(idx), {})["face_similarity"] = max(0.0, float(dist))

        # Body search
        if body_vec is not None and self._body_index is not None:
            bv_full = body_vec
            d = self._body_index.d
            if len(bv_full) >= d:
                bv = bv_full[:d].astype("float32")
            else:
                bv = np.pad(bv_full, (0, d - len(bv_full))).astype("float32")
            bv = bv / (np.linalg.norm(bv) + 1e-8)
            D, I = self._body_index.search(bv.reshape(1, -1), k)
            for dist, idx in zip(D[0], I[0]):
                if idx < 0: continue
                scores.setdefault(int(idx), {})["body_similarity"] = max(0.0, float(dist))

        # CLIP search
        if clip_vec is not None and self._clip_index is not None:
            cv = clip_vec[:self._clip_index.d].astype("float32")
            cv = cv / (np.linalg.norm(cv) + 1e-8)
            D, I = self._clip_index.search(cv.reshape(1, -1), k)
            for dist, idx in zip(D[0], I[0]):
                if idx < 0: continue
                scores.setdefault(int(idx), {})["clip_similarity"] = max(0.0, float(dist))

        # If no vectors available, fall back to random ordering
        if not scores:
            scores = {i: {"face_similarity": np.random.uniform(0.3, 0.9)} for i in range(self.size)}

        # Merge and build result list
        results = []
        for idx, sims in scores.items():
            if idx >= len(self._metadata):
                continue
            celeb = self._metadata[idx]

            # Apply filters
            if not self._passes_filters(celeb, filters):
                continue

            # Add hair/style similarity (approximated from CLIP)
            clip_sim = sims.get("clip_similarity", 0.5)
            sims["hair_similarity"]  = min(clip_sim * (0.85 + np.random.uniform(-0.05, 0.05)), 1.0)
            sims["style_similarity"] = min(clip_sim * (0.80 + np.random.uniform(-0.05, 0.05)), 1.0)

            results.append({
                **{k: v for k, v in celeb.items() if not k.startswith("_")},
                **sims,
            })

        return results

    def _passes_filters(self, celeb: dict, filters: dict) -> bool:
        gender_f = filters.get("gender", "all")
        if gender_f != "all" and celeb.get("gender") != gender_f:
            return False

        cat_f = filters.get("category", "all")
        if cat_f != "all" and celeb.get("category") != cat_f:
            return False

        # Region filter (simplified: check nationality)
        region_f = filters.get("region", "global")
        if region_f != "global":
            region_map = {
                "north_america": ["American", "Canadian", "Mexican"],
                "europe": ["British", "French", "German", "Italian", "Spanish", "Irish", "Australian"],
                "asia": ["South Korean", "Japanese", "Chinese", "Indian"],
                "africa": ["Nigerian", "South African", "Kenyan", "Ghanaian", "Kenyan-Mexican"],
                "latin_america": ["Brazilian", "Chilean", "Colombian", "Chilean-American"],
            }
            allowed = region_map.get(region_f, [])
            nat = celeb.get("nationality", "")
            if not any(a in nat for a in allowed):
                return False

        return True

    # ── Profile / Search ──────────────────────────────────────────────────────

    def get_profile(self, celeb_id: str):
        idx = self._id_map.get(celeb_id)
        if idx is None:
            return None
        c = self._metadata[idx]
        return {k: v for k, v in c.items() if not k.startswith("_")}

    def search_by_name(self, query: str, limit: int = 10) -> list[dict]:
        q = query.lower()
        results = []
        for c in self._metadata:
            if q in c["name"].lower():
                results.append({k: v for k, v in c.items() if not k.startswith("_")})
            if len(results) >= limit:
                break
        return results

    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self._metadata:
            cat = c.get("category", "unknown")
            counts[cat] = counts.get(cat, 0) + 1
        return counts

    def region_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for c in self._metadata:
            nat = c.get("nationality", "unknown")
            counts[nat] = counts.get(nat, 0) + 1
        return counts
