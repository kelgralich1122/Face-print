#!/usr/bin/env python3
"""
FacePrint — Celebrity Index Builder
====================================
Indexes a directory of celebrity images into FAISS.

Usage:
  python scripts/build_index.py \
    --images-dir /path/to/celebrity_images \
    --output-dir backend/data \
    --batch-size 32

Directory structure expected:
  celebrity_images/
    john_doe__actor__american/
      img1.jpg
      img2.jpg
    jane_smith__model__british/
      img1.jpg

The folder name format: <name>__<category>__<nationality>
(double-underscore separated)

OR: provide a metadata CSV:
  celeb_id, name, category, nationality, gender, known_for, image_dir
"""

import argparse
import json
import time
import sys
import uuid
from pathlib import Path

import numpy as np
import cv2

# ── Parse args ───────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Build FacePrint celebrity vector index")
parser.add_argument("--images-dir", type=Path, required=True, help="Root directory of celebrity images")
parser.add_argument("--metadata-csv", type=Path, help="Optional CSV with celeb metadata")
parser.add_argument("--output-dir", type=Path, default=Path("backend/data"), help="Where to write index + metadata")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--max-images-per-celeb", type=int, default=20, help="Max reference images per celebrity")
parser.add_argument("--index-type", choices=["Flat", "IVFFlat", "HNSW"], default="HNSW")
parser.add_argument("--dry-run", action="store_true", help="Parse metadata only, don't compute embeddings")
args = parser.parse_args()

# ── Imports (require backend venv) ───────────────────────────────────────────
print("Loading models...")
import insightface
from insightface.app import FaceAnalysis
import open_clip
import faiss
import torch
from PIL import Image

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE.upper()}")

# InsightFace
face_app = FaceAnalysis(name="buffalo_l", providers=[
    "CUDAExecutionProvider" if DEVICE == "cuda" else "CPUExecutionProvider"
])
face_app.prepare(ctx_id=0 if DEVICE == "cuda" else -1, det_size=(640, 640))

# OpenCLIP
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    "ViT-L-14", pretrained="laion2b_s32b_b82k", device=DEVICE
)
clip_model.eval()

FACE_DIM = 512
BODY_DIM = 256
CLIP_DIM = 768

print("Models ready.\n")


# ── Helper functions ──────────────────────────────────────────────────────────

def get_face_embedding(img_bgr: np.ndarray) -> np.ndarray | None:
    faces = face_app.get(img_bgr)
    if not faces:
        return None
    face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
    emb = face.embedding
    return emb / (np.linalg.norm(emb) + 1e-8)


def get_clip_embedding(img_bgr: np.ndarray) -> np.ndarray:
    pil = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    tensor = clip_preprocess(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        feat = clip_model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().flatten()


def average_embedding(embeddings: list[np.ndarray]) -> np.ndarray:
    avg = np.mean(embeddings, axis=0)
    return avg / (np.linalg.norm(avg) + 1e-8)


def parse_folder_name(folder_name: str) -> dict:
    """Parse 'John_Doe__actor__american' → metadata dict."""
    parts = folder_name.split("__")
    name = parts[0].replace("_", " ").title() if parts else folder_name
    category = parts[1].lower() if len(parts) > 1 else "unknown"
    nationality = parts[2].replace("_", " ").title() if len(parts) > 2 else "unknown"
    return {
        "celeb_id": f"c_{uuid.uuid4().hex[:8]}",
        "name": name,
        "category": category,
        "nationality": nationality,
        "gender": "unknown",
        "known_for": "",
        "tags": [],
    }


# ── Main indexing loop ────────────────────────────────────────────────────────

output_dir = args.output_dir
output_dir.mkdir(parents=True, exist_ok=True)

celebrity_dirs = sorted([d for d in args.images_dir.iterdir() if d.is_dir()])
print(f"Found {len(celebrity_dirs)} celebrity directories\n")

all_metadata = []
face_vecs_list = []
body_vecs_list = []
clip_vecs_list = []

skipped = 0
indexed = 0
t_start = time.time()

for i, celeb_dir in enumerate(celebrity_dirs):
    meta = parse_folder_name(celeb_dir.name)
    image_files = list(celeb_dir.glob("*.jpg")) + list(celeb_dir.glob("*.png")) + list(celeb_dir.glob("*.webp"))
    image_files = image_files[:args.max_images_per_celeb]

    if not image_files:
        print(f"  [{i+1}/{len(celebrity_dirs)}] SKIP {celeb_dir.name} — no images")
        skipped += 1
        continue

    if args.dry_run:
        print(f"  [{i+1}] {meta['name']} ({len(image_files)} images) — DRY RUN")
        all_metadata.append(meta)
        continue

    face_embs = []
    clip_embs = []
    loaded = 0

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        # Face embedding
        fe = get_face_embedding(img)
        if fe is not None:
            face_embs.append(fe)

        # CLIP embedding
        ce = get_clip_embedding(img)
        clip_embs.append(ce)
        loaded += 1

    if not face_embs and not clip_embs:
        print(f"  [{i+1}/{len(celebrity_dirs)}] SKIP {meta['name']} — no embeddings extracted")
        skipped += 1
        continue

    avg_face = average_embedding(face_embs) if face_embs else np.zeros(FACE_DIM, dtype="float32")
    avg_clip = average_embedding(clip_embs) if clip_embs else np.zeros(CLIP_DIM, dtype="float32")
    avg_body = np.zeros(BODY_DIM, dtype="float32")   # MediaPipe requires video/pose; zero-fill here

    face_vecs_list.append(avg_face.astype("float32"))
    body_vecs_list.append(avg_body.astype("float32"))
    clip_vecs_list.append(avg_clip.astype("float32"))
    all_metadata.append(meta)
    indexed += 1

    if (i + 1) % 50 == 0:
        elapsed = time.time() - t_start
        rate = indexed / max(elapsed, 1)
        remaining = (len(celebrity_dirs) - i - 1) / max(rate, 0.01)
        print(f"  Progress: {i+1}/{len(celebrity_dirs)} | indexed={indexed} skipped={skipped} | {rate:.1f}/s | ETA {remaining/60:.1f}m")

print(f"\nIndexed {indexed} celebrities, skipped {skipped}")

if not args.dry_run and face_vecs_list:
    # ── Build FAISS indexes ─────────────────────────────────────────────────
    print("\nBuilding FAISS indexes...")
    n = len(face_vecs_list)

    def build_index(dim: int, vecs: list[np.ndarray], index_type: str) -> faiss.Index:
        matrix = np.stack(vecs)
        if index_type == "HNSW":
            idx = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
            idx.hnsw.efConstruction = 200
        elif index_type == "IVFFlat":
            nlist = min(int(np.sqrt(n)), 256)
            quantizer = faiss.IndexFlatIP(dim)
            idx = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
            idx.train(matrix)
        else:
            idx = faiss.IndexFlatIP(dim)
        idx.add(matrix)
        return idx

    face_index = build_index(FACE_DIM, face_vecs_list, args.index_type)
    body_index = build_index(BODY_DIM, body_vecs_list, args.index_type)
    clip_index = build_index(CLIP_DIM, clip_vecs_list, args.index_type)

    # Write indexes
    faiss.write_index(face_index, str(output_dir / "face_index.faiss"))
    faiss.write_index(body_index, str(output_dir / "body_index.faiss"))
    faiss.write_index(clip_index, str(output_dir / "clip_index.faiss"))
    print(f"  ✓ Written: face={face_index.ntotal} body={body_index.ntotal} clip={clip_index.ntotal} vectors")

# Write metadata
with open(output_dir / "celebrities.json", "w") as f:
    json.dump(all_metadata, f, indent=2, ensure_ascii=False)
print(f"  ✓ Metadata written: {len(all_metadata)} celebrities")
print(f"\n✅ Done in {time.time()-t_start:.1f}s")
print(f"   Face index:  {output_dir}/face_index.faiss")
print(f"   Body index:  {output_dir}/body_index.faiss")
print(f"   CLIP index:  {output_dir}/clip_index.faiss")
print(f"   Metadata:    {output_dir}/celebrities.json")
