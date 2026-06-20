# FacePrint — Celebrity Lookalike Discovery Engine

Production-grade AI system that accepts an uploaded image and finds the most visually similar public figures using a real 9-stage AI pipeline.

---

## Architecture

```
frontend/          Next.js 15 + TypeScript + Tailwind
backend/
  main.py          FastAPI application
  core/
    config.py      All settings (env-driven)
    logger.py      Structured logging
  services/
    pipeline.py    9-stage AI pipeline
    celebrity_db.py  FAISS vector database
  models/
    schemas.py     Pydantic request/response models
  utils/
    image.py       Upload validation + temp management
scripts/
  build_index.py   Index builder (batch embed 100K+ images)
```

## AI Pipeline

| Stage | Model | Output |
|-------|-------|--------|
| 1 | YOLOv11n-pose | Person bounding box |
| 2 | InsightFace buffalo_l | Face bbox + quality score |
| 3 | ArcFace R100 | 512-dim face embedding |
| 4 | MediaPipe Pose | 33 body landmarks → 132-dim vector |
| 5 | OpenCLIP ViT-L/14 | 768-dim full-image embedding |
| 6 | Custom | Weighted composite vector |
| 7 | FAISS HNSW | Top-K approximate nearest neighbors |
| 8 | Custom | Weighted similarity scores (%) |
| 9 | Rule-based XAI | Human-readable explanations |

## Similarity Weights

| Component | Weight |
|-----------|--------|
| Face (ArcFace) | 50% |
| Body proportions (MediaPipe) | 25% |
| Overall appearance (CLIP) | 15% |
| Hair features | 5% |
| Style features | 5% |

---

## Quick Start

### 1. Clone and set up Python environment

```bash
cd backend

# Create virtual environment
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# Install PyTorch (CPU)
pip install torch torchvision

# For NVIDIA GPU (much faster):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install all dependencies
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env if needed (defaults work for local CPU dev)
```

### 3. Start the backend

```bash
cd backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

On first startup it will:
- Download InsightFace buffalo_l weights (~500MB)
- Download YOLOv11 weights (~6MB)
- Download OpenCLIP ViT-L/14 weights (~900MB)
- Build a 20-celebrity demo FAISS index in `backend/data/`

Visit: http://localhost:8000/docs — interactive API docs

### 4. Start the frontend

```bash
cd frontend
npm install
npm run dev
```

Visit: http://localhost:3000

---

## Building the Real Celebrity Index

The demo ships with 20 synthetic celebrities. To index real public figures:

### Prepare your image dataset

```
celebrity_images/
  Zendaya__actor__american/
    img1.jpg
    img2.jpg
    img3.jpg
  Cristiano_Ronaldo__athlete__portuguese/
    img1.jpg
    img2.jpg
```

**Good sources for celebrity images (public domain / licensed):**
- Wikimedia Commons (CC licensed)
- IMDb public press photos
- Official artist press kits
- Getty Images (licensed)

### Run the indexer

```bash
source backend/venv/bin/activate

python scripts/build_index.py \
  --images-dir /path/to/celebrity_images \
  --output-dir backend/data \
  --index-type HNSW \
  --max-images-per-celeb 20

# Dry run to check metadata parsing first:
python scripts/build_index.py \
  --images-dir /path/to/celebrity_images \
  --output-dir backend/data \
  --dry-run
```

**Performance estimates:**
- CPU: ~2–5 seconds per celebrity (20 images)
- GPU (RTX 3090): ~0.3–0.5 seconds per celebrity
- 100K celebrities on GPU: ~8–14 hours

### Use a metadata CSV instead of folder names

```csv
celeb_id,name,category,nationality,gender,known_for,image_dir
c001,Zendaya,actor,American,female,"Euphoria, Spider-Man",/data/zendaya
c002,Cristiano Ronaldo,athlete,Portuguese,male,"Football, Al Nassr",/data/ronaldo
```

---

## API Reference

### POST /api/analyze

Upload an image and get ranked matches.

```bash
curl -X POST http://localhost:8000/api/analyze \
  -F "file=@photo.jpg" \
  -G \
  --data-urlencode "top_k=20" \
  --data-urlencode "gender_filter=all" \
  --data-urlencode "category_filter=all" \
  --data-urlencode "region_filter=global"
```

**Response:**
```json
{
  "request_id": "abc12345",
  "analysis_time_ms": 214.3,
  "vectors_searched": 100000,
  "face": { "detected": true, "quality_score": 91.2 },
  "body": { "detected": true, "body_type": "athletic" },
  "matches": [
    {
      "rank": 1,
      "name": "Zendaya",
      "similarity_score": 94.2,
      "face_score": 96.1,
      "body_score": 92.8,
      "appearance_score": 91.4,
      "hair_score": 88.5,
      "reasons": ["Similar facial structure", "Similar body proportions"]
    }
  ]
}
```

### GET /api/celebrities/search?q=zendaya

### GET /api/celebrity/{celeb_id}

### GET /api/stats

### GET /health

---

## Production Deployment

### Docker

```bash
# Build
docker build -t faceprint-backend ./backend

# Run with GPU
docker run -d \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/backend/data:/app/data \
  --env-file .env \
  faceprint-backend
```

### Scaling for 1M+ images

1. Switch `FAISS_INDEX_TYPE=HNSW` (already default) — O(log n) search
2. Use `VECTOR_BACKEND=milvus` for distributed search across multiple nodes
3. Cache frequent queries in Redis (`REDIS_URL`)
4. Use GPU for embedding inference (`INSIGHTFACE_CTX=0`)
5. Horizontal scale: multiple FastAPI instances behind a load balancer, shared FAISS index via memory-mapped files

### Recommended hardware

| Scale | Recommended |
|-------|-------------|
| Dev / testing | Any CPU machine, 8GB RAM |
| 10K celebrities | 16GB RAM, optional GPU |
| 100K celebrities | 32GB RAM, RTX 3080+ or A10G |
| 1M celebrities | 64GB RAM, A100 or H100, Milvus cluster |

---

## Privacy & Legal

- This system identifies **public figures only** — celebrities, athletes, models, musicians, influencers
- It does **not** attempt to identify private individuals
- Celebrity images used for indexing must comply with applicable licenses
- Biometric data regulations (GDPR, CCPA, BIPA) apply — consult legal counsel before deployment
- User-uploaded images are processed in memory and deleted immediately after analysis
- No user images are stored or logged

---

## Troubleshooting

**InsightFace download fails:**
```bash
pip install insightface --no-cache-dir
# Models download to ~/.insightface/models/ on first run
```

**CUDA out of memory:**
```bash
# Use smaller CLIP model in .env:
CLIP_MODEL=ViT-B-32
CLIP_PRETRAIN=openai
```

**"No face detected" for valid photos:**
- Ensure face is clear, well-lit, and at least 64×64 pixels
- Side profiles reduce detection accuracy
- Try lowering `YOLO_CONF=0.2` in .env

**FAISS search returns no results:**
- Run `GET /health` to confirm models and DB are loaded
- Check `backend/data/celebrities.json` exists
- Restart backend to rebuild demo index
