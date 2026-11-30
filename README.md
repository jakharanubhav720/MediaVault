# MediaVault Backend — Local SigLIP 2 Edition

FastAPI + SQLite backend for MediaVault. This branch uses Google's SigLIP 2 Base as the only local image/text embedding model for semantic text-to-image and image-to-image search.

## Requirements

- Python 3.10 or newer
- Apple Silicon Mac or a compatible PyTorch machine
- 16 GB RAM recommended for this local setup
- Several GB of free disk space for model weights and tokenizer files

## Setup (macOS)

Run from the backend repository folder:

```bash
git checkout local-clip
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create or update `.env` in this folder:

```env
SIGLIP2_MODEL_ID=google/siglip2-base-patch16-256
SIGLIP2_TEXT_MIN_SCORE=0.08
GEMINI_API_KEY=
MEDIAVAULT_UPLOAD_DIR=uploads
MAX_FILE_MB=50
```

SigLIP 2 is the only image/text embedding model. No Gemini API key is required for semantic image search. If configured, Gemini Vision is used only to generate readable image captions; it does not create embeddings. The code tries the model names configured by `GEMINI_VISION_MODEL` (or its built-in defaults).

## Start the backend

```bash
source venv/bin/activate
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- API: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

The first image upload or search downloads the SigLIP 2 model and processor from Hugging Face. This can take several minutes. The model is loaded lazily and reused. On Apple Silicon, the backend uses PyTorch MPS when available and otherwise falls back to CPU.

## Existing media

After updating this branch, regenerate old image embeddings and AI tags:

```bash
curl -X POST http://127.0.0.1:8000/media/reindex
```

Confirm the response reports `"model":"siglip2-base-patch16-256"` and no failed IDs.

## Search behavior

- SigLIP 2 image and text encoders produce vectors in a shared embedding space.
- CLIP, Visual-v1 and Gemini text embeddings are not used.
- Text search and uploaded-reference visual search both use the same SigLIP 2 image vectors.
- `SIGLIP2_TEXT_MIN_SCORE` controls the minimum cosine similarity for semantic text results. The code default is 0.08; tune it against a labelled test set. It is not an accuracy percentage.
- Similarity values are ranking signals, not calibrated probabilities.
- Video files are not embedded frame-by-frame; they remain searchable by filename/description.

## Smart organization features

- **Automatic AI tags:** SigLIP 2 compares images with a category vocabulary. Tags are stored as JSON in SQLite. Reindex existing images to populate tags.
- **Duplicate finder:** SHA-256 detects exact duplicates; perceptual difference hash detects visually similar images. Similarity groups are suggestions only—files are never deleted automatically.
- **Smart albums:** `GET /albums` groups tagged images into categories such as Food, Travel, Nature, People, Pets & Animals, Vehicles, Documents, Architecture, Events and Technology.

SQLite startup migrations add the `tags`, `sha256` and `phash` columns without deleting existing media.

## Render Free safety

Do not deploy this local-model branch to Render Free's 512 MB instance. Keep the Render deployment on `main`.

## API routes

- `GET /health`
- `POST /media` multipart field `file`
- `GET /media?q=term&media_type=All|Image|Video`
- `GET /media/{id}`
- `DELETE /media/{id}`
- `POST /media/reindex`
- `GET /search/ai?q=describe%20an%20image`
- `POST /search/visual` multipart field `file`
- `POST /duplicates/scan`
- `GET /duplicates`
- `GET /albums`
- `GET /albums/{slug}`

## Frontend connection

When running the Next.js frontend locally, set:

```env
NEXT_PUBLIC_MEDIAVAULT_API_URL=http://127.0.0.1:8000
```

Restart the Next.js dev server after changing this variable.
