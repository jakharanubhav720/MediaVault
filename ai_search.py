import json
import mimetypes
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 25_000_000

# SigLIP 2 is the only embedding backend used by MediaVault.
SIGLIP2_MODEL_ID = os.getenv("SIGLIP2_MODEL_ID", "google/siglip2-base-patch16-256")
VISION_MODELS = [
    model.strip()
    for model in os.getenv(
        "GEMINI_VISION_MODEL",
        "gemini-2.5-flash,gemini-flash-latest,gemini-2.0-flash",
    ).split(",")
    if model.strip()
]
TIMEOUT_MS = int(os.getenv("AI_TIMEOUT_MS", "8000"))
DESCRIBE_BUDGET_S = float(os.getenv("AI_DESCRIBE_BUDGET_S", "4"))
_client = None

_siglip2_model = None
_siglip2_processor = None
_siglip2_device = None


def _normalize(vector):
    vector = np.asarray(vector, dtype=np.float64).ravel()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 1e-12 else np.zeros_like(vector)


def _open_rgb(path):
    try:
        with Image.open(path) as source:
            source.draft("RGB", (512, 512))
            source.thumbnail((512, 512), Image.Resampling.LANCZOS)
            image = ImageOps.exif_transpose(source)
            return image.convert("RGB")
    except Exception as exc:
        raise ValueError(f"Not a readable image ({type(exc).__name__})") from exc


def _load_siglip2():
    """Load SigLIP 2 once, preferring Apple Silicon MPS when available."""
    global _siglip2_model, _siglip2_processor, _siglip2_device
    if _siglip2_model is not None:
        return _siglip2_model, _siglip2_processor, _siglip2_device

    try:
        import torch
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:
        raise RuntimeError(
            "SigLIP 2 requires torch and transformers. Install requirements.txt."
        ) from exc

    _siglip2_device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Loading SigLIP 2 model {SIGLIP2_MODEL_ID} on {_siglip2_device}...", flush=True)
    _siglip2_processor = AutoProcessor.from_pretrained(SIGLIP2_MODEL_ID)
    _siglip2_model = AutoModel.from_pretrained(SIGLIP2_MODEL_ID).to(_siglip2_device)
    _siglip2_model.eval()
    print("SigLIP 2 model loaded successfully.", flush=True)
    return _siglip2_model, _siglip2_processor, _siglip2_device


def image_vector(path):
    """Encode an image using the SigLIP 2 image encoder."""
    import torch

    model, processor, device = _load_siglip2()
    image = _open_rgb(path)
    inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        features = model.get_image_features(pixel_values=inputs["pixel_values"])
        vector = features[0].detach().float().cpu().numpy()

    return {
        "model": "siglip2-base-patch16-256",
        "vec": [round(float(value), 6) for value in _normalize(vector)],
    }


def siglip2_text_vector(text):
    """Encode search text in the same vector space as SigLIP 2 image embeddings."""
    import torch

    text = (text or "").strip()
    if not text:
        raise ValueError("Enter a search description.")

    model, processor, device = _load_siglip2()
    inputs = processor(
        text=[text[:500]],
        padding="max_length",
        max_length=64,
        truncation=True,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.inference_mode():
        features = model.get_text_features(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        vector = features[0].detach().float().cpu().numpy()

    return {
        "model": "siglip2-base-patch16-256",
        "vec": [round(float(value), 6) for value in _normalize(vector)],
    }


def current_image_model():
    return "siglip2-base-patch16-256"


def current_text_model():
    return "siglip2-base-patch16-256"


def cosine_similarity(first, second):
    if not first or not second or len(first) != len(second):
        return 0.0
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float(first @ second / denominator) if denominator > 1e-12 else 0.0


def gemini_enabled():
    """Gemini is optional and used only to generate readable image captions."""
    return bool(os.getenv("GEMINI_API_KEY"))


def _get_client():
    global _client
    if _client is None:
        from google import genai
        from google.genai import types
        _client = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY"),
            http_options=types.HttpOptions(timeout=TIMEOUT_MS),
        )
    return _client


def describe_image(path):
    """Generate an optional human-readable image caption; no embedding is created."""
    from google.genai import types

    path = Path(path)
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    part = types.Part.from_bytes(data=path.read_bytes(), mime_type=mime)
    prompt = "Describe this image in 2-3 plain sentences: main objects, colors, setting and actions."
    errors = []
    started = time.monotonic()

    for model in VISION_MODELS:
        if time.monotonic() - started > DESCRIBE_BUDGET_S:
            errors.append("time budget exhausted")
            break
        try:
            response = _get_client().models.generate_content(
                model=model,
                contents=[part, prompt],
            )
            caption = (response.text or "").strip()
            if caption:
                return caption
            errors.append(f"{model}: empty response")
        except Exception as exc:
            errors.append(f"{model}: {exc!r}"[:300])

    raise RuntimeError("All vision models failed: " + " | ".join(errors))


def build_record(path, media_type, filename):
    """Return a caption and SigLIP 2 image embedding record."""
    record = {"v": 3}
    description = filename

    if media_type == "Image":
        record["img"] = image_vector(path)
        if gemini_enabled():
            try:
                description = describe_image(path) or filename
            except Exception as exc:
                print(f"Optional image caption skipped: {exc!r}", flush=True)

    # Videos remain searchable by filename/description; no Gemini text vectors.
    return description, record


def load_record(raw):
    """Parse stored metadata safely; ignore legacy text-embedding records."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def search_media(query, rows):
    """Search images with SigLIP 2 and other media with keyword matching."""
    query = (query or "").strip()
    if not query:
        return []

    query_vector = siglip2_text_vector(query)
    words = [word for word in query.casefold().split() if len(word) > 2]
    scored = []

    for row in rows:
        searchable_text = f"{row['filename']} {row['description']}".casefold()
        keyword_match = bool(words) and any(word in searchable_text for word in words)
        semantic = 0.0

        if row["media_type"] == "Image":
            image_entry = load_record(row["embedding"]).get("img")
            if (
                image_entry
                and image_entry.get("model") == query_vector["model"]
                and image_entry.get("vec")
            ):
                semantic = cosine_similarity(query_vector["vec"], image_entry["vec"])

        min_score = float(os.getenv("SIGLIP2_TEXT_MIN_SCORE", "0.08"))
        if (row["media_type"] == "Image" and semantic >= min_score) or keyword_match:
            item = dict(row)
            item["similarity"] = round(semantic, 4)
            item["match_percent"] = round(max(0.0, semantic) * 100, 1)
            scored.append((semantic + (0.12 if keyword_match else 0.0), item))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:20]]
