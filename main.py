import asyncio
import io
import math
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from huggingface_hub.errors import HfHubError
from scipy.signal import resample_poly
from transformers import ASTFeatureExtractor, ASTForAudioClassification


BASE_DIR = Path(__file__).resolve().parent
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
SAMPLE_RATE = 16_000
WINDOW_SECONDS = 10
HOP_SECONDS = 5
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_DURATION_SECONDS = 120
MIN_PREDICTION_SCORE = 0.20

CATEGORIES = {
    "aplausos": {
        "label": "Aplausos",
        "matches": ("applause", "clapping"),
    },
    "conversacion": {
        "label": "Conversación",
        "matches": ("speech", "conversation", "narration", "monologue", "chatter"),
    },
    "risas": {
        "label": "Risas",
        "matches": ("laughter", "laugh", "giggle", "snicker", "chuckle"),
    },
    "musica": {
        "label": "Música",
        "matches": ("music", "musical instrument", "singing", "choir", "song"),
    },
}

app = FastAPI(title="Audio Pet")
_model_lock = threading.Lock()
_model: ASTForAudioClassification | None = None
_feature_extractor: ASTFeatureExtractor | None = None


def load_model() -> tuple[ASTFeatureExtractor, ASTForAudioClassification]:
    global _model, _feature_extractor

    with _model_lock:
        if _model is None or _feature_extractor is None:
            _feature_extractor = ASTFeatureExtractor.from_pretrained(MODEL_ID)
            _model = ASTForAudioClassification.from_pretrained(MODEL_ID)
            _model.eval()
        return _feature_extractor, _model


def _category_scores(class_scores: np.ndarray, labels: dict[int, str]) -> list[dict[str, Any]]:
    scores = []
    for key, category in CATEGORIES.items():
        matching = [
            (float(class_scores[index]), label)
            for index, label in labels.items()
            if any(term in label.lower() for term in category["matches"])
        ]
        score, evidence = max(matching, default=(0.0, ""))
        scores.append({
            "category": key,
            "label": category["label"],
            "score": round(score, 4),
            "evidence": evidence,
        })
    return sorted(scores, key=lambda item: item["score"], reverse=True)


def classify_waveform(waveform: np.ndarray, sample_rate: int) -> dict[str, Any]:
    feature_extractor, model = load_model()
    if sample_rate != SAMPLE_RATE:
        divisor = math.gcd(sample_rate, SAMPLE_RATE)
        waveform = resample_poly(
            waveform,
            SAMPLE_RATE // divisor,
            sample_rate // divisor,
        )

    window_samples = WINDOW_SECONDS * SAMPLE_RATE
    hop_samples = HOP_SECONDS * SAMPLE_RATE
    starts = list(range(0, max(1, len(waveform) - window_samples + 1), hop_samples))
    final_start = max(0, len(waveform) - window_samples)
    if starts[-1] != final_start:
        starts.append(final_start)

    all_scores = []
    with torch.inference_mode():
        for start in starts:
            chunk = waveform[start:start + window_samples]
            inputs = feature_extractor(
                chunk,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
            )
            logits = model(**inputs).logits[0]
            if model.config.problem_type == "single_label_classification":
                probabilities = torch.softmax(logits, dim=-1)
            else:
                probabilities = torch.sigmoid(logits)
            all_scores.append(probabilities.cpu().numpy())

    class_scores = np.max(np.stack(all_scores), axis=0)
    labels = {
        int(index): label
        for index, label in model.config.id2label.items()
    }
    categories = _category_scores(class_scores, labels)
    best = categories[0]
    prediction = None
    if best["score"] >= MIN_PREDICTION_SCORE:
        prediction = {
            "category": best["category"],
            "label": best["label"],
            "score": best["score"],
            "evidence": best["evidence"],
        }

    return {
        "prediction": prediction,
        "categories": categories,
        "duration_seconds": round(len(waveform) / SAMPLE_RATE, 2),
    }


@app.get("/")
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "index.html")


@app.get("/app.js")
def javascript() -> FileResponse:
    return FileResponse(BASE_DIR / "app.js", media_type="text/javascript")


@app.get("/styles.css")
def stylesheet() -> FileResponse:
    return FileResponse(BASE_DIR / "styles.css", media_type="text/css")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "model": MODEL_ID}


@app.post("/api/classify")
async def classify(audio: UploadFile = File(...)) -> dict[str, Any]:
    try:
        contents = await audio.read(MAX_UPLOAD_BYTES + 1)
    finally:
        await audio.close()

    if not contents:
        raise HTTPException(status_code=400, detail="El audio está vacío.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="El audio supera el límite de 25 MB.")
    if contents[:4] != b"RIFF" or contents[8:12] != b"WAVE":
        raise HTTPException(status_code=415, detail="Envía el audio en formato WAV.")

    try:
        audio_data, sample_rate = sf.read(
            io.BytesIO(contents),
            dtype="float32",
            always_2d=True,
        )
    except (RuntimeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="No se pudo leer el audio WAV.") from error

    if sample_rate <= 0 or audio_data.size == 0:
        raise HTTPException(status_code=400, detail="El audio no contiene muestras válidas.")
    duration = len(audio_data) / sample_rate
    if duration < 0.3:
        raise HTTPException(status_code=400, detail="El audio es demasiado corto.")
    if duration > MAX_DURATION_SECONDS:
        raise HTTPException(
            status_code=413,
            detail=f"El audio no puede superar {MAX_DURATION_SECONDS} segundos.",
        )

    mono = np.mean(audio_data, axis=1, dtype=np.float32)
    if not np.all(np.isfinite(mono)) or float(np.max(np.abs(mono))) < 1e-5:
        raise HTTPException(status_code=400, detail="El audio está vacío o es demasiado silencioso.")

    try:
        return await asyncio.to_thread(classify_waveform, mono, sample_rate)
    except (HfHubError, ImportError, OSError, RuntimeError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"No se pudo cargar o ejecutar el modelo de audio: {error}",
        ) from error
