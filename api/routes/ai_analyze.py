"""
AI-Generated ID Card Detection route — POST /api/v1/analyze-ai-id

Orchestrates: Feature Extraction → XGBoost → Confidence Router → LLM (if needed)
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import time
import json
import pickle

import numpy as np
from fastapi import APIRouter, File, UploadFile, HTTPException, Request, Depends
from fastapi.responses import JSONResponse
from PIL import Image
import cv2
import pandas as pd

from api.security import require_api_key
from utils.logger import logger
from utils.pdf_utils import pdf_to_images
from services.feature_extractor import FeatureExtractor
from services.router import ConfidenceRouter
from services.llm_service import LLMService
from detectors.visual_forensics import VisualForensicsDetector
from core.config import settings

router = APIRouter()

_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".pdf"}

# ── Singleton services (initialised once at module load) ──────────────────────
_visual_detector = VisualForensicsDetector()
_extractor = FeatureExtractor()
_router = ConfidenceRouter(
    low_threshold=settings.llm_confidence_threshold_low,
    high_threshold=settings.llm_confidence_threshold_high,
)
_llm = (
    LLMService(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        timeout_sec=settings.ollama_timeout_seconds,
    )
    if settings.ollama_enabled
    else None
)

# ── Load XGBoost model ────────────────────────────────────────────────────────
_MODEL_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "xgboost_model.pkl")
)
_TOP_FEATURES_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "shap_top_features.json")
)
_xgb_model = None
_xgb_meta = None
_top_features: list = []

try:
    if os.path.exists(_MODEL_PATH):
        with open(_MODEL_PATH, "rb") as f:
            loaded = pickle.load(f)
        if isinstance(loaded, dict) and "model" in loaded:
            _xgb_model = loaded.get("model")
            _xgb_meta = loaded
        else:
            _xgb_model = loaded
        logger.info("[AI-ID] XGBoost model loaded successfully.")
    else:
        logger.warning(f"[AI-ID] XGBoost model not found at {_MODEL_PATH}. Using fallback scoring.")
except Exception as e:
    logger.error(f"[AI-ID] Failed to load XGBoost model: {e}")

try:
    if os.path.exists(_TOP_FEATURES_PATH):
        with open(_TOP_FEATURES_PATH, "r", encoding="utf-8") as f:
            _top_features = json.load(f) or []
except Exception:
    _top_features = []


# ── Helpers ───────────────────────────────────────────────────────────────────

def _ndarray_to_b64(img: np.ndarray) -> str:
    """Encode a numpy image (BGR or RGB) as a base64 PNG string."""
    try:
        pil = Image.fromarray(img)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()
    except Exception:
        return ""


def _fft_heatmap(image: np.ndarray) -> str:
    """Generate a JET-colourmap heatmap of the FFT magnitude spectrum."""
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
        f = np.fft.fft2(gray.astype(np.float32))
        fshift = np.fft.fftshift(f)
        magnitude = 20 * np.log(np.abs(fshift) + 1e-6)
        mag_norm = np.zeros_like(magnitude, dtype=np.float32)
        cv2.normalize(magnitude, mag_norm, 0, 255, cv2.NORM_MINMAX)
        mag_norm = mag_norm.astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        return _ndarray_to_b64(heatmap_rgb)
    except Exception as e:
        logger.warning(f"[AI-ID] FFT heatmap generation failed: {e}")
        return ""


def _align_feature_vector(feature_vector: pd.DataFrame) -> pd.DataFrame:
    """Align feature vector to training-time column order."""
    training_features = None
    if _xgb_meta and isinstance(_xgb_meta, dict):
        training_features = _xgb_meta.get("features")
    if training_features:
        feature_vector = feature_vector.reindex(columns=training_features, fill_value=0.0)
    elif hasattr(_xgb_model, "feature_names_in_"):
        feature_vector = feature_vector.reindex(
            columns=list(_xgb_model.feature_names_in_), fill_value=0.0
        )
    # Drop raw CNN embedding columns excluded during training
    if _xgb_meta and _xgb_meta.get("drop_cnn", True) and training_features is None:
        cnn_cols = [c for c in feature_vector.columns if c.startswith("cnn_feat_")]
        feature_vector = feature_vector.drop(columns=cnn_cols, errors="ignore")
    return feature_vector.replace([float("inf"), float("-inf")], 0.0).fillna(0.0)


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post("/analyze-ai-id")
async def analyze_ai_id(
    file: UploadFile = File(...),
    request: Request = None,
    _key: str = Depends(require_api_key),
):
    """
    AI-Generated ID Card Detection pipeline.

    Orchestrates:
      1. Feature Extraction (all detectors)
      2. XGBoost Prediction
      3. Confidence Router
      4. LLM verification (only in grey zone 30–70%)

    Returns verdict, confidence, SHAP features, and visual heatmaps.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in _ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'")

    try:
        t0 = time.perf_counter()
        content = await file.read()

        # Decode to image(s)
        images: list[np.ndarray] = []
        if ext == ".pdf":
            images = pdf_to_images(content)
        else:
            pil_img = Image.open(io.BytesIO(content))
            images = [np.array(pil_img.convert("RGB"))]

        if not images:
            raise HTTPException(status_code=422, detail="No image could be extracted.")

        # For multi-page PDFs, pick the page with the highest AI probability
        best_page_idx = 0
        if len(images) > 1:
            logger.info(f"[AI-ID] Multi-page PDF: scanning {len(images)} pages")
            page_probs = []
            for pidx, page_img in enumerate(images):
                try:
                    page_features = await _extractor.extract_features(page_img)
                    if _xgb_model:
                        pf_vector = _align_feature_vector(pd.DataFrame([page_features]))
                        prob = float(_xgb_model.predict_proba(pf_vector)[0][1])
                    else:
                        prob = 0.5
                    page_probs.append(prob)
                    logger.info(f"[AI-ID] Page {pidx + 1}: ai_probability={prob:.3f}")
                except Exception as e:
                    logger.warning(f"[AI-ID] Page {pidx + 1} scan failed: {e}")
                    page_probs.append(0.0)
            best_page_idx = int(np.argmax(page_probs))
            logger.info(
                f"[AI-ID] Using page {best_page_idx + 1} "
                f"(highest AI prob: {page_probs[best_page_idx]:.3f})"
            )

        image = images[best_page_idx]

        # 1. Feature Extraction + ELA heatmap — run concurrently
        t_feat0 = time.perf_counter()
        features, visual_result = await asyncio.gather(
            _extractor.extract_features(image),
            _visual_detector.detect(image),
        )
        feat_ms = int((time.perf_counter() - t_feat0) * 1000)

        _evidence = (
            visual_result.evidence
            if isinstance(visual_result.evidence, dict)
            else dict(visual_result.evidence)
        )
        ela_heatmap_b64: str = _evidence.get("ela_heatmap_base64", "")
        fft_heatmap_b64: str = _fft_heatmap(image)

        # 2. XGBoost Prediction
        ml_probability = 0.5
        feature_vector = None
        if _xgb_model:
            feature_vector = _align_feature_vector(pd.DataFrame([features]))
            ml_probability = float(_xgb_model.predict_proba(feature_vector)[0][1])

        # 3. SHAP contributions
        shap_top5: list = []
        if _xgb_model and feature_vector is not None:
            try:
                import xgboost as xgb
                booster = (
                    _xgb_model.get_booster()
                    if hasattr(_xgb_model, "get_booster")
                    else _xgb_model
                )
                dmat = xgb.DMatrix(feature_vector.values)
                contribs = booster.predict(dmat, pred_contribs=True)
                shap_row = contribs[0][:-1]
                feat_names = list(feature_vector.columns)
                is_authentic_pred = ml_probability < 0.5
                if is_authentic_pred:
                    pairs = sorted(zip(feat_names, shap_row), key=lambda x: x[1])[:5]
                else:
                    pairs = sorted(zip(feat_names, shap_row), key=lambda x: -x[1])[:5]
                shap_top5 = [
                    {
                        "feature": str(fn),
                        "shap": round(float(sv), 4),
                        "value": float(features.get(fn, 0)),
                    }
                    for fn, sv in pairs
                ]
                logger.info(
                    f"[AI-ID] SHAP computed. Top feature: {pairs[0][0]} = {pairs[0][1]:.4f}"
                )
            except Exception as e:
                logger.warning(f"[AI-ID] SHAP contrib failed, using global importances: {e}")
                src = _top_features or []
                if not src and hasattr(_xgb_model, "feature_importances_"):
                    names = list(getattr(_xgb_model, "feature_names_in_", feature_vector.columns))
                    importances = list(_xgb_model.feature_importances_)
                    src = [
                        {"feature": k, "importance": float(v)}
                        for k, v in zip(names, importances)
                    ]
                for item in (src or [])[:5]:
                    fn = str(item.get("feature", ""))
                    shap_top5.append({
                        "feature": fn,
                        "shap": float(item.get("importance", 0.0)),
                        "value": float(features.get(fn, 0)),
                    })

        # 4. Confidence Routing
        routing_verdict, llm_needed = _router.route(features, ml_probability)

        llm_reasoning = ""
        final_verdict = routing_verdict
        confidence = ml_probability if not llm_needed else 0.5
        confidence_source = "ml" if not llm_needed else "router"
        llm_ms = 0

        # 5. LLM Verification (only in grey zone)
        llm_available = False
        if llm_needed and _llm is not None:
            t_llm0 = time.perf_counter()
            logger.info(
                f"[AI-ID] LLM verification needed (ML prob={ml_probability:.3f}). "
                f"Calling {_llm.model}..."
            )
            try:
                llm_verdict, llm_confidence, llm_reasoning = await _llm.analyze_document(
                    image,
                    features,
                    mode="feature_injected",
                    ml_probability=ml_probability,
                    top_features=shap_top5,
                )
                llm_ms = int((time.perf_counter() - t_llm0) * 1000)

                if llm_verdict == "ERROR":
                    logger.warning(f"[AI-ID] LLM unavailable: {llm_reasoning}")
                    final_verdict = "AI_GENERATED" if ml_probability >= 0.5 else "AUTHENTIC"
                    confidence = ml_probability
                    confidence_source = "ml_fallback"
                else:
                    logger.info(
                        f"[AI-ID] LLM verdict: {llm_verdict} "
                        f"(confidence={llm_confidence:.3f}) in {llm_ms}ms"
                    )
                    llm_available = True
                    final_verdict = llm_verdict
                    confidence = float(llm_confidence)
                    confidence_source = "llm"
            except Exception as e:
                llm_ms = int((time.perf_counter() - t_llm0) * 1000)
                logger.error(f"[AI-ID] LLM exception after {llm_ms}ms: {e}", exc_info=True)
                final_verdict = "AI_GENERATED" if ml_probability >= 0.5 else "AUTHENTIC"
                confidence = ml_probability
                confidence_source = "ml_fallback_exception"

        elif llm_needed and _llm is None:
            logger.warning("[AI-ID] LLM verification needed but Ollama is disabled in config")
            final_verdict = "AI_GENERATED" if ml_probability >= 0.5 else "AUTHENTIC"
            confidence = ml_probability
            confidence_source = "ml_fallback_disabled"

        total_ms = int((time.perf_counter() - t0) * 1000)

        return JSONResponse(content={
            "filename": file.filename,
            "ai_probability": round(float(ml_probability), 3),
            "verdict": final_verdict,
            "confidence": round(float(confidence), 3),
            "llm_used": llm_available,
            "llm_reasoning": llm_reasoning,
            "shap_top5": shap_top5,
            "signals": {
                k: round(float(v), 4)
                for k, v in features.items()
                if not k.startswith("cnn_feat_")
            },
            "heatmaps": {
                "fft": fft_heatmap_b64,
                "ela": ela_heatmap_b64,
            },
            "analysis": {
                "router_decision": routing_verdict,
                "ml_used": bool(_xgb_model),
                "confidence_source": confidence_source,
                "pages_analyzed": len(images),
                "page_used": best_page_idx + 1,
                "timings_ms": {
                    "feature_extraction": feat_ms,
                    "llm": llm_ms,
                    "total": total_ms,
                },
            },
        })

    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"[AI-ID] Pipeline error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")
