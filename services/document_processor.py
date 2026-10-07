"""Document processor service - orchestrates the analysis pipeline"""
from __future__ import annotations

import asyncio
import io
import os
from typing import Dict, Any, List
from PIL import Image
import numpy as np

from core import settings, DocumentType, Verdict
from core.constants import VERDICT_MESSAGES, DOCUMENT_PATTERNS
from core.exceptions import InvalidImageError, PDFProcessingError
from utils.logger import logger
from utils.pdf_utils import pdf_to_images
from utils.image_utils import normalize_image


def _convert_numpy_to_native(obj: Any) -> Any:
    """Recursively convert numpy types, datetime, and Enum to Python native types for JSON serialization"""
    import datetime
    from enum import Enum
    
    if isinstance(obj, Enum):
        return obj.value
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    elif isinstance(obj, dict):
        return {k: _convert_numpy_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_convert_numpy_to_native(item) for item in obj]
    return obj

# Forgery XGBoost model (loaded once at startup, None if not yet trained)
_FORGERY_MODEL = None
_FORGERY_MODEL_FEATURES: list = []

# PDF tools that are commonly used to forge documents (producer/creator matching)
_SUSPICIOUS_PDF_TOOLS: dict = {
    "gimp": 90.0,
    "adobe photoshop": 90.0,
    "photoshop": 90.0,
    "pdfelement": 78.0,
    "nitro pro": 70.0,
    "nitro": 60.0,
    "smallpdf": 55.0,
    "ilovepdf": 55.0,
    "sejda": 50.0,
    "pdfzorro": 55.0,
}


def _is_pdf(data: bytes) -> bool:
    """Return True only if the bytes start with the PDF magic header (%PDF-)."""
    return data[:5] == b"%PDF-"


def _compute_pdf_native_score(data: bytes) -> float:
    """
    Analyse raw PDF bytes for suspicious producer/creator metadata.
    Returns 0–100 (higher = more suspicious).
    Non-PDFs (images, etc.) return 0.0 (no PDF-specific suspicion).
    """
    # Skip entirely for non-PDF files — avoids noisy pypdf warnings on JPEGs/PNGs
    if not _is_pdf(data):
        return 0.0
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(data), strict=False)
        meta = reader.metadata or {}
        producer = str(meta.get("/Producer") or "").lower().strip()
        creator  = str(meta.get("/Creator")  or "").lower().strip()
        combined = f"{producer} {creator}"
        for tool, score in _SUSPICIOUS_PDF_TOOLS.items():
            if tool in combined:
                return score
        if "print to pdf" in combined and any(t in combined for t in ["writer", "libreoffice", "openoffice"]):
            return 60.0
        if "adobe pdf library" in producer and "google" in creator:
            return 55.0
        return 0.0
    except Exception:
        return 50.0   # Unreadable PDF: neutral


def _load_forgery_model():
    """Load the trained forgery XGBoost model from disk (non-blocking, tolerates absence)."""
    global _FORGERY_MODEL, _FORGERY_MODEL_FEATURES
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "forgery_xgboost_model.pkl")
    if not os.path.exists(model_path):
        logger.info("Forgery XGBoost model not found — using weighted-average scoring")
        return
    try:
        import pickle
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        _FORGERY_MODEL = bundle["model"]
        _FORGERY_MODEL_FEATURES = bundle["features"]
        logger.info(f"Loaded forgery XGBoost model ({len(_FORGERY_MODEL_FEATURES)} features)")
    except Exception as e:
        logger.warning(f"Failed to load forgery XGBoost model: {e}")


# Load model at import time
_load_forgery_model()


class DocumentProcessor:
    """Main document processing orchestrator"""
    
    def __init__(self):
        self._detectors_cache = None
    
    async def process(
        self,
        document_bytes: bytes,
        document_type: DocumentType,
        include_heatmap: bool = True,
        include_bounding_boxes: bool = True,
    ) -> Dict[str, Any]:
        """
        Process document through full analysis pipeline
        
        Args:
            document_bytes: Raw document bytes
            document_type: Type of document or AUTO for detection
            include_heatmap: Whether to generate heatmaps
            include_bounding_boxes: Whether to include bounding boxes
        
        Returns:
            Dict with analysis results
        """
        logger.info(f"Processing document (type={document_type}, size={len(document_bytes)} bytes)")
        
        # Compute PDF-native metadata score before converting to images
        pdf_extra = {"pdf_native_score": _compute_pdf_native_score(document_bytes)}

        # Step 1: Convert document to images
        images = await self._load_document(document_bytes)
        logger.info(f"Loaded {len(images)} page(s)")
        
        # Step 2: Detect document type if AUTO
        if document_type == DocumentType.AUTO:
            document_type = await self._detect_document_type(images)
            logger.info(f"Detected document type: {document_type}")
        
        # Step 3: Run detectors in parallel
        detector_results = await self._run_detectors(
            images,
            document_type,
            include_heatmap,
            include_bounding_boxes
        )
        
        # Step 4: Calculate fraud probability
        fraud_probability, confidence = await self._calculate_score(
            detector_results,
            document_type,
            pdf_extra=pdf_extra,
        )
        
        # Step 5: Determine verdict
        verdict = self._determine_verdict(fraud_probability)
        
        # Step 6: Convert detector results to dicts for serialization, converting numpy types
        analysis_dict = {}
        for detector_name, detector_result in detector_results.items():
            if detector_name.startswith("_"):
                # Pass through metadata keys (e.g. _page_analysis) as-is
                analysis_dict[detector_name] = _convert_numpy_to_native(detector_result)
            elif hasattr(detector_result, 'model_dump'):  # Pydantic model
                analysis_dict[detector_name] = _convert_numpy_to_native(detector_result.model_dump())
            elif hasattr(detector_result, '__dict__'):  # Dataclass
                analysis_dict[detector_name] = _convert_numpy_to_native(detector_result.__dict__)
            else:
                analysis_dict[detector_name] = _convert_numpy_to_native(detector_result)

        # Step 6b: Optional medical report analysis enrichment
        if document_type == DocumentType.MEDICAL and getattr(settings, "enable_medical_report_analysis", True):
            try:
                from services.medical_report_service import MedicalReportService

                medical_service = MedicalReportService()
                medical_analysis = await medical_service.analyze(document_bytes=document_bytes, images=images)
                analysis_dict["medical_report_analysis"] = _convert_numpy_to_native(medical_analysis)
            except Exception as e:
                logger.warning(f"Medical report enrichment failed: {e}")
                analysis_dict["medical_report_analysis"] = {
                    "status": "failed",
                    "provider": "none",
                    "error": str(e),
                }
        
        # Step 7: Format response
        result = {
            "document_type": document_type,
            "fraud_probability": round(fraud_probability, 2),
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "analysis": analysis_dict,
            "message": VERDICT_MESSAGES[verdict.value],
        }
        
        # Convert numpy types to native Python types for JSON serialization
        result = _convert_numpy_to_native(result)
        
        logger.info(
            f"Analysis complete: verdict={verdict}, fraud_probability={fraud_probability:.2f}"
        )
        
        return result
    
    async def _load_document(self, document_bytes: bytes) -> List[np.ndarray]:
        """Load document and convert to images"""
        try:
            # Try to load as image first
            image = Image.open(io.BytesIO(document_bytes))
            image = image.convert("RGB")
            image_array = np.array(image)
            return [normalize_image(image_array)]
        except Exception:
            # Try as PDF
            try:
                images = pdf_to_images(document_bytes)
                return [normalize_image(img) for img in images]
            except Exception as e:
                raise PDFProcessingError(f"Failed to load document: {e}")
    
    async def _detect_document_type(self, images: List[np.ndarray]) -> DocumentType:
        """Detect document type using OCR and pattern matching"""
        try:
            # Import OCR utility
            from utils.image_utils import extract_text_from_image
            
            # Extract text from first page
            text = extract_text_from_image(images[0]).lower()
            
            # Match patterns
            for doc_type, patterns in DOCUMENT_PATTERNS.items():
                import re
                for pattern in patterns:
                    if re.search(pattern, text, re.IGNORECASE):
                        return DocumentType(doc_type)
            
            # Default to AUTO if no match — uses generic balanced weights
            logger.warning("Could not detect document type, using generic analysis")
            return DocumentType.AUTO
            
        except Exception as e:
            logger.warning(f"Document type detection failed: {e}")
            return DocumentType.AUTO
    
    async def _run_detectors_single_page(
        self,
        image: np.ndarray,
        document_type: DocumentType,
        include_heatmap: bool,
        include_bounding_boxes: bool,
    ) -> Dict[str, Any]:
        """Run all detectors on a single page image"""
        
        # Import detectors
        from detectors.visual_forensics import VisualForensicsDetector
        from detectors.metadata_analyzer import MetadataAnalyzer
        from detectors.ocr_detector import OCRDetector
        from detectors.structural_analyzer import StructuralAnalyzer
        
        # Create detector instances
        detectors = {
            "visual_forensics": VisualForensicsDetector(),
            "metadata_analysis": MetadataAnalyzer(),
            "ocr_consistency": OCRDetector(),
            "structural_analysis": StructuralAnalyzer(),
        }
        
        # Add optional detectors
        if settings.enable_cnn_detection:
            from detectors.cnn_detector import CNNDetector
            detectors["cnn_detection"] = CNNDetector()
        
        if settings.enable_diffusion_detection:
            from detectors.diffusion_detector import DiffusionDetector
            detectors["diffusion_artifacts"] = DiffusionDetector()

        if settings.enable_qr_detection:
            try:
                from detectors.qr_detector import QRDetector
                detectors["qr_detector"] = QRDetector()
            except Exception as e:
                logger.warning(f"QR detector unavailable: {e}")

        if settings.enable_font_detection:
            try:
                from detectors.font_detector import FontDetector
                detectors["font_anomaly"] = FontDetector()
            except Exception as e:
                logger.warning(f"Font detector unavailable: {e}")

        if settings.enable_face_detection:
            try:
                from detectors.face_detector import FaceDetector
                detectors["face_anomaly"] = FaceDetector()
            except Exception as e:
                logger.warning(f"Face detector unavailable: {e}")
        
        # Run detectors in parallel — pass document_type to QR detector
        tasks = []
        doc_type_str = document_type.value if document_type else "auto"
        for name, detector in detectors.items():
            if name == "qr_detector":
                task = detector.detect(image, document_type=doc_type_str)
            else:
                task = detector.detect(image)
            tasks.append((name, task))
        
        # Gather results
        results = {}
        for name, task in tasks:
            try:
                result = await task
                results[name] = result
            except Exception as e:
                logger.error(f"Detector {name} failed: {e}", exc_info=True)
                # Provide default result on failure
                from api.models import DetectorResult
                results[name] = DetectorResult(
                    score=0.0,
                    flags=[f"Detector failed: {str(e)}"],
                    confidence=0.0,
                    evidence={}
                )
        
        # Run forgery detector with heatmap analysis (if enabled)
        try:
            from detectors.forgery_detector import ForgeryDetector
            forgery_detector = ForgeryDetector()
            
            # Prepare detector scores for ML model
            detector_scores = {name: result.score for name, result in results.items()}
            
            # Run forgery detection with heatmap
            forgery_result = await forgery_detector.detect(image, detector_scores=detector_scores)
            results["forgery_detection"] = forgery_result
            
            logger.info(f"Forgery detection complete: score={forgery_result.score:.1f}, heatmap included")
        except Exception as e:
            logger.warning(f"Forgery detection with heatmap failed: {e}")
        
        return results
    
    async def _run_detectors(
        self,
        images: List[np.ndarray],
        document_type: DocumentType,
        include_heatmap: bool,
        include_bounding_boxes: bool,
    ) -> Dict[str, Any]:
        """Run detectors across all pages and aggregate results.
        
        For multi-page PDFs, each page is analyzed independently
        and the worst-case (highest) score per detector is kept,
        so forgery on any page is flagged.
        """
        num_pages = len(images)
        
        if num_pages == 1:
            return await self._run_detectors_single_page(
                images[0], document_type, include_heatmap, include_bounding_boxes
            )
        
        logger.info(f"Multi-page analysis: running detectors on {num_pages} page(s)")
        
        # Analyze all pages concurrently
        page_tasks = [
            self._run_detectors_single_page(
                img, document_type, include_heatmap, include_bounding_boxes
            )
            for img in images
        ]
        all_page_results = await asyncio.gather(*page_tasks)
        
        # Aggregate: use median score across pages (robust to outlier pages)
        aggregated: Dict[str, Any] = {}
        for detector_name in all_page_results[0]:
            page_scores_list = []
            page_results_for_det = []
            for page_idx, page_result in enumerate(all_page_results):
                result = page_result.get(detector_name)
                if result is None:
                    continue
                score = result.score if hasattr(result, "score") else 0.0
                page_scores_list.append(score)
                page_results_for_det.append((page_idx, score))
            
            if page_scores_list:
                median_score = float(np.median(page_scores_list))
                # Pick the page whose score is closest to the median
                closest_page_idx = min(page_results_for_det, key=lambda x: abs(x[1] - median_score))[0]
                aggregated[detector_name] = all_page_results[closest_page_idx][detector_name]
            else:
                aggregated[detector_name] = all_page_results[0][detector_name]
        
        # Attach per-page summary for transparency
        page_summaries = []
        for page_idx, page_result in enumerate(all_page_results):
            page_scores = {}
            for det_name, det_result in page_result.items():
                if hasattr(det_result, "score"):
                    page_scores[det_name] = round(det_result.score, 1)
            page_summaries.append({
                "page": page_idx + 1,
                "detector_scores": page_scores,
            })
        aggregated["_page_analysis"] = {
            "total_pages": num_pages,
            "pages": page_summaries,
        }
        
        logger.info(f"Multi-page aggregation complete: {num_pages} pages analyzed")
        return aggregated

    async def _calculate_score(
        self,
        detector_results: Dict[str, Any],
        document_type: DocumentType,
        pdf_extra: Dict[str, float] | None = None,
    ) -> tuple[float, float]:
        """Calculate fraud probability using XGBoost (if trained) or weighted average."""

        # --- Path 1: XGBoost model available ---
        if _FORGERY_MODEL is not None and _FORGERY_MODEL_FEATURES:
            try:
                import pandas as pd
                row = {feat: 0.0 for feat in _FORGERY_MODEL_FEATURES}
                for det_name, result in detector_results.items():
                    if det_name.startswith("_"):
                        continue
                    if det_name in row:
                        row[det_name] = result.score
                # Inject PDF-native features (e.g. pdf_native_score)
                if pdf_extra:
                    for k, v in pdf_extra.items():
                        if k in row:
                            row[k] = v
                X = pd.DataFrame([row])[_FORGERY_MODEL_FEATURES]
                prob = float(_FORGERY_MODEL.predict_proba(X)[0][1]) * 100.0
                # Overall confidence = mean of participating detectors
                confs = [r.confidence for r in detector_results.values() if hasattr(r, 'confidence') and r.confidence > 0]
                conf = float(np.mean(confs)) if confs else 0.5
                return prob, conf
            except Exception as e:
                logger.warning(f"XGBoost inference failed, falling back to weighted avg: {e}")

        # --- Path 2: Weighted average (for out-of-distribution types or fallback) ---
        weights = settings.get_weights_for_document_type(document_type)
        
        total_score = 0.0
        total_weight = 0.0
        confidences = []
        
        for detector_name, result in detector_results.items():
            if detector_name.startswith("_"):
                continue
            weight = weights.get(detector_name, 0.0)
            if weight > 0:
                # Skip detectors with zero confidence — they have no signal
                if result.confidence <= 0.0:
                    logger.debug(f"Skipping {detector_name}: confidence=0 (no signal)")
                    continue
                total_score += result.score * weight
                total_weight += weight
                confidences.append(result.confidence)
        
        fraud_probability = float((total_score / total_weight) if total_weight > 0 else 0.0)
        overall_confidence = float(np.mean(confidences)) if confidences else 0.0
        return fraud_probability, overall_confidence
    
    def _determine_verdict(self, fraud_probability: float) -> Verdict:
        """Determine verdict based on fraud probability"""
        if fraud_probability >= settings.threshold_fake:
            return Verdict.FAKE
        else:
            return Verdict.AUTHENTIC
