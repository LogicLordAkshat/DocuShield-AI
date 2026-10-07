"""
Health check routes
"""
from fastapi import APIRouter
from api.models import HealthCheckResponse
from core import settings

router = APIRouter()


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """
    Health check endpoint

    Returns service status and detector availability.
    """
    detectors_status = {}

    try:
        from detectors.visual_forensics import VisualForensicsDetector
        detectors_status["visual_forensics"] = True
    except Exception:
        detectors_status["visual_forensics"] = False

    try:
        from detectors.metadata_analyzer import MetadataAnalyzer
        detectors_status["metadata_analyzer"] = True
    except Exception:
        detectors_status["metadata_analyzer"] = False

    try:
        from detectors.ocr_detector import OCRDetector
        detectors_status["ocr_detector"] = True
    except Exception:
        detectors_status["ocr_detector"] = False

    try:
        from detectors.structural_analyzer import StructuralAnalyzer
        detectors_status["structural_analyzer"] = True
    except Exception:
        detectors_status["structural_analyzer"] = False

    if settings.enable_cnn_detection:
        try:
            from detectors.cnn_detector import CNNDetector
            detectors_status["cnn_detector"] = True
        except Exception:
            detectors_status["cnn_detector"] = False

    if settings.enable_diffusion_detection:
        try:
            from detectors.diffusion_detector import DiffusionDetector
            detectors_status["diffusion_detector"] = True
        except Exception:
            detectors_status["diffusion_detector"] = False

    return HealthCheckResponse(
        status="healthy",
        version=settings.api_version,
        detectors=detectors_status,
    )


@router.get("/health/live")
async def liveness():
    """Simple liveness check for load balancers"""
    return {"status": "alive"}


@router.get("/health/ready")
async def readiness():
    """Readiness check - ensures critical components are available"""
    try:
        from services.document_processor import DocumentProcessor  # noqa: F401
        return {"status": "ready"}
    except Exception as e:
        from fastapi.responses import JSONResponse
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "reason": str(e)},
        )
