"""
FastAPI application — Main entry point for DocuShield AI Forensics Platform
"""
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core import settings, DocuShieldException
from api.routes import analyze, health, ai_analyze
from utils.logger import setup_logging

logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    logger.info("[START] DocuShield AI starting up...")
    logger.info(f"Environment: {settings.environment}")
    logger.info(f"Debug mode: {settings.debug}")

    if settings.model_cache_enabled:
        logger.info("Pre-loading ML models...")
        try:
            from detectors import get_all_detectors
            detectors = get_all_detectors()
            logger.info(f"[OK] Loaded {len(detectors)} detectors")
        except Exception as e:
            logger.warning(f"[WARN] Failed to pre-load models: {e}")

    logger.info("[OK] DocuShield AI ready")
    yield
    logger.info("[STOP] DocuShield AI shutting down...")


# Create FastAPI app
app = FastAPI(
    title=settings.api_title,
    version=settings.api_version,
    description=(
        "AI-Powered Document Forgery Detection API — "
        "Classic CV/ML pipeline + AI-Generated ID detection"
    ),
    lifespan=lifespan,
    # Swagger UI enabled only in debug / dev mode
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=settings.cors_allow_credentials,
    allow_methods=settings.cors_allow_methods,
    allow_headers=settings.cors_allow_headers,
)


# Request ID and timing middleware
@app.middleware("http")
async def add_request_metadata(request: Request, call_next):
    """Attach a request ID and processing time to every response"""
    import uuid

    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    request.state.start_time = time.time()

    response = await call_next(request)

    process_time = (time.time() - request.state.start_time) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = f"{process_time:.2f}ms"

    logger.info(
        "Request completed",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "process_time_ms": round(process_time, 2),
        },
    )

    return response


# ── Exception handlers ────────────────────────────────────────────────────────

@app.exception_handler(DocuShieldException)
async def docushield_exception_handler(request: Request, exc: DocuShieldException):
    """Handle DocuShield custom exceptions"""
    from api.models import ErrorResponse

    status_code_map = {
        "InvalidFileTypeError": 400,
        "FileTooLargeError": 413,
        "InvalidImageError": 400,
        "PDFProcessingError": 400,
        "ProcessingTimeoutError": 504,
        "ModelLoadError": 503,
        "DetectorError": 500,
    }

    error_type = exc.__class__.__name__
    status_code = status_code_map.get(error_type, 500)

    error_response = ErrorResponse(
        error=error_type,
        message=str(exc),
        request_id=getattr(request.state, "request_id", None),
    )

    logger.error(
        f"Application error: {error_type}: {exc}",
        extra={
            "error_type": error_type,
            "request_id": error_response.request_id,
        },
        exc_info=True,
    )

    return JSONResponse(
        status_code=status_code,
        content=error_response.model_dump(mode="json"),
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Credentials": "true",
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle all other exceptions"""
    from api.models import ErrorResponse

    error_response = ErrorResponse(
        error="InternalServerError",
        message="An unexpected error occurred",
        request_id=getattr(request.state, "request_id", None),
    )

    logger.exception(
        "Unhandled exception",
        extra={
            "error_type": exc.__class__.__name__,
            "request_id": error_response.request_id,
        },
    )

    return JSONResponse(
        status_code=500,
        content=error_response.model_dump(mode="json"),
        headers={
            "Access-Control-Allow-Origin": "*",
            "Access-Control-Allow-Credentials": "true",
        },
    )


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(health.router, tags=["Health"])

app.include_router(
    analyze.router,
    prefix=settings.api_prefix,
    tags=["Analysis"],
)

app.include_router(
    ai_analyze.router,
    prefix=settings.api_prefix,
    tags=["AI ID Detection"],
)


# ── Static UI Console ────────────────────────────────────────────────────────
ui_dir = PROJECT_ROOT / "ui"
if ui_dir.exists():
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import RedirectResponse

    app.mount("/console", StaticFiles(directory=str(ui_dir), html=True), name="console")

    @app.get("/ui")
    async def ui_redirect():
        return RedirectResponse(url="/console/")


@app.get("/")
async def root():
    """Service info"""
    return {
        "service": "DocuShield AI",
        "description": "Multi-Layer Document Forensics & Forgery Detection API",
        "version": settings.api_version,
        "status": "operational",
        "console_ui": "/console/",
        "docs": "/docs" if settings.debug else "disabled",
        "endpoints": {
            "console_ui": "/console/",
            "health": "/health",
            "analyze_base64": f"{settings.api_prefix}/analyze",
            "analyze_upload": f"{settings.api_prefix}/analyze/upload",
            "analyze_ai_id": f"{settings.api_prefix}/analyze-ai-id",
            "analyze_gemini": f"{settings.api_prefix}/analyze/gemini",
            "analyze_batch": f"{settings.api_prefix}/analyze/batch",
        },
    }


if __name__ == "__main__":
    import uvicorn
    import os

    reload_flag = os.getenv("UVICORN_RELOAD", "false").lower() == "true"
    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=9100,
        reload=reload_flag,
        log_level=settings.log_level.lower(),
    )
