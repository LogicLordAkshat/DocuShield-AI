"""
Document analysis routes
"""
from fastapi import APIRouter, Request, UploadFile, File, Form, Depends
from fastapi.responses import JSONResponse
import asyncio
import base64
import time
import uuid
from typing import Optional, List

from api.models import AnalyzeRequest, AnalyzeResponse
from api.security import require_api_key
from core import settings, DocumentType, InvalidFileTypeError, FileTooLargeError
from services.document_processor import DocumentProcessor

router = APIRouter()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_document(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """
    Analyze a document for forgery detection (base64 input).

    - **document**: Base64 encoded document (PDF or image)
    - **document_type**: Type of document (auto, aadhaar, pan, bank_statement, medical, invoice, ...)
    - **include_heatmap**: Include visual heatmap in response
    - **include_bounding_boxes**: Include bounding boxes for anomalies

    Returns comprehensive forgery analysis with scores, verdict, and evidence.
    """
    start_time = time.time()
    request_id = str(uuid.uuid4())

    # Decode document
    try:
        document_bytes = base64.b64decode(analyze_request.document)
    except Exception as e:
        raise InvalidFileTypeError(f"Failed to decode base64 document: {e}")

    # Check file size
    file_size_mb = len(document_bytes) / (1024 * 1024)
    if file_size_mb > settings.max_file_size_mb:
        raise FileTooLargeError(
            f"File size ({file_size_mb:.2f}MB) exceeds maximum allowed size ({settings.max_file_size_mb}MB)"
        )

    # Process document
    processor = DocumentProcessor()
    result = await processor.process(
        document_bytes=document_bytes,
        document_type=analyze_request.document_type,
        include_heatmap=analyze_request.include_heatmap,
        include_bounding_boxes=analyze_request.include_bounding_boxes,
    )

    processing_time_ms = int((time.time() - start_time) * 1000)

    return AnalyzeResponse(
        request_id=request_id,
        document_type=result["document_type"],
        fraud_probability=result["fraud_probability"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        analysis=result["analysis"],
        processing_time_ms=processing_time_ms,
        message=result["message"],
    )


@router.post("/analyze/upload", response_model=AnalyzeResponse)
async def analyze_document_upload(
    request: Request,
    file: UploadFile = File(...),
    document_type: Optional[str] = Form("auto"),
    include_heatmap: Optional[bool] = Form(True),
    include_bounding_boxes: Optional[bool] = Form(True),
    _key: str = Depends(require_api_key),
):
    """
    Analyze a document via file upload (alternative to base64).

    - **file**: Document file (PDF or image)
    - **document_type**: Type of document
    - **include_heatmap**: Include visual heatmap
    - **include_bounding_boxes**: Include bounding boxes
    """
    # Filename-based document type hint
    if document_type == "auto" and file.filename:
        filename_lower = file.filename.lower()
        if "aadhaar" in filename_lower or "aadhar" in filename_lower:
            document_type = "aadhaar"
        elif "pan" in filename_lower:
            document_type = "pan"
        elif "bank" in filename_lower or "statement" in filename_lower:
            document_type = "bank_statement"
        elif "medical" in filename_lower or "report" in filename_lower:
            document_type = "medical"
        elif "invoice" in filename_lower or "bill" in filename_lower:
            document_type = "invoice"

    start_time = time.time()
    request_id = str(uuid.uuid4())

    document_bytes = await file.read()

    file_size_mb = len(document_bytes) / (1024 * 1024)
    if file_size_mb > settings.max_file_size_mb:
        raise FileTooLargeError(
            f"File size ({file_size_mb:.2f}MB) exceeds maximum allowed size ({settings.max_file_size_mb}MB)"
        )

    file_ext = file.filename.split(".")[-1].lower()
    if file_ext not in settings.allowed_extensions:
        raise InvalidFileTypeError(
            f"File type '{file_ext}' not supported. Allowed types: {settings.allowed_extensions}"
        )

    processor = DocumentProcessor()
    result = await processor.process(
        document_bytes=document_bytes,
        document_type=DocumentType(document_type),
        include_heatmap=include_heatmap,
        include_bounding_boxes=include_bounding_boxes,
    )

    processing_time_ms = int((time.time() - start_time) * 1000)

    return AnalyzeResponse(
        request_id=request_id,
        document_type=result["document_type"],
        fraud_probability=result["fraud_probability"],
        verdict=result["verdict"],
        confidence=result["confidence"],
        analysis=result["analysis"],
        processing_time_ms=processing_time_ms,
        message=result["message"],
    )


# ── Document-type shortcut endpoints ─────────────────────────────────────────

@router.post("/analyze/aadhaar", response_model=AnalyzeResponse)
async def analyze_aadhaar(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze Aadhaar card"""
    analyze_request.document_type = DocumentType.AADHAAR
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/pan", response_model=AnalyzeResponse)
async def analyze_pan(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze PAN card"""
    analyze_request.document_type = DocumentType.PAN
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/bank_statement", response_model=AnalyzeResponse)
async def analyze_bank_statement(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze bank statement"""
    analyze_request.document_type = DocumentType.BANK_STATEMENT
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/medical", response_model=AnalyzeResponse)
async def analyze_medical(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze medical document"""
    analyze_request.document_type = DocumentType.MEDICAL
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/invoice", response_model=AnalyzeResponse)
async def analyze_invoice(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze invoice"""
    analyze_request.document_type = DocumentType.INVOICE
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/legal", response_model=AnalyzeResponse)
async def analyze_legal(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze legal document — affidavits, contracts, deeds, court orders"""
    analyze_request.document_type = DocumentType.LEGAL
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/certificate", response_model=AnalyzeResponse)
async def analyze_certificate(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze certificate — birth, death, marriage, education certificates"""
    analyze_request.document_type = DocumentType.CERTIFICATE
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/passport", response_model=AnalyzeResponse)
async def analyze_passport(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze passport"""
    analyze_request.document_type = DocumentType.PASSPORT
    return await analyze_document(request, analyze_request, _key)


@router.post("/analyze/driving_license", response_model=AnalyzeResponse)
async def analyze_driving_license(
    request: Request,
    analyze_request: AnalyzeRequest,
    _key: str = Depends(require_api_key),
):
    """Analyze driving license"""
    analyze_request.document_type = DocumentType.DRIVING_LICENSE
    return await analyze_document(request, analyze_request, _key)


# ── Gemini Advanced AI Analysis ───────────────────────────────────────────────

@router.post("/analyze/gemini")
async def analyze_with_gemini_endpoint(
    request: Request,
    file: UploadFile = File(...),
    document_type: Optional[str] = Form("auto"),
    _key: str = Depends(require_api_key),
):
    """
    Analyze a document using Gemini Vision for deep AI-powered forgery detection.
    """
    from services.gemini_forgery_service import analyze_with_gemini

    start_time = time.time()
    request_id = str(uuid.uuid4())

    document_bytes = await file.read()

    file_size_mb = len(document_bytes) / (1024 * 1024)
    if file_size_mb > settings.max_file_size_mb:
        raise FileTooLargeError(
            f"File size ({file_size_mb:.2f}MB) exceeds maximum ({settings.max_file_size_mb}MB)"
        )

    file_ext = (file.filename or "").rsplit(".", 1)[-1].lower()
    if file_ext not in settings.allowed_extensions:
        raise InvalidFileTypeError(
            f"File type '{file_ext}' not supported. Allowed: {settings.allowed_extensions}"
        )

    try:
        result = await analyze_with_gemini(
            document_bytes=document_bytes,
            document_type=document_type or "auto",
            filename=file.filename or "",
        )
    except RuntimeError as e:
        return JSONResponse(
            status_code=503,
            content={
                "error": "GeminiUnavailable",
                "message": str(e),
                "request_id": request_id,
            },
        )

    processing_time_ms = int((time.time() - start_time) * 1000)

    return {
        "request_id": request_id,
        "document_type": result.get("document_type", document_type),
        "fraud_probability": result["fraud_probability"],
        "verdict": result["verdict"],
        "confidence": result["confidence"],
        "analysis": result["analysis"],
        "processing_time_ms": processing_time_ms,
        "message": result["message"],
        "gemini_reasoning": result.get("gemini_reasoning", ""),
        "gemini_key_evidence": result.get("gemini_key_evidence", []),
        "engine": "gemini",
    }


# ── Batch Multi-File Analysis ─────────────────────────────────────────────────

@router.post("/analyze/batch")
async def analyze_batch_upload(
    request: Request,
    files: List[UploadFile] = File(...),
    document_type: Optional[str] = Form("auto"),
    include_heatmap: Optional[bool] = Form(True),
    include_bounding_boxes: Optional[bool] = Form(True),
    _key: str = Depends(require_api_key),
):
    """
    Analyze multiple documents in a single request (max 10 files).
    """
    start_time = time.time()
    batch_id = str(uuid.uuid4())

    if not files:
        return JSONResponse(status_code=400, content={"error": "No files provided"})

    if len(files) > 10:
        return JSONResponse(status_code=400, content={"error": "Maximum 10 files per batch"})

    async def _process_one(upload_file: UploadFile) -> dict:
        file_start = time.time()
        request_id = str(uuid.uuid4())
        try:
            document_bytes = await upload_file.read()

            file_size_mb = len(document_bytes) / (1024 * 1024)
            if file_size_mb > settings.max_file_size_mb:
                return {
                    "request_id": request_id,
                    "filename": upload_file.filename,
                    "error": f"File too large ({file_size_mb:.1f}MB > {settings.max_file_size_mb}MB)",
                }

            file_ext = (upload_file.filename or "").rsplit(".", 1)[-1].lower()
            if file_ext not in settings.allowed_extensions:
                return {
                    "request_id": request_id,
                    "filename": upload_file.filename,
                    "error": f"Unsupported file type: .{file_ext}",
                }

            processor = DocumentProcessor()
            result = await processor.process(
                document_bytes=document_bytes,
                document_type=DocumentType(document_type),
                include_heatmap=include_heatmap,
                include_bounding_boxes=include_bounding_boxes,
            )

            processing_time_ms = int((time.time() - file_start) * 1000)
            return {
                "request_id": request_id,
                "filename": upload_file.filename,
                "document_type": result["document_type"].value
                    if hasattr(result["document_type"], "value") else result["document_type"],
                "fraud_probability": result["fraud_probability"],
                "verdict": result["verdict"].value
                    if hasattr(result["verdict"], "value") else result["verdict"],
                "confidence": result["confidence"],
                "analysis": result["analysis"],
                "processing_time_ms": processing_time_ms,
                "message": result["message"],
            }
        except Exception as e:
            return {
                "request_id": request_id,
                "filename": upload_file.filename,
                "error": str(e),
            }

    results = await asyncio.gather(*[_process_one(f) for f in files])

    total_ms = int((time.time() - start_time) * 1000)
    return {
        "batch_id": batch_id,
        "total_files": len(files),
        "processing_time_ms": total_ms,
        "results": list(results),
    }
