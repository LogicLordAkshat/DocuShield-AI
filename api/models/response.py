"""
Pydantic response models
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime
from core.config import DocumentType, Verdict


class DetectorResult(BaseModel):
    """Result from individual detector"""
    score: float = Field(..., ge=0, le=100, description="Detector score (0-100)")
    flags: List[str] = Field(default_factory=list, description="List of detected issues")
    confidence: float = Field(..., ge=0, le=1, description="Confidence level (0-1)")
    evidence: Dict[str, Any] = Field(default_factory=dict, description="Supporting evidence")


class AnalysisResults(BaseModel):
    """Detailed analysis results from all detectors"""
    visual_forensics: DetectorResult
    metadata_analysis: DetectorResult
    ocr_consistency: DetectorResult
    cnn_detection: Optional[DetectorResult] = None
    diffusion_artifacts: Optional[DetectorResult] = None
    structural_analysis: DetectorResult


class AnalyzeResponse(BaseModel):
    """Response model for document analysis"""

    request_id: str = Field(..., description="Unique request identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Analysis timestamp")
    document_type: DocumentType = Field(..., description="Detected or specified document type")

    fraud_probability: float = Field(
        ...,
        ge=0,
        le=100,
        description="Overall fraud probability score (0-100)",
    )

    verdict: Verdict = Field(..., description="Final verdict: AUTHENTIC, SUSPICIOUS, or FAKE")

    confidence: float = Field(
        ...,
        ge=0,
        le=1,
        description="Confidence in the verdict (0-1)",
    )

    analysis: Dict[str, Any] = Field(..., description="Detailed analysis from each detector")

    processing_time_ms: int = Field(..., description="Total processing time in milliseconds")

    message: str = Field(..., description="Human-readable summary")

    class Config:
        json_schema_extra = {
            "example": {
                "request_id": "550e8400-e29b-41d4-a716-446655440000",
                "timestamp": "2026-03-19T10:30:00Z",
                "document_type": "aadhaar",
                "fraud_probability": 85.5,
                "verdict": "FAKE",
                "confidence": 0.92,
                "analysis": {
                    "visual_forensics": {
                        "score": 78.0,
                        "flags": ["High ELA variance in signature region"],
                        "confidence": 0.85,
                        "evidence": {},
                    },
                },
                "processing_time_ms": 2847,
                "message": "Document shows strong indicators of forgery.",
            }
        }


class ErrorResponse(BaseModel):
    """Error response model"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    request_id: Optional[str] = Field(None, description="Request ID if available")
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class HealthCheckResponse(BaseModel):
    """Health check response"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    detectors: Dict[str, bool] = Field(..., description="Detector availability")
