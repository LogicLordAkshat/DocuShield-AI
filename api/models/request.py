"""
Pydantic request models
"""
from pydantic import BaseModel, Field, validator
from typing import Optional
from core.config import DocumentType


class AnalyzeRequest(BaseModel):
    """Request model for document analysis"""

    document: str = Field(
        ...,
        description="Base64 encoded document (PDF or image)",
        min_length=100,
    )

    document_type: DocumentType = Field(
        default=DocumentType.AUTO,
        description="Type of document to analyze. Use 'auto' for automatic detection.",
    )

    include_heatmap: bool = Field(
        default=True,
        description="Include visual heatmap in response",
    )

    include_bounding_boxes: bool = Field(
        default=True,
        description="Include bounding boxes for detected anomalies",
    )

    @validator("document")
    def validate_base64(cls, v):
        """Validate base64 encoding"""
        import base64
        try:
            base64.b64decode(v)
            return v
        except Exception:
            raise ValueError("Invalid base64 encoding")


class HealthCheckRequest(BaseModel):
    """Health check request (empty)"""
    pass
