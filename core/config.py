"""
Core configuration management for DocuShield AI Forensics Platform
"""
import os
from typing import Dict, Optional
from enum import Enum

try:
    from pydantic_settings import BaseSettings  # type: ignore
    _PYDANTIC_SETTINGS_AVAILABLE = True
except Exception:
    BaseSettings = object  # type: ignore
    _PYDANTIC_SETTINGS_AVAILABLE = False


class Environment(str, Enum):
    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"


class DocumentType(str, Enum):
    AUTO = "auto"
    AADHAAR = "aadhaar"
    PAN = "pan"
    BANK_STATEMENT = "bank_statement"
    MEDICAL = "medical"
    INVOICE = "invoice"
    LEGAL = "legal"
    CERTIFICATE = "certificate"
    PASSPORT = "passport"
    DRIVING_LICENSE = "driving_license"


class Verdict(str, Enum):
    AUTHENTIC = "AUTHENTIC"
    SUSPICIOUS = "SUSPICIOUS"
    FAKE = "FAKE"


class Settings(BaseSettings):
    """Application settings"""

    # Environment
    environment: Environment = Environment.DEVELOPMENT
    debug: bool = False
    log_level: str = "INFO"

    # API Configuration
    api_title: str = "DocuShield AI - Multi-Layer Document Forensics & Forgery Detection API"
    api_version: str = "2.0.0"
    api_prefix: str = "/api/v1"

    # CORS
    cors_origins: list[str] = ["*"]
    cors_allow_credentials: bool = True
    cors_allow_methods: list[str] = ["*"]
    cors_allow_headers: list[str] = ["*"]

    # File Upload
    max_file_size_mb: int = 10
    allowed_extensions: list[str] = ["pdf", "jpg", "jpeg", "png", "tiff", "bmp", "webp"]

    # Processing
    max_concurrent_detectors: int = 6
    processing_timeout_seconds: int = 25

    # Model Configuration
    model_cache_enabled: bool = True
    model_bucket: Optional[str] = None
    cnn_model_path: str = "models/forgery_cnn_model.pth"
    diffusion_model_path: str = "models/diffusion_detector_model.pth"

    # Scoring Thresholds
    threshold_fake: float = 51.0
    threshold_suspicious: float = 51.0

    # Detector Weights (default)
    detector_weights: Dict[str, float] = {
        "visual_forensics":    0.18,
        "cnn_detection":       0.08,
        "metadata_analysis":   0.12,
        "ocr_consistency":     0.15,
        "diffusion_artifacts": 0.10,
        "structural_analysis": 0.10,
        "qr_detector":         0.12,
        "font_anomaly":        0.08,
        "face_anomaly":        0.07,
    }

    # Document-specific weights
    aadhaar_weights: Dict[str, float] = {
        "visual_forensics":    0.20,
        "cnn_detection":       0.08,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.10,
        "ocr_consistency":     0.10,
        "diffusion_artifacts": 0.10,
        "qr_detector":         0.12,
        "font_anomaly":        0.08,
        "face_anomaly":        0.07,
    }

    pan_weights: Dict[str, float] = {
        "structural_analysis": 0.22,
        "visual_forensics":    0.18,
        "cnn_detection":       0.08,
        "ocr_consistency":     0.15,
        "metadata_analysis":   0.07,
        "diffusion_artifacts": 0.05,
        "qr_detector":         0.05,
        "font_anomaly":        0.12,
        "face_anomaly":        0.08,
    }

    bank_statement_weights: Dict[str, float] = {
        "ocr_consistency":     0.30,
        "visual_forensics":    0.20,
        "cnn_detection":       0.08,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.08,
        "diffusion_artifacts": 0.07,
        "qr_detector":         0.03,
        "font_anomaly":        0.07,
        "face_anomaly":        0.02,
    }

    medical_weights: Dict[str, float] = {
        "ocr_consistency":     0.25,
        "visual_forensics":    0.20,
        "cnn_detection":       0.08,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.08,
        "diffusion_artifacts": 0.07,
        "qr_detector":         0.05,
        "font_anomaly":        0.07,
        "face_anomaly":        0.05,
    }

    invoice_weights: Dict[str, float] = {
        "ocr_consistency":     0.28,
        "visual_forensics":    0.20,
        "cnn_detection":       0.08,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.08,
        "diffusion_artifacts": 0.07,
        "qr_detector":         0.05,
        "font_anomaly":        0.07,
        "face_anomaly":        0.02,
    }

    legal_weights: Dict[str, float] = {
        "structural_analysis": 0.30,
        "ocr_consistency":     0.25,
        "visual_forensics":    0.20,
        "font_anomaly":        0.10,
        "cnn_detection":       0.05,
        "metadata_analysis":   0.04,
        "diffusion_artifacts": 0.03,
        "qr_detector":         0.02,
        "face_anomaly":        0.01,
    }

    certificate_weights: Dict[str, float] = {
        "ocr_consistency":     0.22,
        "visual_forensics":    0.22,
        "cnn_detection":       0.08,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.08,
        "diffusion_artifacts": 0.07,
        "qr_detector":         0.05,
        "font_anomaly":        0.10,
        "face_anomaly":        0.03,
    }

    passport_weights: Dict[str, float] = {
        "visual_forensics":    0.20,
        "cnn_detection":       0.10,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.08,
        "ocr_consistency":     0.12,
        "diffusion_artifacts": 0.10,
        "qr_detector":         0.05,
        "font_anomaly":        0.08,
        "face_anomaly":        0.12,
    }

    driving_license_weights: Dict[str, float] = {
        "visual_forensics":    0.20,
        "cnn_detection":       0.08,
        "structural_analysis": 0.15,
        "metadata_analysis":   0.08,
        "ocr_consistency":     0.12,
        "diffusion_artifacts": 0.08,
        "qr_detector":         0.08,
        "font_anomaly":        0.10,
        "face_anomaly":        0.11,
    }

    # AWS Configuration
    aws_region: str = "us-east-1"
    s3_bucket: Optional[str] = None
    cloudwatch_namespace: str = "DocuShield"

    # Feature Flags
    enable_heatmap_generation: bool = True
    enable_bounding_boxes: bool = True
    enable_cnn_detection: bool = True
    enable_diffusion_detection: bool = True
    enable_qr_detection: bool = True
    enable_font_detection: bool = True
    enable_face_detection: bool = True

    # Ollama LLM Configuration (AI ID pipeline)
    ollama_enabled: bool = True
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    ollama_timeout_seconds: float = 60.0
    ollama_temperature: float = 0.1
    ollama_max_tokens: int = 256

    # LLM Routing Thresholds (AI ID pipeline)
    llm_confidence_threshold_low: float = 0.30
    llm_confidence_threshold_high: float = 0.70
    llm_fallback_strategy: str = "grey_zone_only"
    llm_use_shap_weighting: bool = True

    # Gemini API (AI ID pipeline)
    gemini_api_key: str = ""
    google_api_key: str = ""

    class Config:
        env_file = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"
        )
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"

    def get_weights_for_document_type(self, doc_type: DocumentType) -> Dict[str, float]:
        """Get detector weights for specific document type"""
        weight_map = {
            DocumentType.AADHAAR:        self.aadhaar_weights,
            DocumentType.PAN:            self.pan_weights,
            DocumentType.BANK_STATEMENT: self.bank_statement_weights,
            DocumentType.MEDICAL:        self.medical_weights,
            DocumentType.INVOICE:        self.invoice_weights,
            DocumentType.LEGAL:          self.legal_weights,
            DocumentType.CERTIFICATE:    self.certificate_weights,
            DocumentType.PASSPORT:       self.passport_weights,
            DocumentType.DRIVING_LICENSE: self.driving_license_weights,
        }
        return weight_map.get(doc_type, self.detector_weights)


try:
    if _PYDANTIC_SETTINGS_AVAILABLE:
        settings = Settings()  # type: ignore[call-arg]
    else:
        settings = Settings()  # type: ignore[call-arg]
except Exception as e:
    import logging
    logging.warning(
        f"[DocuShield] Malformed .env file or missing variables. Using defaults. Error: {e}"
    )
    try:
        class FallbackSettings(Settings):
            class Config:
                env_file = None
        settings = FallbackSettings()  # type: ignore[call-arg]
    except Exception:
        settings = Settings()  # type: ignore[call-arg]
