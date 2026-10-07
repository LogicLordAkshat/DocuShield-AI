"""Core package initialization"""
from .config import settings, DocumentType, Verdict, Environment
from .exceptions import (
    DocuShieldException,
    InvalidFileTypeError,
    FileTooLargeError,
    ProcessingTimeoutError,
    ModelLoadError,
    DetectorError,
    InvalidImageError,
    PDFProcessingError,
)

__all__ = [
    "settings",
    "DocumentType",
    "Verdict",
    "Environment",
    "DocuShieldException",
    "InvalidFileTypeError",
    "FileTooLargeError",
    "ProcessingTimeoutError",
    "ModelLoadError",
    "DetectorError",
    "InvalidImageError",
    "PDFProcessingError",
]
