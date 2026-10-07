"""
Custom exceptions for DocuShield AI Forensics Engine
"""


class DocuShieldException(Exception):
    """Base exception for all DocuShield errors"""
    pass


class InvalidFileTypeError(DocuShieldException):
    """Raised when file type is not supported"""
    pass


class FileTooLargeError(DocuShieldException):
    """Raised when uploaded file exceeds size limit"""
    pass


class ProcessingTimeoutError(DocuShieldException):
    """Raised when processing takes too long"""
    pass


class ModelLoadError(DocuShieldException):
    """Raised when ML model fails to load"""
    pass


class DetectorError(DocuShieldException):
    """Raised when a detector encounters an error during analysis"""
    pass


class InvalidImageError(DocuShieldException):
    """Raised when the input image is invalid or corrupted"""
    pass


class PDFProcessingError(DocuShieldException):
    """Raised when PDF processing fails"""
    pass
