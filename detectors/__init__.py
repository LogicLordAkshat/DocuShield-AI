"""Detectors package"""
from .base import BaseDetector

__all__ = [
    "BaseDetector",
]


def get_all_detectors():
    """Get all available detector instances"""
    # Local imports to avoid importing heavy/optional dependencies at package import time.
    from .visual_forensics import VisualForensicsDetector
    from .metadata_analyzer import MetadataAnalyzer
    from .ocr_detector import OCRDetector
    from .structural_analyzer import StructuralAnalyzer
    from .cnn_detector import CNNDetector
    from .diffusion_detector import DiffusionDetector
    # AI-Generated ID Detection detectors (your feature)
    from .face_detector import FaceDetector
    from .font_detector import FontDetector
    from .layout_detector import LayoutDetector
    from .ai_metadata_detector import AIMetadataDetector
    from .qr_detector import QRDetector

    return {
        "visual_forensics": VisualForensicsDetector(),
        "metadata_analysis": MetadataAnalyzer(),
        "ocr_consistency": OCRDetector(),
        "structural_analysis": StructuralAnalyzer(),
        "cnn_detection": CNNDetector(),
        "diffusion_artifacts": DiffusionDetector(),
        # AI ID Detection (your feature)
        "face_detector": FaceDetector(),
        "font_detector": FontDetector(),
        "layout_detector": LayoutDetector(),
        "ai_metadata_detector": AIMetadataDetector(),
        "qr_detector": QRDetector(),
    }

