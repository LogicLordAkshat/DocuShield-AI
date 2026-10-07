from __future__ import annotations

"""
QR Code Detector — detects if a QR code exists and is decodable.
AI-generated cards often have illegible or missing QR codes.
For document types that don't typically have QR codes (legal, certificates,
passports, etc.), absence of QR is NOT penalized.
"""
import cv2
import numpy as np

# Make pyzbar optional - requires system library zbar
try:
    from pyzbar.pyzbar import decode
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False
    decode = None

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger

# Document types where QR code presence is expected
_QR_EXPECTED_DOC_TYPES = {"aadhaar"}
# Document types where QR code MAY be present but absence is not suspicious
_QR_OPTIONAL_DOC_TYPES = {"pan", "bank_statement", "invoice", "driving_license"}
# Document types where QR code is typically NOT present (absence is normal)
_QR_NOT_EXPECTED_DOC_TYPES = {"legal", "certificate", "passport", "medical"}


class QRDetector(BaseDetector):
    """
    Detects QR codes in document images.
    Returns scores based on presence and decodability, adjusted for document type.
    """

    def get_name(self) -> str:
        return "qr_detector"

    async def detect(self, image: np.ndarray, document_type: str = "auto") -> DetectorResult:
        """Run QR code detection and decoding"""
        try:
            # Check if pyzbar is available
            if not PYZBAR_AVAILABLE:
                logger.warning("pyzbar not available - QR detection skipped. Install zbar: brew install zbar")
                return self._create_result(
                    score=0.0,  # Neutral score when unavailable
                    flags=["QR detection unavailable (pyzbar/zbar not installed)"],
                    confidence=0.0,
                    evidence={"qr_detector_available": False}
                )
            
            flags = []
            evidence = {}
            
            # Convert RGB (DocuShield format) to Grayscale for decoding
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Detect and decode QR codes
            qr_codes = decode(gray)
            
            qr_present = len(qr_codes) > 0
            qr_decodable = False
            qr_content = ""
            
            evidence["qr_present"] = 1 if qr_present else 0
            
            if qr_present:
                # We assume only one main QR code for Aadhaar/PAN
                qr = qr_codes[0]
                qr_content = qr.data.decode('utf-8', errors='ignore')
                qr_decodable = True
                evidence["qr_decodable"] = 1
                evidence["qr_content"] = qr_content
                
                # A decodable QR is a good sign
                score = 0.0
            else:
                evidence["qr_decodable"] = 0
                evidence["qr_content"] = ""
                
                # Penalise based on document type expectations
                doc_type_lower = document_type.lower() if document_type else "auto"
                if doc_type_lower in _QR_EXPECTED_DOC_TYPES:
                    # Aadhaar MUST have a QR — high suspicion
                    score = 60.0
                    flags.append("No decodable QR code found — expected for this document type")
                elif doc_type_lower in _QR_NOT_EXPECTED_DOC_TYPES:
                    # Legal docs, certificates, passports normally have no QR — no penalty
                    score = 0.0
                elif doc_type_lower in _QR_OPTIONAL_DOC_TYPES:
                    # Mild suspicion for PAN, invoices, etc.
                    score = 25.0
                    flags.append("No QR code found (optional for this document type)")
                else:
                    # Unknown/auto — mild suspicion, don't over-penalise
                    score = 20.0
                    flags.append("No QR code detected")

            return self._create_result(
                score=score,
                flags=flags,
                confidence=0.8,
                evidence=evidence
            )

        except Exception as e:
            logger.error(f"QR Detection failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
