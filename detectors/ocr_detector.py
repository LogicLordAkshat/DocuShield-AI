"""
OCR Consistency Detector
Uses Tesseract to extract text, then scores the document on
text density, numeric richness, and structural keyword presence.
Forged documents often have garbled OCR, missing expected fields,
or unusual character distributions.
"""
import re
import numpy as np

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.image_utils import extract_text_from_image
from utils.logger import logger

# Keywords expected on genuine documents (Indian IDs, financial, legal, international)
_GENUINE_KEYWORDS = [
    # Indian documents
    "government", "india", "भारत", "uidai", "income tax", "pan",
    "date of birth", "dob", "name", "address", "signature",
    "account", "ifsc", "bank", "balance", "statement",
    "certificate", "issued", "valid", "authority",
    # Legal documents
    "affidavit", "notary", "court", "deed", "agreement", "contract",
    "witness", "sworn", "jurisdiction", "petition", "tribunal",
    "plaintiff", "defendant", "advocate", "solicitor", "barrister",
    "hereby", "whereas", "hereinafter", "pursuant", "provision",
    # FIR / Police documents
    "first information report", "fir", "police station", "complainant",
    "cognizable", "investigating officer", "accused", "offence",
    "crime number", "station house officer", "sho", "charge sheet",
    "ipc", "crpc", "bns", "occurrence", "incident",
    # Certificates
    "awarded", "conferred", "diploma", "degree", "registrar",
    "university", "board", "examination", "completion",
    # Passport / Driving license / International IDs
    "passport", "nationality", "expiry", "place of birth",
    "driving", "licence", "license", "transport", "vehicle",
    "date of issue", "valid until", "blood group",
    # UK-specific
    "united kingdom", "her majesty", "dvla", "hmrc",
    "national insurance", "nhs", "council",
    # General international
    "republic", "federal", "ministry", "department",
    "identification", "registration", "serial",
]

# Patterns that suggest a genuine document (regex)
_DATE_PATTERN    = re.compile(r"\b\d{2}[/-]\d{2}[/-]\d{4}\b|\b\d{4}[/-]\d{2}[/-]\d{2}\b")
_AADHAAR_PATTERN = re.compile(r"\b\d{4}\s\d{4}\s\d{4}\b")
_PAN_PATTERN     = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
_MOBILE_PATTERN  = re.compile(r"\b[6-9]\d{9}\b")
_PINCODE_PATTERN = re.compile(r"\b[1-9]\d{5}\b")
# International patterns
_PASSPORT_PATTERN = re.compile(r"\b[A-Z]{1}\d{7}\b")  # Indian passport
_MRZ_PATTERN      = re.compile(r"P[<\s][A-Z]{3}")      # Machine readable zone
_UK_NI_PATTERN    = re.compile(r"\b[A-Z]{2}\d{6}[A-Z]\b")  # UK National Insurance
_DL_PATTERN       = re.compile(r"\b(DL|dl)\s*[\-:]?\s*\d{2}")  # Indian DL


class OCRDetector(BaseDetector):
    """Detects text inconsistencies using OCR"""

    def get_name(self) -> str:
        return "ocr_consistency"

    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run OCR consistency check"""
        try:
            flags = []
            evidence = {}

            # Extract text using Tesseract
            ocr_text = extract_text_from_image(image)
            clean_text = ocr_text.lower().strip()
            evidence["ocr_text_length"] = len(clean_text)

            if not clean_text:
                # No text at all — very suspicious for an ID/financial doc
                return self._create_result(
                    score=60.0,
                    flags=["No text extracted from document — possible blank or image-only forgery"],
                    confidence=0.6,
                    evidence=evidence
                )

            score = 0.0

            # --- 1. Text density (chars per pixel-row is a proxy via char count) ---
            word_count = len(clean_text.split())
            evidence["word_count"] = word_count
            if word_count < 10:
                flags.append(f"Very low text density ({word_count} words) — suspicious for a document")
                score += 25

            # --- 2. Character distribution ---
            total = max(len(clean_text), 1)
            digit_ratio   = sum(c.isdigit()  for c in clean_text) / total
            letter_ratio  = sum(c.isalpha()  for c in clean_text) / total
            special_ratio = sum(not c.isalnum() and not c.isspace() for c in clean_text) / total

            evidence.update({"digit_ratio": round(digit_ratio, 3),
                              "letter_ratio": round(letter_ratio, 3),
                              "special_ratio": round(special_ratio, 3)})

            if digit_ratio > 0.55:
                flags.append(f"Unusually high digit ratio ({digit_ratio:.2f}) — possible number substitution")
                score += 20
            if special_ratio > 0.25:
                flags.append(f"High special-character ratio ({special_ratio:.2f}) — OCR garbage / altered text")
                score += 20

            # --- 3. Genuine keyword presence ---
            kw_hits = sum(1 for kw in _GENUINE_KEYWORDS if kw in clean_text)
            evidence["keyword_hits"] = kw_hits
            if kw_hits == 0 and word_count > 15:
                flags.append("No expected document keywords found — may be a fabricated document")
                score += 30
            elif kw_hits < 2 and word_count > 30:
                flags.append(f"Very few expected keywords ({kw_hits}) for document length")
                score += 15

            # --- 4. Structural pattern matching ---
            has_date    = bool(_DATE_PATTERN.search(ocr_text))
            has_aadhaar = bool(_AADHAAR_PATTERN.search(ocr_text))
            has_pan     = bool(_PAN_PATTERN.search(ocr_text))
            has_mobile  = bool(_MOBILE_PATTERN.search(ocr_text))
            has_pincode = bool(_PINCODE_PATTERN.search(ocr_text))
            has_passport = bool(_PASSPORT_PATTERN.search(ocr_text))
            has_mrz     = bool(_MRZ_PATTERN.search(ocr_text))
            has_uk_ni   = bool(_UK_NI_PATTERN.search(ocr_text))
            has_dl      = bool(_DL_PATTERN.search(ocr_text))
            evidence.update({"has_date": has_date, "has_aadhaar_pattern": has_aadhaar,
                              "has_pan_pattern": has_pan, "has_mobile": has_mobile,
                              "has_pincode": has_pincode, "has_passport": has_passport,
                              "has_mrz": has_mrz, "has_uk_ni": has_uk_ni,
                              "has_dl": has_dl})

            structural_hits = sum([has_date, has_aadhaar, has_pan, has_mobile,
                                   has_pincode, has_passport, has_mrz, has_uk_ni, has_dl])
            if structural_hits == 0 and word_count > 20:
                flags.append("No numeric patterns (date/ID/phone) found — atypical for genuine document")
                score += 20

            # --- 5. Line consistency (flag very long single lines = pasted text) ---
            lines = [l.strip() for l in ocr_text.splitlines() if l.strip()]
            if lines:
                avg_line_len = np.mean([len(l) for l in lines])
                evidence["avg_line_length"] = round(avg_line_len, 1)
                if avg_line_len > 120:
                    flags.append(f"Unusually long average line ({avg_line_len:.0f} chars) — possible reflowed text")
                    score += 15

            return self._create_result(
                score=min(score, 100.0),
                flags=flags,
                confidence=0.80,
                evidence=evidence
            )

        except Exception as e:
            logger.error(f"OCR detection failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={})
