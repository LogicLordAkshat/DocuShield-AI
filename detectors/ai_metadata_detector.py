from __future__ import annotations

"""
AI Metadata Detector — checks EXIF data for AI generation tool signatures.
Migrated from document_forgery/backend/detectors/metadata_detector.py
NOTE: Named 'ai_metadata_detector' to avoid clashing with the OTHER INTERN's
existing metadata_analyzer.py which does general EXIF/timestamp forensics.
This detector specifically looks for AI tool signatures like:
  Midjourney, DALL-E, Stable Diffusion, ComfyUI in EXIF software fields.
"""
import io
import numpy as np
from PIL import Image

from detectors.base import BaseDetector
from utils.logger import logger

# AI generation tool signatures to look for in EXIF
_AI_KEYWORDS = [
    'midjourney', 'dall-e', 'stable diffusion', 'comfyui',
    'automatic1111', 'invokeai', 'dreamstudio', 'leonardo'
]

# EXIF tag 305 = Software
_SOFTWARE_TAG = 305


class AIMetadataDetector(BaseDetector):
    """
    Detects AI generation tool signatures in image EXIF metadata.
    Separate from the other intern's MetadataAnalyzer which checks timestamps
    and editing software for general forgery detection.
    This one specifically targets AI generation tool keywords.
    """

    def get_name(self) -> str:
        return "ai_metadata"

    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Check EXIF for AI tool signatures"""
        try:
            flags = []
            evidence = {}

            # Convert numpy array back to PIL to attempt EXIF extraction
            # Note: EXIF is typically stripped when image is loaded as numpy array.
            # This detector will work best when called with original file bytes.
            # When called via numpy array (standard DocuShield pipeline), it returns neutral score.
            try:
                pil_img = Image.fromarray(image)
                exif = pil_img.getexif()

                if not exif:
                    evidence["exif_found"] = False
                    # Neutral-suspicious: missing EXIF could be AI (diffusion files often strip EXIF)
                    return self._create_result(
                        score=40.0,
                        flags=["No EXIF metadata found — could indicate AI generation or WhatsApp compression"],
                        confidence=0.5,
                        evidence=evidence
                    )

                software = str(exif.get(_SOFTWARE_TAG, "")).lower()
                evidence["exif_software"] = software
                evidence["exif_found"] = True

                if any(kw in software for kw in _AI_KEYWORDS):
                    flags.append(f"AI generation tool detected in EXIF: '{software}'")
                    return self._create_result(
                        score=100.0,
                        flags=flags,
                        confidence=1.0,
                        evidence=evidence
                    )

                # EXIF found but no AI keywords
                return self._create_result(
                    score=20.0,
                    flags=[],
                    confidence=0.9,
                    evidence=evidence
                )

            except Exception as exif_error:
                evidence["exif_error"] = str(exif_error)
                return self._create_result(
                    score=40.0,
                    flags=[],
                    confidence=0.4,
                    evidence=evidence
                )

        except Exception as e:
            logger.error(f"AI metadata detection failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
