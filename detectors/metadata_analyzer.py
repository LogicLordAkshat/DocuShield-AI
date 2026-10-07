"""
Metadata Analyzer - Extract and analyze document/image metadata
"""
import io
import numpy as np
import cv2
from PIL import Image
from PIL.ExifTags import TAGS
from datetime import datetime

from detectors.base import BaseDetector
from api.models import DetectorResult
from core.constants import SUSPICIOUS_SOFTWARE
from utils.logger import logger


class MetadataAnalyzer(BaseDetector):
    """Analyzes image/document metadata and image-level forensics for forgery indicators"""
    
    def get_name(self) -> str:
        return "metadata_analysis"
    
    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Analyze metadata and image-level forensic statistics"""
        try:
            flags = []
            evidence = {}
            score = 0.0
            
            # Convert to PIL to extract EXIF
            pil_image = Image.fromarray(image)
            
            # Extract EXIF data
            exif_data = self._extract_exif(pil_image)
            evidence["exif"] = exif_data
            
            # Check for suspicious software
            software = exif_data.get("Software", "").lower()
            if any(sus in software for sus in SUSPICIOUS_SOFTWARE):
                flags.append(f"Suspicious editing software detected: {software}")
                score += 40
            
            # Check timestamps
            creation_time = exif_data.get("DateTime")
            modified_time = exif_data.get("DateTimeDigitized")
            
            if creation_time and modified_time:
                try:
                    ct = datetime.strptime(creation_time, "%Y:%m:%d %H:%M:%S")
                    mt = datetime.strptime(modified_time, "%Y:%m:%d %H:%M:%S")
                    time_diff = abs((mt - ct).total_seconds() / 3600)  # hours
                    
                    if time_diff > 1:
                        flags.append(f"Timestamp discrepancy: {time_diff:.1f} hours between creation and modification")
                        score += 25
                except Exception:
                    pass
            
            # ── Image-level forensic statistics ──────────────────────────────
            # These work even when EXIF is stripped, and produce varying signals
            img_score, img_flags, img_evidence = self._analyze_image_forensics(image)
            score += img_score
            flags.extend(img_flags)
            evidence.update(img_evidence)

            # Small penalty if EXIF stripped (but do NOT let this dominate)
            if not exif_data:
                score += 5
                flags.append("No EXIF metadata (may be stripped)")

            return self._create_result(
                score=min(score, 100.0),
                flags=flags,
                confidence=0.8,
                evidence=evidence
            )
            
        except Exception as e:
            logger.error(f"Metadata analysis failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={})

    def _analyze_image_forensics(self, image: np.ndarray) -> tuple:
        """
        Image forensics that don't rely on EXIF metadata.
        Returns (score, flags, evidence).

        Signals:
          1. JPEG blocking artifacts — over-recompressed / manipulated images have
             stronger intensity jumps at 8-pixel grid boundaries.
          2. Local noise sigma — genuine scanned docs have natural scan grain;
             digitally-created or heavily post-processed images are too clean.
          3. Compression efficiency — documents digitally fabricated from scratch
             tend to compress much smaller at q=95 than genuine scanned pages.
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
            h, w = gray.shape
            flags: list = []
            evidence: dict = {}
            score = 0.0

            # ─── 1. JPEG blocking artifact score ─────────────────────────
            # Compute mean row-to-row absolute differences, then compare the 
            # differences *at JPEG block boundaries (every 8th row)* vs interior rows.
            if h >= 32 and w >= 32:
                row_diffs = np.mean(np.abs(np.diff(gray, axis=0)), axis=1)   # shape h-1
                col_diffs = np.mean(np.abs(np.diff(gray, axis=1)), axis=0)   # shape w-1

                # Boundary mask: rows 7, 15, 23, … (0-indexed diff positions)
                r_boundary = np.zeros(len(row_diffs), dtype=bool)
                r_boundary[7::8] = True
                c_boundary = np.zeros(len(col_diffs), dtype=bool)
                c_boundary[7::8] = True

                r_bnd = np.mean(row_diffs[r_boundary]) if r_boundary.any() else 0.0
                r_int = np.mean(row_diffs[~r_boundary]) if (~r_boundary).any() else 1e-6
                c_bnd = np.mean(col_diffs[c_boundary]) if c_boundary.any() else 0.0
                c_int = np.mean(col_diffs[~c_boundary]) if (~c_boundary).any() else 1e-6

                blocking_ratio = (r_bnd / (r_int + 1e-6) + c_bnd / (c_int + 1e-6)) / 2.0
                evidence["blocking_ratio"] = round(float(blocking_ratio), 3)

                if blocking_ratio > 1.8:
                    score += 25
                    flags.append(f"Strong JPEG blocking artifacts (ratio={blocking_ratio:.2f})")
                elif blocking_ratio > 1.3:
                    score += 10
                    flags.append(f"Moderate JPEG blocking artifacts (ratio={blocking_ratio:.2f})")

            # ─── 2. Local noise sigma ─────────────────────────────────────
            # High-pass residual after Gaussian blur ≈ sensor/scan noise
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            noise_residual = gray - blurred
            noise_sigma = float(np.std(noise_residual))
            evidence["noise_sigma"] = round(noise_sigma, 3)

            if noise_sigma < 1.2:
                # Suspiciously clean — typical of digitally-fabricated PDFs converted to images
                score += 15
                flags.append(f"Unusually clean image (noise_sigma={noise_sigma:.2f}): may be digitally fabricated")
            elif noise_sigma > 12.0:
                # Very noisy — could indicate sub-quality scan or heavy manipulation
                score += 8
                flags.append(f"High noise level (sigma={noise_sigma:.2f})")

            # ─── 3. Compression efficiency ────────────────────────────────
            # Re-encode at q=95 and q=55; compute size ratios
            pil_img = Image.fromarray(image)
            raw_bytes = h * w * 3 + 1  # denominator avoids div-by-zero

            buf_hi = io.BytesIO()
            pil_img.save(buf_hi, format="JPEG", quality=95)
            ratio_hi = buf_hi.tell() / raw_bytes

            buf_lo = io.BytesIO()
            pil_img.save(buf_lo, format="JPEG", quality=55)
            ratio_lo = buf_lo.tell() / raw_bytes

            evidence["compress_ratio_q95"] = round(float(ratio_hi), 4)
            evidence["compress_ratio_q55"] = round(float(ratio_lo), 4)

            # Simple clean digital PDF pages are very compressible → tiny ratio_hi
            if ratio_hi < 0.015:
                score += 20
                flags.append(f"Extremely low compression ratio (q95={ratio_hi:.4f}): likely digitally created")
            elif ratio_hi < 0.04:
                score += 8
                flags.append(f"Low compression ratio (q95={ratio_hi:.4f})")

            # ─── 4. Colour channel balance ────────────────────────────────
            # Forged images pasted from different sources can skew one channel
            if image.ndim == 3 and image.shape[2] == 3:
                ch_means = image.mean(axis=(0, 1)).astype(float)
                ch_max_dev = float(np.max(np.abs(ch_means - ch_means.mean())))
                evidence["channel_imbalance"] = round(ch_max_dev, 2)
                if ch_max_dev > 30:
                    score += 10
                    flags.append(f"Strong colour channel imbalance ({ch_max_dev:.1f})")

            return score, flags, evidence

        except Exception as e:
            logger.warning(f"Image forensics analysis failed: {e}")
            return 0.0, [], {}

    def _extract_exif(self, pil_image: Image.Image) -> dict:
        """Extract EXIF data from PIL Image"""
        exif_data = {}
        try:
            exif = pil_image.getexif()
            if exif:
                for tag_id, value in exif.items():
                    tag = TAGS.get(tag_id, tag_id)
                    exif_data[tag] = str(value)
        except Exception:
            pass
        return exif_data
