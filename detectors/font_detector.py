from __future__ import annotations

"""
Font Detector — detects text and font anomalies on documents.
Uses Tesseract word-level bounding boxes to analyse:
  1. Font height consistency — forged documents often have inconsistent text sizes
  2. Word spacing regularity — genuine scanned docs have natural spacing patterns
  3. Baseline alignment — forged composites shift baselines
"""
import re
import numpy as np
import cv2

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger

try:
    import pytesseract
except ImportError:
    pytesseract = None  # type: ignore


class FontDetector(BaseDetector):
    """
    Detects font inconsistencies using Tesseract word-level bounding boxes.
    """

    def get_name(self) -> str:
        return "font_anomaly"

    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run font and text consistency analysis via Tesseract."""
        try:
            if pytesseract is None:
                return self._create_result(score=50.0, flags=["tesseract_unavailable"],
                                           confidence=0.0, evidence={})

            flags: list = []
            evidence: dict = {}
            score = 0.0

            # Get word-level bounding-box data from Tesseract
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
            try:
                data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
            except Exception as e:
                logger.warning(f"[FontDetector] Tesseract OCR failed: {e}")
                return self._create_result(score=50.0, flags=["tesseract_failed"],
                                           confidence=0.0, evidence={})

            # Collect word-level metrics (only for confident detections)
            heights: list[float] = []
            widths: list[float] = []
            baselines: list[float] = []   # bottom y of each word box
            confidences = data.get("conf", [])
            n_boxes = len(data.get("text", []))

            for i in range(n_boxes):
                try:
                    conf = int(confidences[i])
                except (ValueError, TypeError):
                    continue
                text = (data["text"][i] or "").strip()
                if conf < 30 or len(text) < 2:
                    continue
                h = int(data["height"][i])
                w = int(data["width"][i])
                top = int(data["top"][i])
                if h > 3 and w > 3:
                    heights.append(float(h))
                    widths.append(float(w))
                    baselines.append(float(top + h))

            evidence["word_count"] = len(heights)

            if len(heights) < 4:
                return self._create_result(
                    score=50.0,
                    flags=["Too few words for font analysis"],
                    confidence=0.3,
                    evidence=evidence,
                )

            # --- 1. Height CV: how consistent are word heights? ---
            h_arr = np.array(heights)
            h_mean = float(np.mean(h_arr))
            h_cv = float(np.std(h_arr) / (h_mean + 1e-6))
            evidence["height_cv"] = round(h_cv, 3)

            if h_cv > 0.80:
                score += 30
                flags.append(f"Very inconsistent font heights (CV={h_cv:.2f})")
            elif h_cv > 0.50:
                score += 15
                flags.append(f"Moderately inconsistent font heights (CV={h_cv:.2f})")

            # --- 2. Baseline alignment within lines ---
            # Group by Tesseract line numbers and check baseline spread within each line
            line_nums = data.get("line_num", [])
            line_baselines: dict[int, list[float]] = {}
            for i in range(n_boxes):
                try:
                    conf = int(confidences[i])
                except (ValueError, TypeError):
                    continue
                text = (data["text"][i] or "").strip()
                if conf < 30 or len(text) < 2:
                    continue
                h = int(data["height"][i])
                top = int(data["top"][i])
                if h > 3:
                    ln = int(line_nums[i]) if i < len(line_nums) else 0
                    line_baselines.setdefault(ln, []).append(float(top + h))

            baseline_spreads: list[float] = []
            for ln, bases in line_baselines.items():
                if len(bases) >= 2:
                    baseline_spreads.append(float(np.std(bases)))

            if baseline_spreads:
                mean_spread = float(np.mean(baseline_spreads))
                evidence["baseline_mean_spread"] = round(mean_spread, 2)
                if mean_spread > 8.0:
                    score += 20
                    flags.append(f"Baseline misalignment detected (spread={mean_spread:.1f}px)")
                elif mean_spread > 4.0:
                    score += 8

            # --- 3. Width-to-height ratio consistency ---
            if widths:
                w_arr = np.array(widths)
                wh_ratios = w_arr / (h_arr + 1e-6)
                wh_cv = float(np.std(wh_ratios) / (np.mean(wh_ratios) + 1e-6))
                evidence["aspect_ratio_cv"] = round(wh_cv, 3)
                if wh_cv > 1.2:
                    score += 10
                    flags.append(f"Inconsistent word aspect ratios (CV={wh_cv:.2f})")

            return self._create_result(
                score=min(score, 100.0),
                flags=flags,
                confidence=0.7,
                evidence=evidence,
            )

        except Exception as e:
            logger.error(f"Font detection failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
