from __future__ import annotations

"""
Layout Detector — detects structural anomalies on AI-generated ID cards.
Migrated from document_forgery/backend/detectors/layout_detector.py
Uses Canny edge detection + contour analysis to check if the document
has the expected rectangular structure of a real ID card.
"""
import cv2
import numpy as np

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger


class LayoutDetector(BaseDetector):
    """
    Detects AI-generated layout anomalies:
    - Real IDs have clear rectangular structures (card boundary, photo box, QR box)
    - AI-generated IDs often have chaotic layouts or missing structured regions
    """

    def get_name(self) -> str:
        return "layout_anomaly"

    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run layout structure analysis"""
        try:
            flags = []
            evidence = {}

            # Convert RGB → BGR → Grayscale
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            # Canny edge detection
            edges = cv2.Canny(gray, 50, 150)

            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            rect_count = 0
            total_area = 0

            for cnt in contours:
                approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
                if len(approx) == 4:
                    x, y, w, h = cv2.boundingRect(approx)
                    if w > 40 and h > 40:
                        rect_count += 1
                        total_area += w * h

            height, width = gray.shape
            image_area = height * width
            evidence["rect_count"] = rect_count
            evidence["image_area"] = int(image_area)

            # Scoring logic (same as original)
            if rect_count < 1:
                layout_anomaly_score = 0.85
                flags.append("No rectangular structures found — AI typically fails to generate clear geometric boundaries")
            elif rect_count > 15:
                layout_anomaly_score = 0.65
                flags.append(f"Too many chaotic rectangles ({rect_count}) — hallucinated elements pattern")
            else:
                coverage = total_area / image_area if image_area > 0 else 0
                evidence["rect_coverage"] = float(coverage)
                if coverage > 0.15:
                    layout_anomaly_score = 0.15  # Good solid structure
                else:
                    layout_anomaly_score = 0.65
                    flags.append(f"Weak document geometry (coverage: {coverage:.2f}) — sparse structure suspicious")

            score = layout_anomaly_score * 100.0

            return self._create_result(
                score=score,
                flags=flags,
                confidence=0.70,
                evidence=evidence
            )

        except Exception as e:
            logger.error(f"Layout detection failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
