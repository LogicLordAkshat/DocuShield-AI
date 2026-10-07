from __future__ import annotations

"""
Face Detector — detects AI-generated face anomalies on ID cards.
Migrated from document_forgery/backend/detectors/face_detector.py
Checks: face blur (AI = unnaturally smooth) + symmetry (AI = too perfect).
"""
import cv2
import numpy as np

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger


class FaceDetector(BaseDetector):
    """
    Detects AI-generated faces on ID documents using:
    1. Blur score (Laplacian variance) — AI faces are unnaturally smooth
    2. Facial symmetry — AI faces are often too perfectly symmetric
    """

    def get_name(self) -> str:
        return "face_anomaly"

    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run face anomaly detection"""
        try:
            flags = []
            evidence = {}

            # Convert RGB → BGR for OpenCV
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

            # Detect face using Haar cascade
            cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            face_cascade = cv2.CascadeClassifier(cascade_path)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

            # Filter out tiny false-positive faces (noise, stamps, table borders)
            img_h, img_w = gray.shape[:2]
            min_face_dim = max(50, int(min(img_h, img_w) * 0.05))  # At least 5% of image
            faces = [f for f in faces if f[2] >= min_face_dim and f[3] >= min_face_dim]

            if len(faces) == 0:
                evidence["face_found"] = False
                return self._create_result(
                    score=0.0,
                    flags=[],
                    confidence=0.0,
                    evidence=evidence
                )

            x, y, w, h = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            evidence["face_found"] = True
            evidence["face_bbox"] = [int(x), int(y), int(w), int(h)]

            if face_roi.size == 0:
                return self._create_result(score=30.0, flags=[], confidence=0.4, evidence=evidence)

            # --- 1. Blur analysis (Laplacian variance) ---
            variance = cv2.Laplacian(face_roi, cv2.CV_64F).var()
            evidence["laplacian_variance"] = float(variance)

            if variance < 80.0:
                blur_score = 0.85   # Very blurry = AI smooth face
                flags.append(f"Face is unnaturally smooth (Laplacian variance: {variance:.1f}) — typical of AI generation")
            elif variance < 150.0:
                blur_score = 0.60   # Somewhat blurry = warning
                flags.append(f"Face shows some smoothness (variance: {variance:.1f})")
            else:
                blur_score = 0.15   # Sharp, natural face

            # --- 2. Facial symmetry analysis ---
            left_half = face_roi[:, :w // 2]
            right_half = cv2.flip(face_roi[:, w // 2 + (w % 2):], 1)
            min_width = min(left_half.shape[1], right_half.shape[1])
            diff = cv2.absdiff(left_half[:, :min_width], right_half[:, :min_width])
            sym_anomaly = float(np.mean(diff))
            evidence["symmetry_diff"] = sym_anomaly

            if sym_anomaly < 2.0:
                symmetry_score = 0.75
                flags.append(f"Face is unnaturally symmetric (diff: {sym_anomaly:.2f}) — AI generation pattern")
            elif sym_anomaly > 70:
                symmetry_score = 0.65
                flags.append(f"Face shows severe asymmetry (diff: {sym_anomaly:.2f})")
            else:
                symmetry_score = 0.10

            # Weighted combination (same as original)
            face_anomaly_prob = (0.6 * blur_score) + (0.4 * symmetry_score)
            score = face_anomaly_prob * 100.0

            return self._create_result(
                score=score,
                flags=flags,
                confidence=0.75,
                evidence=evidence
            )

        except Exception as e:
            logger.error(f"Face detection failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
