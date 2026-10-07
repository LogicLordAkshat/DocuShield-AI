"""
Structural Analyzer - Validate document structure and layout
"""
import cv2
import numpy as np

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger


class StructuralAnalyzer(BaseDetector):
    """Analyzes document structure and layout"""
    
    def get_name(self) -> str:
        return "structural_analysis"
    
    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Analyze document structure"""
        try:
            flags = []
            evidence = {}
            score = 0.0
            
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # 1. Detect text regions using connected components
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Find contours (text regions)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Analyze contour properties
            contour_count = len(contours)
            evidence["contour_count"] = contour_count
            if contour_count > 1500:
                # Extreme number of regions = image manipulation artifacts
                flags.append(f"Excessive text regions detected: {contour_count}")
                score += 25
            elif contour_count > 1000:
                flags.append(f"Unusually high region count: {contour_count}")
                score += 10
            
            # 2. Check for horizontal/vertical alignment
            alignments = self._check_alignment(contours)
            misalignment = alignments["misalignment_score"]
            evidence["misalignment_score"] = misalignment
            if misalignment > 0.70:
                flags.append(f"Severe text misalignment (score: {misalignment:.2f})")
                score += 30
            elif misalignment > 0.55:
                flags.append(f"Moderate text misalignment (score: {misalignment:.2f})")
                score += 15
            
            # 3. Check for font size consistency
            if contours:
                heights = [cv2.boundingRect(c)[3] for c in contours if cv2.contourArea(c) > 50]
                if heights:
                    height_variance = np.std(heights) / np.mean(heights) if np.mean(heights) > 0 else 0
                    evidence["height_cv"] = round(height_variance, 3)
                    if height_variance > 1.0:
                        flags.append(f"Very inconsistent font sizes (cv={height_variance:.2f})")
                        score += 30
                    elif height_variance > 0.80:
                        flags.append(f"Inconsistent font sizes (cv={height_variance:.2f})")
                        score += 15
            
            return self._create_result(
                score=min(score, 100.0),
                flags=flags,
                confidence=0.7,
                evidence=evidence
            )
            
        except Exception as e:
            logger.error(f"Structural analysis failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={})
    
    def _check_alignment(self, contours) -> dict:
        """Check horizontal/vertical alignment of text regions"""
        if len(contours) < 2:
            return {"misalignment_score": 0.0}
        
        # Extract center points
        centers = []
        for contour in contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                centers.append((cx, cy))
        
        # Calculate alignment variance
        if not centers:
            return {"misalignment_score": 0.0}
        
        y_coords = [c[1] for c in centers]
        x_coords = [c[0] for c in centers]
        
        y_variance = np.std(y_coords) / np.mean(y_coords) if np.mean(y_coords) > 0 else 0
        x_variance = np.std(x_coords) / np.mean(x_coords) if np.mean(x_coords) > 0 else 0
        
        misalignment = (y_variance + x_variance) / 2
        
        return {"misalignment_score": misalignment}
