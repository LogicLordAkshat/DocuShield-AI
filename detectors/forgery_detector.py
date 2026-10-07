"""
Forgery Detector - ML-based forgery detection with heatmap analysis
Uses XGBoost model trained on ensemble detector outputs
Generates visual heatmaps showing high-risk forgery regions
"""
import io
import base64
import cv2
import numpy as np
from PIL import Image
from typing import Tuple
import pickle
from pathlib import Path

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger


class ForgeryDetector(BaseDetector):
    """
    ML-based forgery detector using XGBoost ensemble
    Provides forgery probability and regional heatmaps
    """
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.feature_list = []
        self._load_model()
    
    def get_name(self) -> str:
        return "forgery_detection"
    
    def _load_model(self):
        """Load pre-trained XGBoost model"""
        try:
            model_path = Path(__file__).parent.parent / "models" / "forgery_xgboost_model.pkl"
            if model_path.exists():
                with open(model_path, 'rb') as f:
                    bundle = pickle.load(f)
                    self.model = bundle.get("model")
                    self.feature_list = bundle.get("features", [])
                    logger.info(f"Loaded forgery XGBoost model with {len(self.feature_list)} features")
            else:
                logger.warning(f"Forgery model not found at {model_path}")
        except Exception as e:
            logger.warning(f"Failed to load forgery model: {e}")
    
    async def detect(self, image: np.ndarray, detector_scores: dict = None) -> DetectorResult:
        """
        Run forgery detection using ML ensemble
        
        Args:
            image: Input image as numpy array (RGB, uint8)
            detector_scores: Dict of {detector_name: score} from other detectors
        
        Returns:
            DetectorResult with forgery probability and heatmap evidence
        """
        try:
            if self.model is None:
                logger.warning("Forgery model not available, using fallback")
                return self._create_result(
                    score=0.0,
                    flags=["Model unavailable"],
                    confidence=0.0,
                    evidence={}
                )
            
            # If detector scores provided, use ML model inference
            if detector_scores:
                import pandas as pd
                try:
                    # Prepare feature vector
                    row = {feat: 0.0 for feat in self.feature_list}
                    for detector_name, score in detector_scores.items():
                        if detector_name in row:
                            row[detector_name] = score
                    
                    X = pd.DataFrame([row])[self.feature_list]
                    prob = float(self.model.predict_proba(X)[0][1]) * 100.0
                    confidence = 0.85  # High confidence for ML model
                    
                except Exception as e:
                    logger.warning(f"ML inference failed: {e}")
                    prob = 0.0
                    confidence = 0.0
            else:
                # Fallback: generate heatmap-based analysis
                prob, confidence = self._analyze_regional_forgery(image)
            
            # Generate regional forgery heatmap
            heatmap = self._generate_forgery_heatmap(image)
            heatmap_base64 = self._image_to_base64(heatmap)
            
            # Determine flags
            flags = []
            if prob > 70:
                flags.append(f"HIGH forgery probability: {prob:.1f}%")
            elif prob > 50:
                flags.append(f"SUSPICIOUS forgery indicators: {prob:.1f}%")
            
            evidence = {
                "forgery_probability": prob,
                "heatmap_base64": heatmap_base64,
                "regional_scores": self._compute_regional_scores(image)
            }
            
            return self._create_result(
                score=prob,
                flags=flags,
                confidence=confidence,
                evidence=evidence
            )
            
        except Exception as e:
            logger.error(f"Forgery detection failed: {e}", exc_info=True)
            return self._create_result(
                score=0.0,
                flags=[f"Detection error: {str(e)}"],
                confidence=0.0,
                evidence={}
            )
    
    def _analyze_regional_forgery(self, image: np.ndarray) -> Tuple[float, float]:
        """
        Fallback: Analyze image regions for forgery indicators without ML model
        Returns (probability, confidence)
        """
        try:
            # Divide image into grid and analyze each region
            h, w = image.shape[:2]
            grid_size = 4
            region_scores = []
            
            for i in range(grid_size):
                for j in range(grid_size):
                    # Extract region
                    y_start = int(i * h / grid_size)
                    y_end = int((i + 1) * h / grid_size)
                    x_start = int(j * w / grid_size)
                    x_end = int((j + 1) * w / grid_size)
                    
                    region = image[y_start:y_end, x_start:x_end]
                    
                    # Analyze region for common forgery indicators
                    score = self._analyze_region(region)
                    region_scores.append(score)
            
            # Calculate average and variance
            avg_score = np.mean(region_scores) if region_scores else 0.0
            variance = np.var(region_scores) if len(region_scores) > 1 else 0.0
            
            # High variance indicates localized tampering
            probability = avg_score + (variance * 0.5)
            confidence = 0.6 if avg_score > 0 else 0.2
            
            return float(probability), float(confidence)
            
        except Exception as e:
            logger.warning(f"Regional analysis failed: {e}")
            return 0.0, 0.0
    
    def _analyze_region(self, region: np.ndarray) -> float:
        """Analyze a single image region for forgery indicators"""
        try:
            score = 0.0
            
            # Check for JPEG compression artifacts
            if region.shape[2] >= 3:
                # Convert to YCbCr for better compression artifact detection
                ycbcr = cv2.cvtColor(region, cv2.COLOR_RGB2YCrCb)
                cb = ycbcr[:, :, 1]
                cr = ycbcr[:, :, 2]
                
                # Check for 8x8 block boundaries (JPEG artifacts)
                dct_score = self._detect_dct_grid(cb) + self._detect_dct_grid(cr)
                score += dct_score * 0.3
            
            # Check for noise inconsistency
            gray = cv2.cvtColor(region, cv2.COLOR_RGB2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            noise_score = float(np.std(laplacian)) / 50.0  # Normalized
            score += min(100.0, noise_score * 20) * 0.3
            
            # Check for edge inconsistencies
            edges = cv2.Canny(gray, 50, 150)
            edge_density = float(np.sum(edges > 0)) / edges.size
            if edge_density > 0.1:  # High edge density might indicate splicing
                score += edge_density * 50 * 0.4
            
            return min(100.0, score)
            
        except Exception:
            return 0.0
    
    def _detect_dct_grid(self, channel: np.ndarray) -> float:
        """Detect JPEG compression grid artifacts at 8x8 boundaries"""
        try:
            h, w = channel.shape
            grid_score = 0.0
            count = 0
            
            # Check for discontinuities at 8-pixel boundaries
            for y in range(8, h, 8):
                above = float(np.mean(np.abs(np.diff(channel[y-1:y+1, :].astype(np.float32)))))
                grid_score += above
                count += 1
            
            for x in range(8, w, 8):
                left = float(np.mean(np.abs(np.diff(channel[:, x-1:x+1].astype(np.float32)))))
                grid_score += left
                count += 1
            
            if count > 0:
                return (grid_score / count) / 50.0  # Normalized to 0-100 range
            return 0.0
            
        except Exception:
            return 0.0
    
    def _generate_forgery_heatmap(self, image: np.ndarray) -> np.ndarray:
        """
        Generate visual heatmap showing regional forgery likelihood
        Red = high forgery probability, Green = low probability
        """
        try:
            h, w = image.shape[:2]
            grid_size = 4  # 4x4 grid for visualization
            
            # Create heatmap grid
            heatmap_grid = np.zeros((grid_size, grid_size), dtype=np.float32)
            
            # Analyze each region
            for i in range(grid_size):
                for j in range(grid_size):
                    y_start = int(i * h / grid_size)
                    y_end = int((i + 1) * h / grid_size)
                    x_start = int(j * w / grid_size)
                    x_end = int((j + 1) * w / grid_size)
                    
                    region = image[y_start:y_end, x_start:x_end]
                    score = self._analyze_region(region)
                    heatmap_grid[i, j] = score / 100.0  # Normalize to 0-1
            
            # Upscale heatmap to image size
            heatmap_upscaled = cv2.resize(heatmap_grid, (w, h), interpolation=cv2.INTER_LINEAR)
            
            # Convert to 8-bit for colormap
            heatmap_8bit = (heatmap_upscaled * 255).astype(np.uint8)
            
            # Apply colormap (JET: blue → green → red)
            heatmap_colored = cv2.applyColorMap(heatmap_8bit, cv2.COLORMAP_JET)
            
            # Blend with original image for better visibility
            alpha = 0.5
            result = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)
            
            return result
            
        except Exception as e:
            logger.warning(f"Heatmap generation failed: {e}")
            return np.zeros_like(image)
    
    def _compute_regional_scores(self, image: np.ndarray) -> dict:
        """Compute forgery scores for each region of the image"""
        try:
            h, w = image.shape[:2]
            grid_size = 4
            scores = {}
            
            for i in range(grid_size):
                for j in range(grid_size):
                    y_start = int(i * h / grid_size)
                    y_end = int((i + 1) * h / grid_size)
                    x_start = int(j * w / grid_size)
                    x_end = int((j + 1) * w / grid_size)
                    
                    region = image[y_start:y_end, x_start:x_end]
                    score = self._analyze_region(region)
                    region_key = f"region_{i}_{j}"
                    scores[region_key] = {
                        "score": float(score),
                        "bounds": {
                            "y_start": int(y_start),
                            "y_end": int(y_end),
                            "x_start": int(x_start),
                            "x_end": int(x_end)
                        }
                    }
            
            return scores
            
        except Exception as e:
            logger.warning(f"Regional score computation failed: {e}")
            return {}
    
    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert numpy image array to base64 string"""
        try:
            # Convert BGR to RGB for PIL
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            else:
                image_rgb = image
            
            pil_img = Image.fromarray(image_rgb)
            buffer = io.BytesIO()
            pil_img.save(buffer, format="PNG")
            buffer.seek(0)
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
        except Exception as e:
            logger.warning(f"Image encoding failed: {e}")
            return ""
    
    def _create_result(self, score: float, flags: list, confidence: float, evidence: dict) -> DetectorResult:
        """Create detector result"""
        return DetectorResult(
            score=float(score),
            flags=flags,
            confidence=float(confidence),
            evidence=evidence
        )
