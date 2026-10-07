"""
Visual Forensics Detector
Uses image processing techniques to detect manipulation
- Error Level Analysis (ELA)
- Noise Analysis
- Edge Detection
- Color Space Analysis
"""
import cv2
import numpy as np
from PIL import Image
import io
import base64
from typing import Tuple

from detectors.base import BaseDetector
from api.models import DetectorResult
from core.constants import ELA_QUALITY, ELA_SCALE, NOISE_WINDOW_SIZE, NOISE_THRESHOLD
from utils.logger import logger


class VisualForensicsDetector(BaseDetector):
    """
    Detects visual inconsistencies using forensic image analysis
    """
    
    def get_name(self) -> str:
        return "visual_forensics"
    
    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run visual forensics analysis"""
        try:
            flags = []
            evidence = {}

            # 1. ELA (regional hotspot CV — forged regions re-saved at different quality)
            ela_score, ela_heatmap = self._error_level_analysis(image)
            if ela_score > 70:
                flags.append(f"Localised ELA hotspots (score: {ela_score:.1f}) — possible splicing")
            evidence["ela_score"] = ela_score
            evidence["ela_heatmap_base64"] = self._image_to_base64(ela_heatmap)

            # 2. Copy-move detection — block matching across image regions
            copy_move_score = self._copy_move_detection(image)
            if copy_move_score > 50:
                flags.append(f"Copy-move artifact detected (score: {copy_move_score:.1f})")
            evidence["copy_move_score"] = copy_move_score

            # 3. Ghost pattern — double-JPEG compression leaves grid artefacts
            ghost_score = self._jpeg_ghost_detection(image)
            if ghost_score > 50:
                flags.append(f"JPEG ghost pattern detected (score: {ghost_score:.1f})")
            evidence["ghost_score"] = ghost_score

            # 4. Noise inconsistency across regions
            noise_score, _ = self._noise_analysis(image)
            if noise_score > 65:
                flags.append(f"Inconsistent noise across regions (score: {noise_score:.1f})")
            evidence["noise_score"] = noise_score

            # Weighted aggregate — copy-move and ghost are strongest signals
            final_score = (
                ela_score        * 0.20 +
                copy_move_score  * 0.40 +
                ghost_score      * 0.30 +
                noise_score      * 0.10
            )

            active = [s for s in [ela_score, copy_move_score, ghost_score, noise_score] if s > 0]
            confidence = 0.75 if active else 0.3

            return self._create_result(
                score=final_score,
                flags=flags,
                confidence=confidence,
                evidence=evidence
            )
            
        except Exception as e:
            logger.error(f"Visual forensics detection failed: {e}", exc_info=True)
            return self._create_result(
                score=0.0,
                flags=[f"Detection failed: {str(e)}"],
                confidence=0.0,
                evidence={}
            )
    
    def _error_level_analysis(self, image: np.ndarray) -> Tuple[float, np.ndarray]:
        """
        Error Level Analysis (ELA)
        Detects regions that have been modified by re-saving at different quality levels
        """
        try:
            # Convert to PIL Image
            pil_img = Image.fromarray(image)
            
            # Save at specified quality
            buffer = io.BytesIO()
            pil_img.save(buffer, format="JPEG", quality=ELA_QUALITY)
            buffer.seek(0)
            
            # Reload compressed image
            compressed_img = Image.open(buffer)
            compressed_array = np.array(compressed_img)
            
            # Calculate difference
            if image.shape != compressed_array.shape:
                compressed_array = cv2.resize(compressed_array, (image.shape[1], image.shape[0]))
            
            diff = cv2.absdiff(image, compressed_array)
            
            # Scale difference for visibility
            diff_scaled = cv2.convertScaleAbs(diff, alpha=ELA_SCALE)
            
            # Use regional CV: localized ELA hotspots indicate forgery/splicing.
            # A genuine document has roughly uniform JPEG recompression artifacts;
            # a forged document has high-ELA pockets where content was re-saved at
            # a different quality level.
            gray_diff = cv2.cvtColor(diff_scaled, cv2.COLOR_RGB2GRAY) if len(diff_scaled.shape) == 3 else diff_scaled
            gh, gw = gray_diff.shape
            grid = 8
            region_means: list = []
            for _i in range(grid):
                for _j in range(grid):
                    r = gray_diff[
                        _i * gh // grid:(_i + 1) * gh // grid,
                        _j * gw // grid:(_j + 1) * gw // grid,
                    ]
                    if r.size > 0:
                        region_means.append(float(np.mean(r)))
            if region_means:
                mean_r = np.mean(region_means) + 1e-6
                cv_r = np.std(region_means) / mean_r
                score = min(100.0, cv_r * 180)
            else:
                score = 0.0
            
            # Convert to heatmap
            gray_diff = cv2.cvtColor(diff_scaled, cv2.COLOR_RGB2GRAY)
            heatmap = cv2.applyColorMap(gray_diff, cv2.COLORMAP_JET)
            
            return score, heatmap
            
        except Exception as e:
            logger.warning(f"ELA failed: {e}")
            return 0.0, np.zeros_like(image)
    
    def _noise_analysis(self, image: np.ndarray) -> Tuple[float, list]:
        """
        Analyze noise consistency across image regions
        Inconsistent noise suggests image splicing
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Calculate noise using median filter
            median = cv2.medianBlur(gray, NOISE_WINDOW_SIZE)
            noise = cv2.absdiff(gray, median)
            
            # Divide image into grid
            h, w = gray.shape
            grid_size = 8
            h_step = h // grid_size
            w_step = w // grid_size
            
            noise_variances = []
            for i in range(grid_size):
                for j in range(grid_size):
                    region = noise[i*h_step:(i+1)*h_step, j*w_step:(j+1)*w_step]
                    variance = np.var(region)
                    noise_variances.append(variance)
            
            # Calculate coefficient of variation
            mean_var = np.mean(noise_variances)
            std_var = np.std(noise_variances)
            cv = std_var / mean_var if mean_var > 0 else 0
            
            # Score based on coefficient of variation
            score = min(100.0, cv * 200)
            
            return score, []
            
        except Exception as e:
            logger.warning(f"Noise analysis failed: {e}")
            return 0.0, []
    
    def _edge_analysis(self, image: np.ndarray) -> float:
        """
        Detect suspicious edge discontinuities
        """
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            
            # Apply Canny edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Analyze edge strength variation
            # Apply morphological operations to find edge clusters
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            dilated = cv2.dilate(edges, kernel, iterations=1)
            
            # Find contours
            contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Calculate edge density variation
            edge_density = np.sum(edges) / (edges.shape[0] * edges.shape[1])
            
            # Score based on edge characteristics
            score = min(100.0, edge_density * 5000)
            
            return score
            
        except Exception as e:
            logger.warning(f"Edge analysis failed: {e}")
            return 0.0
    
    def _color_space_analysis(self, image: np.ndarray) -> float:
        """
        Analyze color inconsistencies across different color spaces
        """
        try:
            # Convert to multiple color spaces
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            
            # Analyze saturation variation (HSV)
            saturation = hsv[:, :, 1]
            sat_std = np.std(saturation)
            
            # Analyze lightness variation (LAB)
            lightness = lab[:, :, 0]
            light_std = np.std(lightness)
            
            # Combined score
            score = min(100.0, (sat_std + light_std) / 5.0)
            
            return score
            
        except Exception as e:
            logger.warning(f"Color space analysis failed: {e}")
            return 0.0
    
    def _copy_move_detection(self, image: np.ndarray) -> float:
        """
        Detect copy-move forgery by finding duplicate 16x16 DCT blocks.
        Forged documents often copy a region (e.g. a stamp, signature, text)
        and paste it elsewhere — leaving identical frequency blocks.
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            # Resize for speed — keep aspect ratio, cap at 512px wide
            h, w = gray.shape
            scale = min(1.0, 512 / max(h, w))
            if scale < 1.0:
                gray = cv2.resize(gray, (int(w * scale), int(h * scale)))

            block_size = 16
            gh, gw = gray.shape
            blocks: dict = {}
            duplicates = 0
            total = 0

            for y in range(0, gh - block_size, block_size):
                for x in range(0, gw - block_size, block_size):
                    block = gray[y:y + block_size, x:x + block_size].astype(np.float32)
                    # Skip uniform/background blocks (white margins, solid colour areas)
                    # These flood genuine docs with false duplicates
                    if np.std(block) < 12.0:
                        continue
                    dct = cv2.dct(block)
                    # Use top-left 4x4 of DCT as a compact fingerprint
                    key = tuple(np.round(dct[:4, :4].flatten(), 0).astype(int))
                    total += 1
                    if key in blocks:
                        duplicates += 1
                    else:
                        blocks[key] = (y, x)

            dup_ratio = duplicates / max(total, 1)
            # Natural docs have ~2–5% identical blocks (text repetition); >15% is suspicious
            score = max(0.0, min(100.0, (dup_ratio - 0.05) * 500))
            return score
        except Exception as e:
            logger.warning(f"Copy-move detection failed: {e}")
            return 0.0

    def _jpeg_ghost_detection(self, image: np.ndarray) -> float:
        """
        JPEG ghost detection: re-compress at multiple quality levels and look for
        regions where a quality level minimises the difference — indicating the
        region was originally saved at that quality (i.e., pasted from another source).
        """
        try:
            pil_img = Image.fromarray(image)
            # Shrink for speed
            max_dim = 400
            if max(pil_img.size) > max_dim:
                pil_img.thumbnail((max_dim, max_dim), Image.LANCZOS)

            orig = np.array(pil_img).astype(np.float32)
            min_diffs: list = []

            for quality in [50, 65, 75, 85, 95]:
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=quality)
                buf.seek(0)
                recomp = np.array(Image.open(buf)).astype(np.float32)
                if recomp.shape != orig.shape:
                    recomp = cv2.resize(recomp, (orig.shape[1], orig.shape[0]))
                diff = np.mean(np.abs(orig - recomp))
                min_diffs.append(diff)

            # If one quality level dominates with very low diff, it's a ghost
            min_d = min(min_diffs)
            max_d = max(min_diffs)
            spread = max_d - min_d
            # Large spread = one quality is clearly preferred = ghost present
            score = min(100.0, max(0.0, spread * 2.5))
            return score
        except Exception as e:
            logger.warning(f"JPEG ghost detection failed: {e}")
            return 0.0

    def _image_to_base64(self, image: np.ndarray) -> str:
        """Convert numpy image to base64 string"""
        try:
            # Convert to PIL
            pil_img = Image.fromarray(image)
            
            # Save to buffer
            buffer = io.BytesIO()
            pil_img.save(buffer, format="PNG")
            buffer.seek(0)
            
            # Encode to base64
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return img_base64
            
        except Exception:
            return ""
