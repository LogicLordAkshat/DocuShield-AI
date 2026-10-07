"""
Master Feature Extractor — orchestrates all detectors to build a feature vector.
Used for training the XGBoost model and for real-time inference.
"""
import sys
from pathlib import Path
import os
import cv2
import pandas as pd
import numpy as np
import asyncio
from typing import Dict, List, Any
from PIL import Image

# Allow running as a script: `python services/feature_extractor.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from detectors.diffusion_detector import DiffusionDetector
from detectors.layout_detector import LayoutDetector
from detectors.font_detector import FontDetector
from detectors.face_detector import FaceDetector
from detectors.ai_metadata_detector import AIMetadataDetector
from detectors.qr_detector import QRDetector
from detectors.cnn_detector import CNNDetector
from utils.logger import logger

# Optimization: Disable slow network pings from PaddleOCR
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"


class FeatureExtractor:
    def __init__(self, *, flatten_cnn_embedding: bool = True):
        self.flatten_cnn_embedding = flatten_cnn_embedding
        self.detectors = {
            "diffusion": DiffusionDetector(),
            "layout": LayoutDetector(),
            "font": FontDetector(),
            "face": FaceDetector(),
            "metadata": AIMetadataDetector(),
            "qr": QRDetector(),
            "cnn": CNNDetector()
        }

    async def extract_features(self, image: np.ndarray) -> Dict[str, Any]:
        """Runs all detectors and flattens results into a single dictionary."""
        tasks = []
        names = []
        for name, detector in self.detectors.items():
            tasks.append(detector.detect(image))
            names.append(name)
        
        results = await asyncio.gather(*tasks)
        features = {}
        
        for name, result in zip(names, results):
            # Capture the rule-based score
            features[f"{name}_score"] = result.score
            
            # Capture specific numeric evidence
            if name == "face":
                features["face_found"] = 1 if result.evidence.get("face_found") else 0
                features["face_blur"] = result.evidence.get("laplacian_variance", 150)
                features["face_sym"] = result.evidence.get("symmetry_diff", 15)
            elif name == "qr":
                features["qr_present"] = int(result.evidence.get("qr_present", 0) or 0)
                features["qr_decodable"] = int(result.evidence.get("qr_decodable", 0) or 0)
            elif name == "cnn":
                embedding = result.evidence.get("embedding", [0] * 1280)
                embedding_np = np.asarray(embedding, dtype=np.float32)

                # Always include compact summary stats (useful for small datasets)
                features["cnn_mean"] = float(np.mean(embedding_np))
                features["cnn_std"] = float(np.std(embedding_np))
                features["cnn_max"] = float(np.max(embedding_np))

                # Optionally include full 1280-d embedding for advanced experiments
                if self.flatten_cnn_embedding and embedding_np.size == 1280:
                    for i, v in enumerate(embedding_np.tolist()):
                        features[f"cnn_feat_{i}"] = float(v)

            elif name == "font":
                features["font_cv"] = result.evidence.get("font_height_cv", 0)
                features["valid_keywords"] = 1 if result.evidence.get("has_valid_id_keywords") else 0
            elif name == "layout":
                features["rect_count"] = result.evidence.get("rect_count", 0)
                features["rect_coverage"] = result.evidence.get("rect_coverage", 0)
                
        # --- Add extra forensic features used during training ---
        extra_forensics = self._compute_extra_forensic_features(image)
        features.update(extra_forensics)
                
        return features

    def _compute_extra_forensic_features(self, img_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Compute additional forensic features not captured by the standard detectors.
        These features help differentiate real IDs from AI-generated ones.
        """
        feats = {}
        try:
            # Convert to different color spaces
            gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
            hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
            lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)

            # --- 1. Texture features (GLCM-inspired) ---
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            feats["img_sharpness"] = float(lap_var)

            sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            gradient_mag = np.sqrt(sobelx**2 + sobely**2)
            feats["gradient_mean"] = float(np.mean(gradient_mag))
            feats["gradient_std"] = float(np.std(gradient_mag))

            # --- 2. FFT features (frequency domain) ---
            f = np.fft.fft2(gray.astype(np.float32))
            fshift = np.fft.fftshift(f)
            mag = np.log1p(np.abs(fshift))
            h, w = mag.shape
            cy, cx = h // 2, w // 2

            radius = min(h, w) // 4
            Y, X = np.ogrid[:h, :w]
            mask = ((X - cx)**2 + (Y - cy)**2) > radius**2
            hf_energy = float(np.sum(mag[mask]))
            total_energy = float(np.sum(mag))
            feats["fft_hf_ratio"] = hf_energy / (total_energy + 1e-8)
            feats["fft_total_energy"] = total_energy
            feats["fft_hf_energy"] = hf_energy

            radii = np.sqrt((X - cx)**2 + (Y - cy)**2).astype(int)
            max_r = min(cx, cy)
            profile = np.zeros(min(max_r, 50))
            for r in range(len(profile)):
                ring = mag[(radii >= r) & (radii < r + 1)]
                if len(ring) > 0:
                    profile[r] = float(np.mean(ring))
            if len(profile) > 5:
                x_vals = np.arange(len(profile))
                valid = profile > 0
                if valid.sum() > 2:
                    coeffs = np.polyfit(x_vals[valid], profile[valid], 1)
                    feats["fft_spectral_slope"] = float(coeffs[0])
                else:
                    feats["fft_spectral_slope"] = 0.0
            else:
                feats["fft_spectral_slope"] = 0.0

            # --- 3. Color consistency features ---
            feats["sat_mean"] = float(np.mean(hsv[:, :, 1]))
            feats["sat_std"] = float(np.std(hsv[:, :, 1]))
            feats["val_mean"] = float(np.mean(hsv[:, :, 2]))
            feats["val_std"] = float(np.std(hsv[:, :, 2]))
            feats["lab_a_std"] = float(np.std(lab[:, :, 1]))
            feats["lab_b_std"] = float(np.std(lab[:, :, 2]))

            r_ch = img_rgb[:, :, 0].astype(np.float64).flatten()
            g_ch = img_rgb[:, :, 1].astype(np.float64).flatten()
            b_ch = img_rgb[:, :, 2].astype(np.float64).flatten()
            feats["rg_corr"] = float(np.corrcoef(r_ch, g_ch)[0, 1])
            feats["rb_corr"] = float(np.corrcoef(r_ch, b_ch)[0, 1])
            feats["gb_corr"] = float(np.corrcoef(g_ch, b_ch)[0, 1])

            # --- 4. Noise analysis ---
            median_filtered = cv2.medianBlur(gray, 5)
            noise = gray.astype(np.float64) - median_filtered.astype(np.float64)
            feats["noise_mean"] = float(np.mean(np.abs(noise)))
            feats["noise_std"] = float(np.std(noise))

            qh, qw = h // 2, w // 2
            q_noise = [
                np.std(noise[:qh, :qw]),
                np.std(noise[:qh, qw:]),
                np.std(noise[qh:, :qw]),
                np.std(noise[qh:, qw:]),
            ]
            feats["noise_quadrant_cv"] = float(np.std(q_noise) / (np.mean(q_noise) + 1e-8))

            # --- 5. ELA (Error Level Analysis) features ---
            pil_img = Image.fromarray(img_rgb)
            import io
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=90)
            buf.seek(0)
            recompressed = np.array(Image.open(buf))
            if recompressed.shape == img_rgb.shape:
                ela_diff = np.abs(img_rgb.astype(np.float64) - recompressed.astype(np.float64))
                feats["ela_mean"] = float(np.mean(ela_diff))
                feats["ela_std"] = float(np.std(ela_diff))
                feats["ela_max"] = float(np.max(ela_diff))
            else:
                feats["ela_mean"] = 0.0
                feats["ela_std"] = 0.0
                feats["ela_max"] = 0.0

            # --- 6. Image statistics ---
            feats["img_height"] = img_rgb.shape[0]
            feats["img_width"] = img_rgb.shape[1]
            feats["img_aspect_ratio"] = img_rgb.shape[1] / max(img_rgb.shape[0], 1)
            feats["pixel_mean"] = float(np.mean(img_rgb))
            feats["pixel_std"] = float(np.std(img_rgb))

            edges = cv2.Canny(gray, 50, 150)
            feats["edge_density"] = float(np.sum(edges > 0) / max(edges.size, 1))

        except Exception as e:
            logger.warning(f"Extra feature extraction error: {e}")

        return feats

    async def batch_extract(self, dataset_dir: str, output_csv: str):
        """Processes all images in dataset/genuine and dataset/ai_generated and saves results to CSV."""
        data = []
        
        for label in ["genuine", "ai_generated"]:
            category_path = os.path.join(dataset_dir, label)
            if not os.path.exists(category_path):
                continue
                
            files = [f for f in os.listdir(category_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            print(f"Processing {len(files)} {label} images...")
            
            for filename in files:
                img_path = os.path.join(category_path, filename)
                try:
                    # Load image
                    pil_img = Image.open(img_path).convert("RGB")
                    img_array = np.array(pil_img)
                    
                    # Extract features
                    features = await self.extract_features(img_array)
                    features["label"] = 0 if label == "genuine" else 1
                    features["filename"] = filename
                    data.append(features)
                    print(f"[OK] Extracted features for {filename}")
                except Exception as e:
                    print(f"[FAIL] Failed to process {filename}: {e}")
        
        if data:
            df = pd.DataFrame(data)
            df.to_csv(output_csv, index=False)
            print(f"\n[OK] Successfully saved features for {len(data)} images to {output_csv}")
        else:
            print("No images found to process.")

if __name__ == "__main__":
    import sys
    
    async def main():
        extractor = FeatureExtractor()
        # Get the root directory of the project
        root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        dataset_dir = os.path.join(root_dir, "dataset")
        output_csv = os.path.join(dataset_dir, "features.csv")
        
        print(f"Starting batch feature extraction from {dataset_dir}...")
        await extractor.batch_extract(dataset_dir, output_csv)
    
    asyncio.run(main())

