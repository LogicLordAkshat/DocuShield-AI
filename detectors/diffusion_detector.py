"""
Diffusion Model Detector (Detects AI-generated images via FFT and CNN)
"""
from __future__ import annotations

import os
import cv2
import numpy as np
from PIL import Image

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger

try:
    import torch  # type: ignore
    import torchvision.models as models  # type: ignore
    from torchvision import transforms  # type: ignore
    _TORCH_AVAILABLE = True
except Exception:
    torch = None  # type: ignore
    models = None  # type: ignore
    transforms = None  # type: ignore
    _TORCH_AVAILABLE = False


class DiffusionDetector(BaseDetector):
    """Detects AI-generated images (Stable Diffusion, DALL-E, etc.)"""
    
    def __init__(self):
        super().__init__()
        self.cnn_model = None
        self._load_cnn_model()

    def _load_cnn_model(self):
        try:
            if not _TORCH_AVAILABLE or models is None or torch is None:
                self.cnn_model = None
                logger.info("Torch not available. Using FFT alone.")
                return

            self.cnn_model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            num_ftrs = self.cnn_model.fc.in_features
            import torch.nn as nn
            self.cnn_model.fc = nn.Sequential(
                nn.Linear(num_ftrs, 128),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(128, 1),
                nn.Sigmoid()
            )
            # Try loading the .pth file from the models folder
            base_dir = os.path.dirname(os.path.dirname(__file__))
            model_path = os.path.join(base_dir, 'models', 'ai_artifact_detector.pth')
            
            if os.path.exists(model_path):
                self.cnn_model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
                logger.info("Loaded custom trained AI artifact detector weights.")
            else:
                logger.info("No custom AI artifact model found at expected path. Relying on FFT alone.")
                self.cnn_model = None
                
            if self.cnn_model:
                self.cnn_model.eval()
        except Exception as e:
            logger.error("Artifact Model Load Error: " + str(e), exc_info=True)
            self.cnn_model = None
            
    def get_name(self) -> str:
        return "diffusion_artifacts"
    
    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run diffusion artifact detection using FFT and optional CNN"""
        try:
            flags = []
            confidence = 0.0
            evidence = {}
            
            cnn_score = 0.5
            cnn_used = False
            
            if self.cnn_model is not None and _TORCH_AVAILABLE and transforms is not None and torch is not None:
                try:
                    # Convert numpy image (BGR) to PIL (RGB)
                    img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    img_pil = Image.fromarray(img_rgb)
                    
                    preprocess = transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])
                    input_tensor = preprocess(img_pil)
                    input_batch = input_tensor.unsqueeze(0)
                    
                    with torch.no_grad():
                        output = self.cnn_model(input_batch)
                        raw_score = output[0].item()
                        cnn_score = (raw_score * 0.7) + 0.1
                        cnn_used = True
                        evidence['cnn_raw_score'] = float(raw_score)
                except Exception as e:
                    logger.warning("CNN AI evaluation failed: " + str(e))
            
            # FFT Analysis (Frequency Domain)
            # Ensure grayscale
            if len(image.shape) == 3:
                img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            else:
                img_gray = image
                
            f = np.fft.fft2(img_gray)
            fshift = np.fft.fftshift(f)
            magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-6)
            
            h, w = magnitude_spectrum.shape
            cy, cx = h // 2, w // 2
            
            # Mask out center (low frequencies)
            mask = np.ones((h, w), np.uint8)
            radius = min(h, w) // 4
            cv2.circle(mask, (cx, cy), radius, 0, -1)
            
            high_freq_energy = np.sum(magnitude_spectrum * mask)
            total_energy = np.sum(magnitude_spectrum)
            ratio = float(high_freq_energy / (total_energy + 1e-6))
            
            evidence['fft_high_freq_ratio'] = ratio
            
            # Calibrated FFT bands for scanned/digital ID cards.
            # Genuine printed docs have 55-92% of energy in high-freq band (sharp text edges).
            # AI-generated images tend to be smoother (low ratio); GAN artifacts spike (high ratio).
            fft_anomaly_prob = 0.20  # baseline for a typical genuine document
            if ratio < 0.40:
                fft_anomaly_prob = 0.80
                flags.append("Very low high-frequency energy (strong AI-generation signature)")
            elif ratio < 0.55:
                fft_anomaly_prob = 0.50
                flags.append("Below-normal high-frequency energy (possible AI generation)")
            elif ratio > 0.93:
                fft_anomaly_prob = 0.65
                flags.append("Unusually noisy high-frequency domain (possible GAN/overlay artifacts)")
                
            evidence['fft_anomaly_prob'] = fft_anomaly_prob
                
            if cnn_used:
                final_artifact_score = (0.5 * cnn_score) + (0.5 * fft_anomaly_prob)
                confidence = 0.85
                if cnn_score > 0.7:
                    flags.append("AI generation signatures detected by CNN model")
            else:
                final_artifact_score = fft_anomaly_prob
                confidence = 0.70 # slightly lower without CNN
                
            # Convert 0-1 score to 0-100 score format expected by DocuShield
            score = final_artifact_score * 100.0
            
            return self._create_result(
                score=score,
                flags=flags,
                confidence=confidence,
                evidence=evidence
            )
            
        except Exception as e:
            logger.error("Diffusion detection failed: " + str(e), exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
