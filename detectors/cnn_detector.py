"""
CNN-based Detector (EfficientNet-B0 Feature Extractor)
Used for capturing deep visual features that are invisible to rule-based detectors.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from detectors.base import BaseDetector
from api.models import DetectorResult
from utils.logger import logger

class CNNDetector(BaseDetector):
    """
    CNN-based feature extractor using EfficientNet-B0.
    Returns a 1280-dimensional embedding of the ID image.
    """
    
    def __init__(self):
        super().__init__()
        self._available = False
        self._torch = None
        self._model = None
        self._transform = None

        # Lazy/optional import: allow "basic features only" runs without torch/torchvision.
        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
            import torchvision.models as models  # type: ignore
            import torchvision.transforms as transforms  # type: ignore

            self._torch = torch
            self._model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            self._model.classifier = nn.Identity()
            self._model.eval()

            self._transform = transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
            self._available = True
        except Exception as e:
            logger.warning(f"[CNNDetector] Torch/torchvision unavailable; returning zero embedding. Error: {e}")
    
    def get_name(self) -> str:
        return "cnn_detection"
    
    async def detect(self, image: np.ndarray) -> DetectorResult:
        """Run CNN-based feature extraction"""
        try:
            if not self._available or self._torch is None or self._model is None or self._transform is None:
                # No model available — return neutral uncertain score so it doesn't poison the weighted avg
                return self._create_result(
                    score=50.0,
                    flags=["cnn_unavailable"],
                    confidence=0.0,
                    evidence={"embedding_dim": 1280, "unavailable": True},
                )

            # Convert numpy RGB array to PIL Image
            pil_img = Image.fromarray(image)
            
            # Apply transforms and add batch dimension
            input_tensor = self._transform(pil_img).unsqueeze(0)
            
            # Run inference to get the 1280-dim embedding
            with self._torch.no_grad():
                embedding_tensor = self._model(input_tensor)
                embedding = embedding_tensor.detach().squeeze().cpu().numpy()
            
            # Compute anomaly score from embedding activation statistics.
            # A pretrained ImageNet model sees natural photos as "normal";
            # heavily processed/AI-generated images activate neurons in unusual patterns.
            # We use the fraction of neurons more than 2 std-devs above the mean
            # as a proxy for "how unusual is this image?"
            emb_mean = float(np.mean(embedding))
            emb_std = float(np.std(embedding)) + 1e-6
            high_activation_frac = float(np.mean(embedding > emb_mean + 2 * emb_std))
            # Scale: typical genuine doc ~3-5% high activations; unusual image >8%
            anomaly_score = min(100.0, max(0.0, (high_activation_frac - 0.03) * 1200))
            
            return self._create_result(
                score=anomaly_score,
                flags=[],
                confidence=0.55,  # moderate confidence — embedding alone is weak signal
                evidence={
                    "embedding_dim": len(embedding),
                    "high_activation_frac": round(high_activation_frac, 4),
                    "anomaly_score": round(anomaly_score, 2),
                }
            )
            
        except Exception as e:
            logger.error(f"CNN feature extraction failed: {e}", exc_info=True)
            return self._create_result(score=0.0, flags=[], confidence=0.0, evidence={"error": str(e)})
