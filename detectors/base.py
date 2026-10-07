from __future__ import annotations

"""
Base detector class - all detectors inherit from this
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, TYPE_CHECKING
import numpy as np

try:
    # Prefer the API's pydantic model when available.
    from api.models import DetectorResult  # type: ignore
except Exception:  # pragma: no cover
    # Fallback for environments where pydantic can't import (e.g., Python 3.14 typing changes).
    from dataclasses import dataclass, field
    from typing import List

    @dataclass
    class DetectorResult:  # type: ignore
        score: float
        flags: List[str] = field(default_factory=list)
        confidence: float = 0.0
        evidence: Dict[str, Any] = field(default_factory=dict)


class BaseDetector(ABC):
    """
    Abstract base class for all forgery detectors
    
    Each detector must implement:
    - detect(): Main detection logic
    - get_name(): Detector name
    """
    
    def __init__(self):
        self.name = self.get_name()
    
    @abstractmethod
    async def detect(self, image: np.ndarray) -> DetectorResult:
        """
        Run detection on image
        
        Args:
            image: Input image as numpy array (RGB, uint8)
        
        Returns:
            DetectorResult with score, flags, confidence, and evidence
        """
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return detector name"""
        pass
    
    def _create_result(
        self,
        score: float,
        flags: list[str],
        confidence: float,
        evidence: Dict[str, Any] = None
    ) -> DetectorResult:
        """Helper to create DetectorResult"""
        return DetectorResult(
            score=max(0.0, min(100.0, score)),  # Clamp to [0, 100]
            flags=flags,
            confidence=max(0.0, min(1.0, confidence)),  # Clamp to [0, 1]
            evidence=evidence or {}
        )
