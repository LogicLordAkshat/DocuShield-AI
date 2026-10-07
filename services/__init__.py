"""Services package - Document forgery detection services

All services are imported lazily to avoid pulling in pytesseract / heavy
CV dependencies at import time (pytesseract breaks on Python 3.14 due to
the removed pkgutil.find_loader).  Import the class you need directly:
    from services.llm_service import LLMService
"""

__all__ = [
    "DocumentProcessor",
    "FeatureExtractor",
    "FeatureEngineeringService",
    "XGBoostScorer",
    "LLMService",
    "DataStore",
    "InferencePipeline",
    "InferenceResult",
    "TrainingPipeline",
    "ConfidenceRouter",
]
