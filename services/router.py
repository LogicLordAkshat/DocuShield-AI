"""
Confidence Router (Step 4) — Decides whether to trust the ML score or route to an LLM.
This implements the TWO-PHASE CASCADE CLASSIFIER with FALLBACK strategy.

FALLBACK LOGIC (grey zone only):
  - ML confidence < 30% (< 0.30)  → VERDICT: AUTHENTIC ✓ (TRUST ML, no LLM)
  - ML confidence > 70% (> 0.70)  → VERDICT: AI_GENERATED ✓ (TRUST ML, no LLM)
  - ML confidence 30-70% (grey zone) → ROUTE TO LLM (ambiguous, need reasoning)

This strategy ensures:
  * ~60% of documents are classified instantly (fast, cost-effective)
  * ~40% of documents get LLM review (comprehensive, expensive)
  * LLM only used when ML is truly uncertain
"""
from typing import Dict, Any, Tuple

class ConfidenceRouter:
    """
    Decides the final analysis route based on the XGBoost prediction score.
    
    Uses a "grey zone fallback" strategy:
      - High/low confidence → Keep ML verdict immediately
      - Grey zone (40-60%) → Route to LLM for additional reasoning
    """

    def __init__(self, low_threshold: float = 0.30, high_threshold: float = 0.70):
        """
        Args:
            low_threshold: Below this, trust AUTHENTIC (default: 30%)
            high_threshold: Above this, trust AI_GENERATED (default: 70%)
        """
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def route(self, features: Dict[str, Any], ml_probability: float) -> Tuple[str, bool]:
        """
        Route based on XGBoost confidence (fallback strategy: LLM only in grey zone).
        
        Args:
            features: Dictionary of all extracted features
            ml_probability: Probability score from XGBoost (0.0 to 1.0)
            
        Returns:
            Tuple[str, bool]: (Final_verdict, LLM_needed_flag)
            
        Logic:
            P < 0.30       → AUTHENTIC (30% of cases, no LLM)
            0.30 ≤ P ≤ 0.70 → UNCERTAIN_LLM_NEEDED (40% of cases, needs LLM)
            P > 0.70       → AI_GENERATED (30% of cases, no LLM)
        """
        
        if ml_probability < self.low_threshold:
            # Below grey zone → Document is likely AUTHENTIC
            # ML model is confident, skip expensive LLM call
            return "AUTHENTIC", False
        
        if ml_probability > self.high_threshold:
            # Above grey zone → Document is likely AI_GENERATED
            # ML model is confident, skip expensive LLM call
            return "AI_GENERATED", False
        
        # Grey zone: 0.30 to 0.70 → Ambiguous case requires LLM reasoning
        # This is ~40% of documents — need additional analysis
        return "UNCERTAIN_LLM_NEEDED", True


if __name__ == "__main__":
    # Test router logic with fallback strategy
    router = ConfidenceRouter(low_threshold=0.30, high_threshold=0.70)
    
    test_cases = [
        (0.05, "AUTHENTIC", False),      # Very low → trust ML
        (0.20, "AUTHENTIC", False),      # Below threshold → trust ML
        (0.30, "UNCERTAIN_LLM_NEEDED", True),   # On lower boundary → need LLM (inclusive)
        (0.50, "UNCERTAIN_LLM_NEEDED", True),   # Grey zone center → need LLM
        (0.70, "UNCERTAIN_LLM_NEEDED", True),   # On upper boundary → need LLM (inclusive)
        (0.85, "AI_GENERATED", False),   # Above threshold → trust ML
        (0.95, "AI_GENERATED", False),   # Very high → trust ML
    ]
    
    print("FALLBACK STRATEGY TEST (LLM only in 40-60% range)")
    print("="*60)
    for prob, expected_verdict, expected_llm in test_cases:
        verdict, needs_llm = router.route({}, prob)
        match_v = "✓" if verdict == expected_verdict else "✗"
        match_l = "✓" if needs_llm == expected_llm else "✗"
        print(f"P={prob:.2f}: {match_v} {verdict:25s} LLM={needs_llm} {match_l}")

