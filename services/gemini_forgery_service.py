"""
Gemini-based Advanced AI Document Forgery Analysis Service

Uses Google Gemini Vision to analyze documents for forgery indicators.
Provides detailed analysis across all document types: IDs, legal, financial, medical, certificates.
"""
import base64
import json
import logging
import os
import re
import asyncio
from typing import Dict, Any, Optional

logger = logging.getLogger("docushield")

# Lazy import — only loaded when actually used
_client = None


def reset_client():
    """Force re-initialization of the Gemini client (e.g. after key rotation)."""
    global _client
    _client = None


def _read_key_from_env_file() -> str:
    """Read GEMINI_API_KEY directly from .env file to bypass pydantic & os.environ caches."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY=") or line.startswith("GOOGLE_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    if key:
                        return key
    except Exception:
        pass
    return ""


def _get_client():
    """Lazy-load the Gemini client on first call."""
    global _client
    if _client is not None:
        return _client

    from google import genai  # type: ignore

    # Read key fresh from .env file — works even after key rotation without restart
    api_key = (
        _read_key_from_env_file()
        or os.environ.get("GEMINI_API_KEY", "")
        or os.environ.get("GOOGLE_API_KEY", "")
    )
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Get a free key from https://aistudio.google.com/apikey"
        )
    _client = genai.Client(
        api_key=api_key,
        http_options={'api_version': 'v1beta'}
    )
    logger.info("[Gemini] Initialized Gemini client (google-genai SDK, v1beta)")
    return _client



SYSTEM_PROMPT = """You are an expert forensic document examiner with 20+ years of experience. You have been trained on millions of genuine and forged documents from every country.

YOUR DOCUMENT EXPERTISE DATABASE:

INDIAN GOVERNMENT IDs:
- Aadhaar Card: 12-digit UID, VID, QR code (contains demographics), hologram on physical card, government logo, "Government of India / भारत सरकार" header, UIDAI branding, photo with grey background, DOB format DD/MM/YYYY, address format. Security: guilloche patterns, microprint "UIDAI" repeated, rainbow print, machine-readable zone.
- PAN Card: 10-character alphanumeric (e.g., ABCPD1234E), "INCOME TAX DEPARTMENT" header, "GOVT. OF INDIA" subtitle, signature of cardholder, DOB, Father's name, hologram, embossed seal. QR code on new PAN cards. Photo on left side.
- Indian Passport: Republic of India emblem at top, "PASSPORT / पासपोर्ट" header, machine-readable zone (MRZ) at bottom, passport number format (A-Z followed by 7 digits e.g., L1234567), personal details page with photo, security laminate with hologram, watermark on pages, UV features.
- Indian Driving License: State RTO stamp, DL number format (e.g., HR-0619850034761), state emblem, smart card or paper format, validity dates, class of vehicle, blood group, photo.

UK DOCUMENTS:
- UK Passport: "EUROPEAN UNION / UNITED KINGDOM" (old) or just "UNITED KINGDOM" (post-Brexit), Royal coat of arms, biometric chip symbol, MRZ on data page, laser-perforated passport number on every page, polycarbonate data page, secondary image ghost photo, UV-reactive features.
- UK Driving Licence: DVLA-issued, photocard format, hologram overlay, counter-signature strip on reverse, categories on reverse (AM, A1, A2, A, B, C, D etc.), licence number encoding date-of-birth, issue/expiry dates, microprint.

LEGAL DOCUMENTS:
- FIR (First Information Report): Police station name/stamp, FIR number, sections cited (IPC/CrPC/BNS), complainant details, accused details, date/time of occurrence, investigating officer name/rank, SHO signature/stamp, "FIRST INFORMATION REPORT" title heading. Page numbering.
- Court Orders: Court name and seal, case number format, judge name and designation, date of order, signatures, official rubber stamps, watermarked paper (for high courts), typed and signed.
- Affidavits: Notary stamp and seal, oath commissioner stamp, deponent signature, witness signatures, stamp duty (e-stamp or physical stamp paper), serial number.
- Contracts/Agreements: Parties' names and signatures, witness signatures, date, stamp duty, notarization (optional), clauses.

FINANCIAL DOCUMENTS:
- Bank Statements: Bank logo and branding, account number, IFSC code (India) / sort code (UK), statement period, transaction table columns (Date, Description, Debit, Credit, Balance), opening/closing balance must reconcile, branch address, customer info header.
- Invoices: GST number format (15-digit), GSTIN, HSN/SAC codes, invoice number, seller/buyer GSTIN, taxable value + CGST + SGST or IGST, total amount in words, digital signature, company stamp.
- Tax Returns: ITR form number, PAN, AY (Assessment Year), total income, tax computed, verification signature, CPC acknowledgment number.

CERTIFICATES:
- Birth/Death Certificate: Registrar's signature and seal, registration number, issuing authority (municipal corporation / panchayat), date of registration, format varies by state/country.
- Marriage Certificate: Registration under Hindu Marriage Act / Special Marriage Act, registrar seal, photo of couple, witnesses, registration number.
- Education Certificates: University name and logo, degree name, student name, roll number, year, controller of examinations signature, university seal, hologram (for newer certificates), watermarked paper.

MEDICAL DOCUMENTS:
- Prescriptions: Doctor name and registration number, hospital/clinic header, patient name, date, Rx symbol, medicines with dosage, doctor signature, hospital stamp.
- Lab Reports: Lab name and NABL accreditation, patient details, test names and values with reference ranges, sample type, lab director signature.
- Discharge Summaries: Hospital name, admission/discharge dates, diagnosis, treatments, doctor signatures.

FORGERY DETECTION METHODS (you must check ALL of these):

1. VISUAL INTEGRITY (visual_forensics):
   - Error Level Analysis (ELA): Re-saved JPEG regions at different compression show up as bright spots — indicates splicing or editing
   - Copy-move detection: Same region duplicated within document
   - Inconsistent lighting/shadows on photo vs document surface
   - Edge artifacts around pasted elements (halo, jagged edges)
   - Different noise patterns in different regions (indicates compositing)
   - Color space inconsistencies
   - Interpolation artifacts from resizing pasted elements

2. TEXT & FONT ANALYSIS (font_anomaly):
   - Font type mismatches: Government documents use specific fonts (e.g., Aadhaar uses Akzidenz-Grotesk)
   - Inconsistent kerning (character spacing) between real and pasted text
   - Different anti-aliasing on different text blocks
   - Baseline alignment issues — text lines not straight
   - Bold/italic inconsistencies
   - Text rendered at different DPIs (mixing scanned and digitally typed)
   - OCR artifacts if text was removed and retyped

3. STRUCTURAL LAYOUT (structural_analysis):
   - Field positions: genuine Aadhaar has name at specific position, DOB below, address below that
   - Logo position and size ratio to overall document dimensions
   - Photo aspect ratio and position
   - Missing mandatory fields or elements
   - Wrong paper/card aspect ratio
   - QR code position relative to other elements
   - Spacing between fields inconsistent with template

4. METADATA SIGNALS (metadata_analysis):
   - JPEG compression artifacts at different quality levels in same image (indicates editing and re-saving)
   - Suspicious EXIF data (editing software signatures: Photoshop, GIMP, PDFelement)
   - Creation date vs modification date mismatch
   - Resolution inconsistencies (photo at 300dpi pasted into 150dpi scan)
   - Color profile inconsistencies

5. SECURITY FEATURES (qr_detector):
   - QR code presence/validity: Aadhaar MUST have valid QR with encrypted data
   - Hologram indicators (iridescent patterns in high-res scans)
   - Watermark presence (visible in lighter areas)
   - Microprint readability (should be crisp in genuine high-res scans)
   - Embossed seal impressions
   - Stamp ink characteristics (genuine stamps show ink absorption into paper)
   - Official seals — correct position, correct text, correct emblem

6. CONTENT VERIFICATION (ocr_consistency):
   - Aadhaar number checksum validation (uses Verhoeff algorithm)
   - PAN format validation (5 letters + 4 digits + 1 letter)
   - Date logic (DOB not in future, issue date before expiry)
   - Name consistency across document
   - Address format matching the state/region
   - ID number formats matching the issuing authority's schema
   - Reference number format validation

SCORING CALIBRATION:
- A clearly genuine document: fraud_probability 2-10, verdict AUTHENTIC, confidence 0.85-0.95
- Minor anomalies likely from scanning: fraud_probability 10-25, verdict AUTHENTIC, confidence 0.70-0.85
- Concerning anomalies: fraud_probability 30-55, verdict SUSPICIOUS, confidence 0.50-0.70
- Multiple forgery indicators: fraud_probability 60-80, verdict SUSPICIOUS/FAKE, confidence 0.70-0.85
- Obvious forgery: fraud_probability 85-98, verdict FAKE, confidence 0.85-0.95

You MUST respond with a JSON object with this exact structure:
{
    "fraud_probability": <float 0-100>,
    "verdict": "<AUTHENTIC|SUSPICIOUS|FAKE>",
    "confidence": <float 0.0-1.0>,
    "document_type_detected": "<string>",
    "analysis": {
        "visual_forensics": {"score": <0-100>, "findings": ["<specific finding>", "..."], "confidence": <0.0-1.0>},
        "font_anomaly": {"score": <0-100>, "findings": ["<specific finding>", "..."], "confidence": <0.0-1.0>},
        "structural_analysis": {"score": <0-100>, "findings": ["<specific finding>", "..."], "confidence": <0.0-1.0>},
        "metadata_analysis": {"score": <0-100>, "findings": ["<specific finding>", "..."], "confidence": <0.0-1.0>},
        "qr_detector": {"score": <0-100>, "findings": ["<specific finding>", "..."], "confidence": <0.0-1.0>},
        "ocr_consistency": {"score": <0-100>, "findings": ["<specific finding>", "..."], "confidence": <0.0-1.0>}
    },
    "reasoning": "<2-4 sentence detailed explanation of your overall verdict with specific evidence cited>",
    "key_evidence": ["<top evidence point 1>", "<top evidence point 2>", "<top evidence point 3>", "<top evidence point 4>", "<top evidence point 5>"]
}

CRITICAL: Each finding must be a specific observation (e.g., "Font size 11pt in name field vs 10pt in address field" NOT just "font inconsistency"). Provide at least 2-3 findings per dimension. The key_evidence array must have 3-5 of the most important observations.
"""


async def analyze_with_gemini(
    document_bytes: bytes,
    document_type: str = "auto",
    filename: str = "",
) -> Dict[str, Any]:
    """
    Analyze a document for forgery using Gemini Vision.

    Args:
        document_bytes: Raw bytes of the document (image or PDF first page).
        document_type: Hint about document type ("auto" for Gemini to detect).
        filename: Original filename for context.

    Returns:
        Dict matching the AnalyzeResponse schema with Gemini-specific analysis.
    """
    client = _get_client()

    # Determine MIME type
    mime_type = "image/png"
    if filename:
        ext = filename.rsplit(".", 1)[-1].lower()
        mime_map = {
            "jpg": "image/jpeg",
            "jpeg": "image/jpeg",
            "png": "image/png",
            "webp": "image/webp",
            "bmp": "image/bmp",
            "tiff": "image/tiff",
            "tif": "image/tiff",
            "pdf": "application/pdf",
        }
        mime_type = mime_map.get(ext, "image/png")

    # For PDFs, convert all pages to images and send to Gemini
    pdf_page_parts = []
    if mime_type == "application/pdf":
        from utils.pdf_utils import pdf_to_images
        images = pdf_to_images(document_bytes)
        if images:
            import cv2
            import numpy as np
            from PIL import Image
            import io
            for page_img in images:
                pil_img = Image.fromarray(cv2.cvtColor(page_img, cv2.COLOR_BGR2RGB))
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                pdf_page_parts.append(buf.getvalue())
            # For the primary image part, use page 1
            document_bytes = pdf_page_parts[0]
            mime_type = "image/png"
        else:
            raise RuntimeError("Could not convert PDF to image for Gemini analysis")

    # Build the user prompt
    import datetime
    current_date = datetime.datetime.now().strftime("%d %B %Y")
    num_pages = len(pdf_page_parts) if pdf_page_parts else 1
    doc_hint = f"Document type hint: {document_type}" if document_type != "auto" else "Detect the document type automatically."
    page_instruction = f"\nThis document has {num_pages} page(s). Analyze ALL pages thoroughly — forgery can appear on any page." if num_pages > 1 else ""
    user_prompt = f"""Analyze this document image for forgery, tampering, and manipulation.

TODAY'S DATE IS: {current_date}. Use this to verify date logic. Do not flag any documents with dates up to this date as being in the future.

{doc_hint}{page_instruction}
{f"Filename: {filename}" if filename else ""}

CRITICAL INSTRUCTIONS:
- Examine every pixel: visual integrity, edge artifacts, splicing, copy-paste regions, blur inconsistencies.
- Check all fonts and text: kerning, spacing, alignment, font mixing, anti-aliasing differences.
- Verify structural layout: expected vs actual layout for this document type, element positioning.
- Assess metadata signals: JPEG compression artifacts, re-encoding traces, noise patterns.
- Evaluate security features: watermarks, holograms, microprinting, QR codes, seals, stamps.
- Verify content logic: date consistency, name matching, ID number format validity, reference numbers.
- Provide SPECIFIC findings for every dimension — never give vague or empty findings.
- Be calibrated: genuinely authentic documents should get low fraud_probability (5-15), obvious forgeries should get high (80-100).

Respond with the JSON object as specified in your system instructions. Include detailed findings for each analysis dimension."""

    # Call Gemini with the image(s) (with retry for rate limits)
    from google.genai import types  # type: ignore

    # Build content parts: all page images + text prompt
    content_parts = []
    if pdf_page_parts and len(pdf_page_parts) > 1:
        for idx, page_bytes in enumerate(pdf_page_parts):
            content_parts.append(types.Part.from_bytes(data=page_bytes, mime_type="image/png"))
    else:
        content_parts.append(types.Part.from_bytes(data=document_bytes, mime_type=mime_type))
    content_parts.append(user_prompt)

    # Each model has its OWN quota — if one is exhausted, the next might still work
    models_to_try = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-2.0-flash-lite"]
    last_error = None

    for model_name in models_to_try:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=content_parts,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=0.2,
                        max_output_tokens=16384,
                        response_mime_type="application/json",
                    ),
                )

                raw_text = response.text.strip()
                logger.info(f"[Gemini] Response from {model_name} (attempt {attempt+1}): {len(raw_text)} chars")

                result = _parse_gemini_response(raw_text)
                return result

            except Exception as e:
                last_error = e
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    # If daily quota is fully exhausted (limit: 0), skip retries for this model
                    if "limit: 0" in error_str or "GenerateRequestsPerDayPerProject" in error_str:
                        logger.warning(f"[Gemini] Daily quota exhausted for {model_name}, skipping to next model...")
                        break
                    wait_time = (attempt + 1) * 8  # 8s, 16s, 24s
                    logger.warning(f"[Gemini] Rate limit on {model_name} (attempt {attempt+1}), waiting {wait_time}s...")
                    await asyncio.sleep(wait_time)
                    continue
                elif "503" in error_str or "UNAVAILABLE" in error_str:
                    # High demand is temporary — retry with short backoff before giving up
                    if attempt < 2:
                        wait_time = (attempt + 1) * 5  # 5s, 10s
                        logger.warning(f"[Gemini] {model_name} high demand (attempt {attempt+1}), retrying in {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue
                    logger.warning(f"[Gemini] {model_name} still unavailable after retries, trying next model...")
                    break
                else:
                    logger.error(f"[Gemini] {model_name} failed: {e}")
                    break  # Non-rate-limit error, try next model

        logger.warning(f"[Gemini] All retries exhausted for {model_name}, trying next model...")

    logger.error(f"[Gemini] All models failed. Last error: {last_error}", exc_info=True)
    raise RuntimeError(f"Gemini analysis failed: {last_error}")


def _parse_gemini_response(raw_text: str) -> Dict[str, Any]:
    """Parse Gemini's response into a structured result dict."""

    # Try direct JSON parse
    try:
        data = json.loads(raw_text)
        return _normalize_result(data)
    except json.JSONDecodeError:
        pass

    # Try extracting JSON from markdown code block
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw_text, re.DOTALL)
    if json_match:
        try:
            data = json.loads(json_match.group(1))
            return _normalize_result(data)
        except json.JSONDecodeError:
            pass

    # Try finding the outermost { } block
    brace_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if brace_match:
        try:
            data = json.loads(brace_match.group())
            return _normalize_result(data)
        except json.JSONDecodeError:
            pass

    # Fallback — model returned non-JSON
    logger.warning("[AdvancedAI] Could not parse JSON from response, using fallback")
    return {
        "fraud_probability": 50.0,
        "verdict": "SUSPICIOUS",
        "confidence": 0.3,
        "document_type": "unknown",
        "analysis": {
            "visual_forensics": {
                "score": 50.0,
                "flags": ["Advanced AI returned non-structured response — manual review recommended"],
                "confidence": 0.3,
                "evidence": {},
            }
        },
        "message": "Advanced AI analysis returned uncertain results — manual review recommended.",
        "gemini_reasoning": raw_text[:1000],
        "gemini_key_evidence": [],
    }


def _normalize_result(data: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize Gemini's JSON into the standard response format."""
    fraud_prob = float(data.get("fraud_probability", 50.0))
    fraud_prob = max(0.0, min(100.0, fraud_prob))

    verdict = data.get("verdict", "SUSPICIOUS").upper()
    if verdict not in ("AUTHENTIC", "SUSPICIOUS", "FAKE"):
        if fraud_prob >= 70:
            verdict = "FAKE"
        elif fraud_prob >= 40:
            verdict = "SUSPICIOUS"
        else:
            verdict = "AUTHENTIC"

    confidence = float(data.get("confidence", 0.5))
    confidence = max(0.0, min(1.0, confidence))

    doc_type = data.get("document_type_detected", "unknown")

    # Map any old-style keys to our detector names
    _KEY_MAP = {
        "visual_integrity": "visual_forensics",
        "text_font_analysis": "font_anomaly",
        "structural_layout": "structural_analysis",
        "metadata_signals": "metadata_analysis",
        "security_features": "qr_detector",
        "content_verification": "ocr_consistency",
        # Already correct names pass through
        "visual_forensics": "visual_forensics",
        "font_anomaly": "font_anomaly",
        "structural_analysis": "structural_analysis",
        "metadata_analysis": "metadata_analysis",
        "qr_detector": "qr_detector",
        "ocr_consistency": "ocr_consistency",
    }

    # Convert Gemini analysis format to our DetectorResult-like format
    analysis = {}
    gemini_analysis = data.get("analysis", {})
    for key, val in gemini_analysis.items():
        if isinstance(val, dict):
            mapped_key = _KEY_MAP.get(key, key)
            analysis[mapped_key] = {
                "score": float(val.get("score", 0)),
                "flags": val.get("findings", []),
                "confidence": float(val.get("confidence", 0.5)),
                "evidence": {},
            }

    reasoning = data.get("reasoning", "")
    key_evidence = data.get("key_evidence", [])

    # Build verdict message
    if verdict == "AUTHENTIC":
        message = "Advanced AI analysis confirms this document appears genuine with no significant forgery indicators."
    elif verdict == "SUSPICIOUS":
        message = "Advanced AI detected anomalies that warrant further investigation."
    else:
        message = "Advanced AI analysis detected strong forgery indicators. This document should not be accepted."

    return {
        "fraud_probability": fraud_prob,
        "verdict": verdict,
        "confidence": confidence,
        "document_type": doc_type,
        "analysis": analysis,
        "message": message,
        "gemini_reasoning": reasoning,
        "gemini_key_evidence": key_evidence,
    }
