"""
System constants
"""

# Image processing
MAX_IMAGE_DIMENSION = 4096
MIN_IMAGE_DIMENSION = 100
TARGET_DPI = 300

# ELA (Error Level Analysis)
ELA_QUALITY = 90
ELA_SCALE = 15

# Noise analysis
NOISE_WINDOW_SIZE = 7
NOISE_THRESHOLD = 0.15

# OCR
OCR_CONFIDENCE_THRESHOLD = 60
LEVENSHTEIN_THRESHOLD = 0.3

# CNN Detection
CNN_INPUT_SIZE = (224, 224)
CNN_BATCH_SIZE = 1
CNN_CONFIDENCE_THRESHOLD = 0.7

# Diffusion Detection
DIFFUSION_FREQ_THRESHOLD = 0.4
DIFFUSION_CONFIDENCE_THRESHOLD = 0.6

# Supported MIME types
MIME_TYPES = {
    "pdf": "application/pdf",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "tiff": "image/tiff",
    "bmp": "image/bmp",
    "webp": "image/webp",
}

# Document type patterns (for auto-detection)
DOCUMENT_PATTERNS = {
    "aadhaar": [
        r"unique identification authority",
        r"uidai",
        r"aadhaar",
        r"\d{4}\s\d{4}\s\d{4}",
    ],
    "pan": [
        r"permanent account number",
        r"income tax department",
        r"[A-Z]{5}\d{4}[A-Z]",
    ],
    "bank_statement": [
        r"bank statement",
        r"account statement",
        r"transaction",
        r"balance",
        r"deposit",
        r"withdrawal",
    ],
    "medical": [
        r"medical report",
        r"lab report",
        r"test report",
        r"patient",
        r"doctor",
        r"hospital",
        r"diagnosis",
        r"prescription",
        r"clinic",
        r"physician",
        r"blood\s*test",
        r"haemoglobin|hemoglobin",
        r"pathology",
        r"radiology",
        r"x[\-\s]?ray",
        r"ultrasound",
        r"MRI\b",
    ],
    "invoice": [
        r"invoice",
        r"bill",
        r"gst",
        r"tax invoice",
        r"total amount",
    ],
    "legal": [
        r"affidavit",
        r"agreement",
        r"contract",
        r"deed",
        r"court",
        r"legal",
        r"hereby",
        r"witness",
        r"notary",
        r"stamp duty",
    ],
    "certificate": [
        r"certificate",
        r"certify",
        r"awarded",
        r"this is to certify",
        r"birth certificate",
        r"death certificate",
        r"marriage certificate",
    ],
    "passport": [
        r"passport",
        r"republic of india",
        r"nationality",
        r"place of birth",
        r"date of issue",
        r"date of expiry",
    ],
    "driving_license": [
        r"driving licen[cs]e",
        r"dl no",
        r"class of vehicle",
        r"transport authority",
        r"motor vehicles act",
    ],
}

# Verdict messages
VERDICT_MESSAGES = {
    "AUTHENTIC": "Document appears authentic. No significant forgery indicators detected.",
    "SUSPICIOUS": "Document shows suspicious indicators. Manual review recommended.",
    "FAKE": "Document shows strong indicators of forgery or manipulation.",
}

# Suspicious software (metadata — checked in metadata_analyzer.py)
SUSPICIOUS_SOFTWARE = [
    "photoshop",
    "gimp",
    "paint.net",
    "pixlr",
    "canva",
    "affinity",
]

# Template matching threshold
TEMPLATE_MATCH_THRESHOLD = 0.85
