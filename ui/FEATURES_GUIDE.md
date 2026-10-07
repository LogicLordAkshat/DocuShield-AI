# DocuShield AI — Features & Metrics Reference

> **AI-Powered Document Forensics Platform**  
> A complete reference guide for every signal, detector, feature, and metric surfaced in the analysis output.  
> Use this document to understand what each score means, how verdicts are reached, and how the underlying models were trained.

---

## Table of Contents

1. [Forgery Detection Pipeline](#forgery-detection-pipeline)
2. [AI-Generated ID Detection Pipeline](#ai-generated-id-detection-pipeline)
3. [Model Performance](#model-performance)
4. [Processing Time](#processing-time)

---

## Forgery Detection Pipeline

### Detectors

| Detector | Display Name | What It Does |
|----------|-------------|--------------|
| `visual_forensics` | Image Tampering Check | Detects edited regions using compression analysis (ELA), copy-move detection, and JPEG ghost analysis. |
| `structural_analysis` | Document Structure Check | Checks if the document layout and field proportions match those of legitimate documents. |
| `metadata_analysis` | File Metadata Check | Examines embedded file metadata for editing software signatures (e.g. Photoshop, PDFelement). |
| `ocr_consistency` | Text Recognition Check | Reads all text and checks for garbled, missing, or inconsistent fields that genuine documents always contain. |
| `diffusion_artifacts` | AI Pattern Detection | Identifies frequency-domain patterns characteristic of AI image generators. |
| `cnn_detection` | Deep Learning Check | Uses EfficientNet deep learning to detect visual patterns invisible to hand-crafted rules. |
| `qr_detector` | QR Code Verification | Attempts to read and decode the QR code. Forged documents often contain invalid or absent QR codes. |
| `font_anomaly` | Font Consistency Check | Measures font metric consistency across the document. Cut-and-paste forgeries mix font sizes. |
| `face_anomaly` | Face Authenticity Check | Checks the face photo for artificial smoothness and perfect symmetry — signs of AI generation or compositing. |
| `forgery_detection` | Forgery Model Score | Overall probability score from the trained XGBoost forensic model. |

### Score Interpretation

Each detector returns a **risk score from 0–100**:

| Range | Meaning |
|-------|---------|
| 0–30 | Low risk — consistent with a genuine document |
| 31–60 | Moderate risk — some anomalies detected |
| 61–80 | High risk — significant tampering signals |
| 81–100 | Critical — strong evidence of forgery |

### Final Verdict

| Verdict | Condition |
|---------|-----------|
| `GENUINE` | XGBoost forgery probability < 40% |
| `SUSPICIOUS` | Forgery probability 40–65% |
| `FORGED` | Forgery probability > 65% |

---

## AI-Generated ID Detection Pipeline

### Detectors

| Detector | Display Name | What It Does |
|----------|-------------|--------------|
| `diffusion_score` | AI Diffusion Patterns | Detects spectral patterns characteristic of diffusion model outputs (Stable Diffusion, DALL-E, Midjourney). |
| `layout_score` | Layout Structure | Real ID cards have strict rectangular regions — card border, photo box, QR zone. AI IDs often have chaotic or missing structure. |
| `font_score` | Font Analysis | Genuine government IDs use a single consistent font. AI IDs often mix font sizes or have inconsistent character spacing. |
| `face_score` | Face Analysis | AI-generated faces are unnaturally smooth and too perfectly symmetric. Real passport photos have natural imperfections. |
| `ai_metadata_score` | AI Metadata | Checks the image file's metadata for AI tool signatures (Midjourney, DALL-E, Stable Diffusion, ComfyUI). |
| `qr_score` | QR Code | Attempts to decode the QR code. Forged or AI-generated QR codes are often unreadable. |
| `cnn_score` | Neural Network | Deep neural network scan capturing abstract patterns invisible to the human eye. |

### Raw Signal Features

These are the 47 low-level features fed into the XGBoost classifier:

#### Frequency Analysis (FFT)

| Feature | Name | Description |
|---------|------|-------------|
| `fft_total_energy` | Frequency Pattern Energy | Overall frequency energy. AI-generated images have distinct energy patterns that differ from real camera scans. |
| `fft_hf_energy` | High-Frequency Noise Level | High-frequency noise present in the image. Genuine scans have natural camera sensor noise; AI-generated images often lack this. |
| `fft_spectral_slope` | Spectral Signature | The slope of the frequency spectrum. Real photos follow a natural 1/f distribution; AI images deviate from this. |

#### Error Level Analysis (ELA)

| Feature | Name | Description |
|---------|------|-------------|
| `ela_mean` | Image Compression Anomaly | Detects regions that were digitally re-compressed — a key sign of editing or tampering. |
| `ela_std` | Compression Variation | Variance in compression levels across the image. Tampered regions stand out with elevated ELA values. |
| `ela_max` | Peak Compression Anomaly | Maximum ELA value in any single region. A high peak indicates a specific area was altered. |

#### Colour Channel Analysis

| Feature | Name | Description |
|---------|------|-------------|
| `sat_mean` | Colour Saturation Level | AI tools often produce images with unnaturally high or perfectly flat colour saturation compared to real scanned documents. |
| `sat_std` | Colour Saturation Variation | Natural documents have variation in saturation; AI images are often uniform. |
| `rb_corr` | Red-Blue Channel Balance | Statistical relationship between red and blue channels. AI images often have unnaturally uniform channel balance. |
| `rg_corr` | Red-Green Channel Balance | Statistical relationship between red and green channels. |
| `gb_corr` | Green-Blue Channel Balance | Statistical relationship between green and blue channels. |

#### Geometry & Sharpness

| Feature | Name | Description |
|---------|------|-------------|
| `img_width` | Image Width | AI generation tools output images at fixed sizes (512/768/1024 px). Exact power-of-two dimensions are flagged. |
| `img_height` | Image Height | AI generation tools output images at fixed sizes (512/768/1024 px). Exact power-of-two dimensions are flagged. |
| `aspect_ratio` | Aspect Ratio | Standard ID card aspect ratios (CR80) are 85.6×54 mm ≈ 1.586. Deviations are suspicious. |
| `sharpness` | Image Sharpness | Genuine documents scanned with a camera show natural focus variation. AI-generated IDs are often unnaturally sharp throughout. |

#### Noise Analysis

| Feature | Name | Description |
|---------|------|-------------|
| `noise_mean` | Background Noise Level | Real scanned documents contain camera sensor noise. AI images may be too clean or have artificial texture. |
| `noise_std` | Noise Consistency | Variance in noise levels. Natural images have spatially varying noise; AI images are often uniform. |
| `noise_quadrant_cv` | Noise Distribution | Coefficient of variation in noise across image quadrants. Detects unnaturally even noise patterns. |

#### Neural Network Feature Activations (CNN)

| Feature | Name | Description |
|---------|------|-------------|
| `cnn_mean` | Neural Network Feature Level | Average activation from EfficientNet — captures abstract visual patterns invisible to the human eye. |
| `cnn_std` | Neural Network Feature Variation | Spread of neural activations. High variation suggests complex visual content. |
| `cnn_max` | Neural Network Peak Activation | Peak activation from EfficientNet. Strong activations in specific layers correlate with AI generation artefacts. |

#### Edge & Gradient Analysis

| Feature | Name | Description |
|---------|------|-------------|
| `grad_mean` | Edge Sharpness | Mean gradient magnitude. AI-generated images often have unnaturally sharp or unnaturally soft edges. |
| `grad_std` | Edge Consistency | Consistency of edges across the image. Real ID photos have natural variation. |
| `edge_density` | Edge Density | Proportion of pixels flagged as edges. AI images may over- or under-produce edges in specific regions. |

### AI-ID Verdict & Confidence

| Verdict | Condition |
|---------|-----------|
| `GENUINE` | AI probability ≤ 25% (high-confidence genuine) |
| `UNCERTAIN` | AI probability 25–75% — routed to LLM review if available |
| `AI_GENERATED` | AI probability ≥ 75% (high-confidence AI) |

#### Confidence Source

| Source | Meaning |
|--------|---------|
| `high_confidence_genuine` | Model is certain the document is real (score ≤ 0.25) |
| `high_confidence_ai` | Model is certain the document is AI-generated (score ≥ 0.75) |
| `llm_review` | Score was in the uncertain band (0.25–0.75) — an LLM examined the document and gave a final verdict |
| `ml_uncertain` | Score was uncertain and no LLM was available |

