"""
PaddleOCR utility wrapper — used by AI ID detection pipeline.
Separate from Tesseract (pytesseract) used by the existing forgery pipeline.
Migrated from document_forgery/backend/utils/image_utils.py
"""
import os
import cv2
import tempfile
import numpy as np

try:
    from paddleocr import PaddleOCR
    _ocr_engine = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
except Exception as e:
    _ocr_engine = None


def extract_ocr_from_path(image_path: str):
    """
    Use PaddleOCR to extract text blocks and bounding boxes from a file path.
    Returns:
       text_blocks (list): extracted text strings
       bounding_boxes (list): [[P1,P2,P3,P4]...] 4-point coordinate boxes
    """
    if _ocr_engine is None:
        return [], []

    try:
        result = _ocr_engine.ocr(image_path, cls=True)
        text_blocks = []
        bounding_boxes = []
        if result and result[0]:
            for line in result[0]:
                bbox = line[0]       # [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                text = line[1][0]    # text string
                text_blocks.append(text)
                bounding_boxes.append(bbox)
        return text_blocks, bounding_boxes
    except Exception:
        return [], []


def extract_ocr_from_array(image: np.ndarray):
    """
    Use PaddleOCR on a numpy image array by saving to a temp file first.
    Returns:
       text_blocks (list), bounding_boxes (list)
    """
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp_path = tmp.name

        # Convert RGB (DocuShield convention) to BGR for OpenCV save
        if len(image.shape) == 3 and image.shape[2] == 3:
            img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = image
        cv2.imwrite(tmp_path, img_bgr)

        return extract_ocr_from_path(tmp_path)
    except Exception:
        return [], []
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
