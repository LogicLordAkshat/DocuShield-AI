"""
Image processing utilities
"""
import cv2
import numpy as np
from PIL import Image
import pytesseract
from typing import Tuple, Optional
import os

from core.constants import MAX_IMAGE_DIMENSION, MIN_IMAGE_DIMENSION, TARGET_DPI
from core.exceptions import InvalidImageError
from utils.logger import logger

# Set Tesseract path for Windows if not already in PATH
_TESSERACT_CANDIDATES = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
for _tpath in _TESSERACT_CANDIDATES:
    if os.path.exists(_tpath):
        pytesseract.pytesseract.tesseract_cmd = _tpath
        break


def normalize_image(image: np.ndarray) -> np.ndarray:
    """
    Normalize image for processing
    - Convert to RGB if needed
    - Resize if too large/small
    - Ensure proper dtype
    """
    try:
        # Convert to RGB if grayscale or RGBA
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Check dimensions
        height, width = image.shape[:2]
        
        # Resize if too large
        if max(height, width) > MAX_IMAGE_DIMENSION:
            scale = MAX_IMAGE_DIMENSION / max(height, width)
            new_width = int(width * scale)
            new_height = int(height * scale)
            image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
            logger.debug(f"Resized image from {width}x{height} to {new_width}x{new_height}")
        
        # Reject if too small
        if min(height, width) < MIN_IMAGE_DIMENSION:
            raise InvalidImageError(
                f"Image too small ({width}x{height}). Minimum dimension: {MIN_IMAGE_DIMENSION}px"
            )
        
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1 else image.astype(np.uint8)
        
        return image
        
    except Exception as e:
        raise InvalidImageError(f"Failed to normalize image: {e}")


def extract_text_from_image(image: np.ndarray, lang: str = "eng") -> str:
    """
    Extract text from image using Tesseract OCR
    
    Args:
        image: Input image as numpy array
        lang: Language(s) for OCR (e.g., "eng", "eng+hin")
    
    Returns:
        Extracted text
    """
    try:
        # Convert to PIL Image
        if isinstance(image, np.ndarray):
            image_pil = Image.fromarray(image)
        else:
            image_pil = image
        
        # Run OCR
        text = pytesseract.image_to_string(image_pil, lang=lang)
        return text.strip()
        
    except Exception as e:
        logger.warning(f"OCR extraction failed: {e}")
        return ""


def calculate_image_quality(image: np.ndarray) -> float:
    """
    Calculate image quality score using Laplacian variance
    
    Returns:
        Quality score (higher = sharper/better quality)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return float(laplacian_var)


def resize_image(
    image: np.ndarray,
    target_size: Tuple[int, int],
    keep_aspect_ratio: bool = True
) -> np.ndarray:
    """
    Resize image to target size
    
    Args:
        image: Input image
        target_size: (width, height)
        keep_aspect_ratio: Whether to maintain aspect ratio
    
    Returns:
        Resized image
    """
    if keep_aspect_ratio:
        height, width = image.shape[:2]
        target_width, target_height = target_size
        
        # Calculate aspect ratio
        aspect = width / height
        target_aspect = target_width / target_height
        
        if aspect > target_aspect:
            # Width is limiting
            new_width = target_width
            new_height = int(new_width / aspect)
        else:
            # Height is limiting
            new_height = target_height
            new_width = int(new_height * aspect)
        
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # Pad to target size
        if new_width < target_width or new_height < target_height:
            padded = np.zeros((target_height, target_width, 3), dtype=np.uint8)
            y_offset = (target_height - new_height) // 2
            x_offset = (target_width - new_width) // 2
            padded[y_offset:y_offset+new_height, x_offset:x_offset+new_width] = resized
            return padded
        else:
            return resized
    else:
        return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)


def apply_clahe(image: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    for better feature extraction
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return enhanced


def detect_edges(image: np.ndarray) -> np.ndarray:
    """Detect edges using Canny edge detection"""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    return edges


def compute_image_hash(image: np.ndarray) -> str:
    """
    Compute perceptual hash of image
    Useful for duplicate/stock image detection
    """
    import imagehash
    
    # Convert to PIL
    pil_image = Image.fromarray(image)
    
    # Compute hash
    hash_value = imagehash.average_hash(pil_image)
    return str(hash_value)
