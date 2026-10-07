"""
PDF processing utilities
"""
import io
from typing import List
import numpy as np
from PIL import Image
from pdf2image import convert_from_bytes
import pypdf

from core.exceptions import PDFProcessingError
from utils.logger import logger


def pdf_to_images(pdf_bytes: bytes, dpi: int = 300) -> List[np.ndarray]:
    """
    Convert PDF to list of images (one per page)
    
    Args:
        pdf_bytes: Raw PDF bytes
        dpi: Resolution for conversion
    
    Returns:
        List of images as numpy arrays
    """
    try:
        # Convert PDF to PIL Images
        pil_images = convert_from_bytes(pdf_bytes, dpi=dpi)
        
        # Convert to numpy arrays
        images = [np.array(img) for img in pil_images]
        
        logger.info(f"Converted PDF to {len(images)} image(s)")
        return images
        
    except Exception as e:
        raise PDFProcessingError(f"Failed to convert PDF to images: {e}")


def extract_pdf_metadata(pdf_bytes: bytes) -> dict:
    """
    Extract metadata from PDF.
    Returns an empty dict for non-PDF files (images, etc.) without warnings.
    """
    if not is_pdf(pdf_bytes):
        return {}
    try:
        pdf_file = io.BytesIO(pdf_bytes)
        reader = pypdf.PdfReader(pdf_file)
        
        metadata = {}
        if reader.metadata:
            metadata = {
                "title": reader.metadata.get("/Title", ""),
                "author": reader.metadata.get("/Author", ""),
                "creator": reader.metadata.get("/Creator", ""),
                "producer": reader.metadata.get("/Producer", ""),
                "creation_date": reader.metadata.get("/CreationDate", ""),
                "modification_date": reader.metadata.get("/ModDate", ""),
            }
        
        metadata["page_count"] = len(reader.pages)
        
        return metadata
        
    except Exception as e:
        logger.warning(f"Failed to extract PDF metadata: {e}")
        return {}


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """Extract all text from PDF. Returns empty string for non-PDF files."""
    if not is_pdf(pdf_bytes):
        return ""
    try:
        pdf_file = io.BytesIO(pdf_bytes)
        reader = pypdf.PdfReader(pdf_file)
        
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        return text.strip()
        
    except Exception as e:
        logger.warning(f"Failed to extract PDF text: {e}")
        return ""


def is_pdf(file_bytes: bytes) -> bool:
    """Check if file is a PDF"""
    return file_bytes.startswith(b"%PDF")
