"""Utils package"""
from .logger import logger

# image_utils and pdf_utils are imported lazily to avoid pytesseract
# crashing on Python 3.14 (find_loader removed from pkgutil).
# Import them directly where needed: from utils.image_utils import ...

__all__ = [
    "logger",
]
