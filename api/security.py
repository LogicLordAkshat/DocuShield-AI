"""
API Key Authentication for DocuShield AI Forensics Platform
"""
from fastapi import Security, HTTPException, status
from fastapi.security import APIKeyHeader
from typing import Optional
import os

# API Key header
api_key_header = APIKeyHeader(name="x-api-key", auto_error=False)


def get_api_keys() -> list[str]:
    """Get valid API keys from environment"""
    api_keys_str = os.getenv("API_KEYS", "")
    if not api_keys_str:
        return []
    return [key.strip() for key in api_keys_str.split(",") if key.strip()]


async def require_api_key(api_key: Optional[str] = Security(api_key_header)) -> str:
    """
    Validate API key from x-api-key header.

    Returns:
        The validated API key

    Raises:
        HTTPException: If API key is missing or invalid
    """
    valid_keys = get_api_keys()

    # If no API keys configured, allow all requests (development mode)
    if not valid_keys:
        return "dev-mode"

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Include x-api-key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if api_key not in valid_keys:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid API key",
        )

    return api_key
