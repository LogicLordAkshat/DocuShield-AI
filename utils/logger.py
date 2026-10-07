"""
Logging configuration and utilities
"""
import logging
import sys
from typing import Any, Dict
from pythonjsonlogger import jsonlogger
from core import settings


class CustomJsonFormatter(jsonlogger.JsonFormatter):
    """Custom JSON formatter with additional fields"""
    
    def add_fields(self, log_record: Dict[str, Any], record: logging.LogRecord, message_dict: Dict[str, Any]) -> None:
        super().add_fields(log_record, record, message_dict)
        
        # Add environment
        log_record["environment"] = settings.environment.value
        log_record["service"] = "docushield-ai"
        
        # Add level name
        log_record["level"] = record.levelname


def setup_logging() -> logging.Logger:
    """Setup logging configuration"""
    
    # Get logger
    logger = logging.getLogger("docushield")
    logger.setLevel(getattr(logging, settings.log_level.upper()))
    
    # Remove existing handlers
    logger.handlers.clear()
    
    # Reconfigure stdout for utf-8 on Windows
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    
    if settings.environment == "production":
        # Use JSON formatter for production (CloudWatch friendly)
        formatter = CustomJsonFormatter(
            "%(timestamp)s %(level)s %(name)s %(message)s",
            rename_fields={"timestamp": "@timestamp"}
        )
    else:
        # Use simple formatter for development
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
    
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Add CloudWatch handler only when actually running inside AWS Lambda
    import os
    is_lambda = bool(os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    if settings.environment.value == "production" and is_lambda:
        try:
            import watchtower
            cloudwatch_handler = watchtower.CloudWatchLogHandler(
                log_group=f"/aws/lambda/{settings.cloudwatch_namespace}",
                stream_name="{strftime:%Y-%m-%d}"
            )
            cloudwatch_handler.setFormatter(formatter)
            logger.addHandler(cloudwatch_handler)
        except Exception as e:
            logger.warning(f"Failed to setup CloudWatch logging: {e}")
    
    return logger


# Create global logger instance
logger = setup_logging()
