"""Utility functions for the IntelliCourse application."""

import time
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from functools import wraps

logger = logging.getLogger(__name__)


def timing_decorator(func):
    """Decorator to measure function execution time."""

    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            execution_time = end_time - start_time

            logger.info(f"{func.__name__} executed in {execution_time:.2f} seconds")

            # Add timing info to result if it's a dict
            if isinstance(result, dict):
                result["processing_time"] = execution_time

            return result

        except Exception as e:
            end_time = time.time()
            execution_time = end_time - start_time
            logger.error(
                f"{func.__name__} failed after {execution_time:.2f} seconds: {str(e)}"
            )
            raise

    return wrapper


def get_current_timestamp() -> str:
    """Get current timestamp in ISO format."""
    return datetime.now().isoformat()


def sanitize_query(query: str) -> str:
    """Sanitize user query by removing potentially harmful content."""
    if not query:
        return ""

    # Basic sanitization - remove excessive whitespace
    sanitized = query.strip()

    # Limit query length
    max_length = 1000
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
        logger.warning(f"Query truncated to {max_length} characters")

    return sanitized


def format_error_response(
    error_message: str, detail: Optional[str] = None
) -> Dict[str, Any]:
    """Format error response."""
    return {
        "error": error_message,
        "detail": detail,
        "timestamp": get_current_timestamp(),
    }


def validate_environment_variables() -> Dict[str, bool]:
    """Validate that required environment variables are set."""
    from app.core.config import get_settings

    settings = get_settings()

    validation_results = {
        "pinecone_api_key": bool(settings.pinecone_api_key),
        "tavily_api_key": bool(settings.tavily_api_key),
        "llm_api_key": bool(settings.google_api_key or settings.groq_api_key),
    }

    return validation_results


def log_query_stats(query: str, response: Dict[str, Any]):
    """Log query statistics for monitoring."""
    stats = {
        "query_length": len(query),
        "source_tool": response.get("source_tool", "unknown"),
        "query_type": response.get("query_type", "unknown"),
        "processing_time": response.get("processing_time", 0),
        "context_count": len(response.get("retrieved_context", [])),
    }

    logger.info(f"Query stats: {stats}")


def create_health_response(status: str = "healthy") -> Dict[str, Any]:
    """Create standardized health check response."""
    from app.core.config import get_settings

    settings = get_settings()

    return {
        "status": status,
        "timestamp": get_current_timestamp(),
        "version": settings.app_version,
        "app_name": settings.app_name,
    }
