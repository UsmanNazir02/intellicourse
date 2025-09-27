"""Chat endpoints for the IntelliCourse API."""

import logging
from typing import Dict, Any

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import JSONResponse

from app.models.schemas import (
    QueryRequest,
    QueryResponse,
    HealthResponse,
    ErrorResponse,
)
from app.services.agent import IntelliCourseAgent
from app.services.retriever import CourseRetriever
from app.services.vector_store import VectorStoreService
from app.utils.helpers import (
    timing_decorator,
    sanitize_query,
    format_error_response,
    log_query_stats,
    create_health_response,
)

logger = logging.getLogger(__name__)

# Create router
router = APIRouter(prefix="/api/v1", tags=["chat"])

# Global variables for services (will be initialized in main.py)
vector_store_service: VectorStoreService = None
course_retriever: CourseRetriever = None
agent: IntelliCourseAgent = None


def get_agent() -> IntelliCourseAgent:
    """Dependency to get the agent instance."""
    if agent is None:
        raise HTTPException(
            status_code=503,
            detail="Service not initialized. Please check server startup logs.",
        )
    return agent


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    try:
        # Basic health check
        health_data = create_health_response()

        # Add service status checks if services are initialized
        if vector_store_service:
            try:
                stats = vector_store_service.get_index_stats()
                health_data["vector_store"] = {
                    "status": "healthy",
                    "vector_count": stats.get("total_vector_count", 0),
                }
            except Exception as e:
                health_data["vector_store"] = {"status": "unhealthy", "error": str(e)}

        return health_data

    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=503, detail="Health check failed")


@router.post("/chat", response_model=QueryResponse)
@timing_decorator
def chat_endpoint(
    request: QueryRequest, agent_service: IntelliCourseAgent = Depends(get_agent)
) -> QueryResponse:
    """
    Main chat endpoint for processing user queries.

    This endpoint accepts a user query and routes it through the appropriate
    tool (course retriever or web search) to provide an intelligent response.
    """
    try:
        # Sanitize the query
        sanitized_query = sanitize_query(request.query)

        if not sanitized_query:
            raise HTTPException(status_code=400, detail="Query cannot be empty")

        logger.info(f"Processing chat query: '{sanitized_query[:100]}...'")

        # Process the query through the agent
        response_data = agent_service.invoke(sanitized_query)

        # Create the response object
        response = QueryResponse(
            answer=response_data["answer"],
            source_tool=response_data["source_tool"],
            retrieved_context=response_data.get("retrieved_context", []),
            query_type=response_data.get("query_type"),
            processing_time=response_data.get("processing_time", 0),
        )

        # Log query statistics
        log_query_stats(sanitized_query, response_data)

        logger.info("Chat query processed successfully")
        return response

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing chat query: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing your query. Please try again.",
        )


@router.get("/stats")
async def get_stats() -> Dict[str, Any]:
    """Get system statistics."""
    try:
        stats = {
            "service_status": "running",
            "vector_store": None,
            "agent_status": "ready" if agent else "not_initialized",
        }

        # Add vector store stats if available
        if vector_store_service:
            try:
                vector_stats = vector_store_service.get_index_stats()
                stats["vector_store"] = {
                    "status": "healthy",
                    "total_vectors": vector_stats.get("total_vector_count", 0),
                    "dimension": vector_stats.get("dimension", 0),
                    "index_fullness": vector_stats.get("index_fullness", 0),
                }
            except Exception as e:
                stats["vector_store"] = {"status": "error", "error": str(e)}

        return stats

    except Exception as e:
        logger.error(f"Error getting stats: {str(e)}")
        raise HTTPException(
            status_code=500, detail="Unable to retrieve system statistics"
        )
