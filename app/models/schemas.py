"""Pydantic models for request/response schemas."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request model for chat queries."""

    query: str = Field(
        ...,
        description="User's query about courses or general knowledge",
        min_length=1,
        max_length=1000,
        example="What are the prerequisites for the machine learning course?",
    )

    class Config:
        schema_extra = {
            "example": {
                "query": "What courses cover Python programming and data visualization?"
            }
        }


class RetrievedDocument(BaseModel):
    """Model for retrieved document chunks."""

    content: str = Field(..., description="Content of the retrieved document chunk")
    source: Optional[str] = Field(None, description="Source of the document")
    score: Optional[float] = Field(None, description="Relevance score")


class QueryResponse(BaseModel):
    """Response model for chat queries."""

    answer: str = Field(..., description="AI-generated answer to the user's query")
    source_tool: str = Field(
        ..., description="Tool used to generate the answer", example="course_retriever"
    )
    retrieved_context: Optional[List[RetrievedDocument]] = Field(
        None, description="Context documents retrieved for generating the answer"
    )
    query_type: Optional[str] = Field(
        None,
        description="Type of query classified by the router",
        example="course_related",
    )
    processing_time: Optional[float] = Field(
        None, description="Time taken to process the query in seconds"
    )

    class Config:
        schema_extra = {
            "example": {
                "answer": "The machine learning course (CS 4641) requires the following prerequisites: CS 1331 (Introduction to Object-Oriented Programming), CS 1332 (Data Structures and Algorithms), MATH 2550 (Introduction to Multivariable Calculus), and MATH 3012 (Applied Combinatorics).",
                "source_tool": "course_retriever",
                "retrieved_context": [
                    {
                        "content": "CS 4641 Machine Learning: Prerequisites include CS 1331, CS 1332, MATH 2550, and MATH 3012...",
                        "source": "computer_science_catalog.pdf",
                        "score": 0.95,
                    }
                ],
                "query_type": "course_related",
                "processing_time": 1.23,
            }
        }


class HealthResponse(BaseModel):
    """Health check response model."""

    status: str = Field(..., description="API health status")
    timestamp: str = Field(..., description="Current timestamp")
    version: str = Field(..., description="API version")


class ErrorResponse(BaseModel):
    """Error response model."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")
