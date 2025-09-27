"""Main FastAPI application for IntelliCourse."""

import logging
import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.core.config import get_settings
from app.api.endpoints import chat
from app.services.vector_store import VectorStoreService
from app.services.retriever import CourseRetriever
from app.services.agent import IntelliCourseAgent
from app.services.document_processor import DocumentProcessor
from app.utils.helpers import validate_environment_variables

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler("app.log")],
)

logger = logging.getLogger(__name__)
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""

    # Startup
    logger.info("Starting IntelliCourse application...")

    try:
        # Validate environment variables
        validation_results = validate_environment_variables()
        if not all(validation_results.values()):
            missing_vars = [k for k, v in validation_results.items() if not v]
            logger.error(f"Missing required environment variables: {missing_vars}")
            raise RuntimeError(f"Missing environment variables: {missing_vars}")

        # Initialize services
        logger.info("Initializing services...")

        # Initialize vector store service
        vector_store_service = VectorStoreService()

        # Initialize course retriever
        course_retriever = CourseRetriever(vector_store_service)

        # Initialize agent
        agent = IntelliCourseAgent(course_retriever)

        # Set global variables in chat endpoint module
        chat.vector_store_service = vector_store_service
        chat.course_retriever = course_retriever
        chat.agent = agent

        logger.info("Services initialized successfully")

        # Check if we need to populate the vector store
        try:
            stats = vector_store_service.get_index_stats()
            vector_count = stats.get("total_vector_count", 0)

            if vector_count == 0:
                logger.warning(
                    "Vector store is empty. Please run the document indexing process."
                )
                logger.info(
                    "You can populate the vector store by placing PDF files in the 'data/course_catalogs/' directory and calling the indexing endpoint."
                )
            else:
                logger.info(f"Vector store contains {vector_count} vectors")

        except Exception as e:
            logger.warning(f"Could not check vector store status: {str(e)}")

        logger.info("Application startup completed successfully")

    except Exception as e:
        logger.error(f"Failed to start application: {str(e)}")
        raise

    yield

    # Shutdown
    logger.info("Shutting down IntelliCourse application...")


# Create FastAPI application
app = FastAPI(
    title=settings.app_name,
    description=settings.app_description,
    version=settings.app_version,
    debug=settings.debug,
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code},
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc: Exception):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": "An unexpected error occurred",
        },
    )


# Include routers
app.include_router(chat.router)


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": f"Welcome to {settings.app_name}!",
        "description": settings.app_description,
        "version": settings.app_version,
        "docs_url": "/docs",
        "health_check": "/api/v1/health",
    }


# Document indexing endpoint (for populating the vector store)
@app.post("/api/v1/index-documents")
async def index_documents():
    """
    Index documents from the data/course_catalogs directory.
    This endpoint should be called once to populate the vector store with course catalog data.
    """
    try:
        if not chat.vector_store_service:
            raise HTTPException(
                status_code=503, detail="Vector store service not initialized"
            )

        # Path to course catalogs
        catalogs_path = Path("data/course_catalogs")

        if not catalogs_path.exists():
            catalogs_path.mkdir(parents=True, exist_ok=True)
            return {
                "message": "Created data/course_catalogs directory. Please add PDF files and try again.",
                "directory": str(catalogs_path.absolute()),
            }

        # Check for PDF files
        pdf_files = list(catalogs_path.glob("*.pdf"))
        if not pdf_files:
            return {
                "message": "No PDF files found in data/course_catalogs directory. Please add course catalog PDF files.",
                "directory": str(catalogs_path.absolute()),
            }

        logger.info(f"Found {len(pdf_files)} PDF files to process")

        # Process documents
        doc_processor = DocumentProcessor()

        all_chunks = []
        for pdf_file in pdf_files:
            logger.info(f"Processing {pdf_file.name}")
            chunks = doc_processor.process_documents(str(pdf_file), is_directory=False)
            all_chunks.extend(chunks)

        if not all_chunks:
            return {
                "message": "No content could be extracted from the PDF files",
                "processed_files": [f.name for f in pdf_files],
            }

        # Add to vector store
        logger.info(f"Adding {len(all_chunks)} document chunks to vector store")
        doc_ids = chat.vector_store_service.add_documents(all_chunks)

        # Get document statistics (this should be safe)
        stats = doc_processor.get_document_stats(all_chunks)

        # DON'T call get_index_stats() - create basic stats instead
        vector_stats = {
            "indexed_chunks": len(doc_ids) if doc_ids else len(all_chunks),
            "status": "success",
        }

        return {
            "message": "Documents indexed successfully",
            "processed_files": [f.name for f in pdf_files],
            "document_stats": stats,
            "vector_store_stats": vector_stats,  # Simple, safe stats
            "indexed_chunks": len(doc_ids) if doc_ids else len(all_chunks),
        }

    except Exception as e:
        logger.error(f"Error indexing documents: {str(e)}")
        raise HTTPException(
            status_code=500, detail=f"Failed to index documents: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn

    logger.info(
        f"Starting {settings.app_name} on {settings.api_host}:{settings.api_port}"
    )

    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
