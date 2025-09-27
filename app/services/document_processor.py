"""Document processing service for loading and splitting documents."""

import os
import logging
from typing import List, Optional
from pathlib import Path

from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class DocumentProcessor:
    """Service for processing course catalog documents."""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )

    def load_documents_from_directory(
        self, directory_path: str, file_pattern: str = "**/*.pdf"
    ) -> List[Document]:
        """Load all PDF documents from a directory."""
        try:
            directory = Path(directory_path)
            if not directory.exists():
                raise FileNotFoundError(f"Directory {directory_path} does not exist")

            logger.info(f"Loading documents from {directory_path}")

            # Use DirectoryLoader for PDF files
            loader = DirectoryLoader(
                path=str(directory),
                glob=file_pattern,
                loader_cls=PyPDFLoader,
                show_progress=True,
            )

            documents = loader.load()
            logger.info(f"Loaded {len(documents)} documents")

            return documents

        except Exception as e:
            logger.error(f"Error loading documents: {str(e)}")
            raise

    def load_single_document(self, file_path: str) -> List[Document]:
        """Load a single PDF document."""
        try:
            if not os.path.exists(file_path):
                raise FileNotFoundError(f"File {file_path} does not exist")

            logger.info(f"Loading document: {file_path}")

            loader = PyPDFLoader(file_path)
            documents = loader.load()

            logger.info(f"Loaded {len(documents)} pages from {file_path}")
            return documents

        except Exception as e:
            logger.error(f"Error loading document {file_path}: {str(e)}")
            raise

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into smaller chunks."""
        try:
            logger.info(f"Splitting {len(documents)} documents into chunks")

            chunks = self.text_splitter.split_documents(documents)

            # Add metadata to chunks
            for i, chunk in enumerate(chunks):
                chunk.metadata.update(
                    {"chunk_id": i, "chunk_size": len(chunk.page_content)}
                )

            logger.info(f"Created {len(chunks)} document chunks")
            return chunks

        except Exception as e:
            logger.error(f"Error splitting documents: {str(e)}")
            raise

    def process_documents(
        self, source_path: str, is_directory: bool = True
    ) -> List[Document]:
        """Complete document processing pipeline."""
        try:
            # Load documents
            if is_directory:
                documents = self.load_documents_from_directory(source_path)
            else:
                documents = self.load_single_document(source_path)

            if not documents:
                logger.warning("No documents were loaded")
                return []

            # Split documents into chunks
            chunks = self.split_documents(documents)

            return chunks

        except Exception as e:
            logger.error(f"Error in document processing pipeline: {str(e)}")
            raise

    def get_document_stats(self, documents: List[Document]) -> dict:
        """Get statistics about processed documents."""
        if not documents:
            return {"total_chunks": 0, "total_characters": 0, "avg_chunk_size": 0}

        total_chars = sum(len(doc.page_content) for doc in documents)
        avg_size = total_chars / len(documents)

        sources = set(doc.metadata.get("source", "unknown") for doc in documents)

        return {
            "total_chunks": len(documents),
            "total_characters": total_chars,
            "average_chunk_size": round(avg_size, 2),
            "unique_sources": len(sources),
            "sources": list(sources),
        }
