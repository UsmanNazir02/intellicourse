"""Vector store service using Pinecone for embeddings storage and retrieval."""

import logging
from typing import List, Optional, Dict, Any

from pinecone import Pinecone, ServerlessSpec
from langchain_community.vectorstores import Pinecone as PineconeVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.schema import Document

from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class VectorStoreService:
    """Service for managing vector embeddings using Pinecone."""

    def __init__(self):
        self.embeddings = None
        self.vector_store = None
        self.index = None
        self.pc = None
        self._initialize_embeddings()
        self._initialize_pinecone()

    def _initialize_embeddings(self):
        """Initialize the embedding model."""
        try:
            logger.info(
                f"Initializing embedding model: {settings.embedding_model_name}"
            )

            self.embeddings = HuggingFaceEmbeddings(
                model_name=settings.embedding_model_name,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )

            logger.info("Embedding model initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing embedding model: {str(e)}")
            raise

    def _initialize_pinecone(self):
        """Initialize Pinecone client and index."""
        try:
            logger.info("Initializing Pinecone connection")

            self.pc = Pinecone(api_key=settings.pinecone_api_key)

            # Check if index exists
            existing_indexes = [idx["name"] for idx in self.pc.list_indexes()]

            if settings.pinecone_index_name not in existing_indexes:
                logger.warning(
                    f"Index '{settings.pinecone_index_name}' not found. Creating it..."
                )
                self.pc.create_index(
                    name=settings.pinecone_index_name,
                    dimension=384,  # ⚠️ must match your embedding model (MiniLM-L6 = 384)
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",  # or "gcp"
                        region="us-east-1",  # pick your Pinecone region
                    ),
                )

                # Wait for index to be ready
                while not self.pc.describe_index(settings.pinecone_index_name).status[
                    "ready"
                ]:
                    time.sleep(1)

                logger.info(
                    f"Index '{settings.pinecone_index_name}' created successfully"
                )

            # Finally connect to index
            self.index = self.pc.Index(settings.pinecone_index_name)

            logger.info("Pinecone index initialized successfully")

            # Wrap with LangChain
            from langchain_community.vectorstores import Pinecone as PineconeVectorStore

            self.vector_store = PineconeVectorStore(
                index=self.index, embedding=self.embeddings, text_key="text"
            )

        except Exception as e:
            logger.error(f"Error initializing Pinecone: {str(e)}")
            raise

    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store."""
        try:
            logger.info(f"Adding {len(documents)} documents to vector store")

            if not documents:
                logger.warning("No documents to add")
                return []

            # ✅ Use LangChain PineconeVectorStore wrapper
            ids = self.vector_store.add_documents(documents)

            logger.info(f"Successfully added {len(ids)} documents to vector store")
            return ids

        except Exception as e:
            logger.error(f"Error adding documents to vector store: {str(e)}")
            raise

    def similarity_search(
        self, query: str, k: int = 4, filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """Perform similarity search in the vector store."""
        try:
            logger.info(f"Performing similarity search for query: '{query[:50]}...'")

            if not self.vector_store:
                raise RuntimeError("Vector store not initialized")

            # ✅ still valid
            results = self.vector_store.similarity_search(
                query=query, k=k, filter=filter
            )

            logger.info(f"Found {len(results)} similar documents")
            return results

        except Exception as e:
            logger.error(f"Error performing similarity search: {str(e)}")
            raise

    def similarity_search_with_score(
        self, query: str, k: int = 4, filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple]:
        """Perform similarity search with relevance scores."""
        try:
            logger.info(
                f"Performing similarity search with scores for query: '{query[:50]}...'"
            )

            if not self.vector_store:
                raise RuntimeError("Vector store not initialized")

            # ✅ still valid
            results = self.vector_store.similarity_search_with_score(
                query=query, k=k, filter=filter
            )

            logger.info(f"Found {len(results)} similar documents with scores")
            return results

        except Exception as e:
            logger.error(f"Error performing similarity search with scores: {str(e)}")
            raise

    def delete_documents(self, ids: List[str]) -> bool:
        """Delete documents from the vector store by IDs."""
        try:
            logger.info(f"Deleting {len(ids)} documents from vector store")

            # ✅ Pinecone v3 delete syntax
            self.index.delete(ids=ids)

            logger.info("Documents deleted successfully")
            return True

        except Exception as e:
            logger.error(f"Error deleting documents: {str(e)}")
            raise

    def clear_index(self) -> bool:
        """Clear all documents from the index."""
        try:
            logger.warning("Clearing entire Pinecone index")

            # ✅ v3 supports delete_all
            self.index.delete(delete_all=True)

            logger.info("Index cleared successfully")
            return True

        except Exception as e:
            logger.error(f"Error clearing index: {str(e)}")
            raise

    def get_index_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector index."""
        try:
            stats = self.index.describe_index_stats()
            return {
                "total_vector_count": stats["total_vector_count"],
                "dimension": stats["dimension"],
                "index_fullness": stats["index_fullness"],
                "namespaces": stats.get("namespaces", {}),
            }

        except Exception as e:
            logger.error(f"Error getting index stats: {str(e)}")
            raise

    def as_retriever(self, **kwargs):
        """Return the vector store as a LangChain retriever."""
        if not self.vector_store:
            raise RuntimeError("Vector store not initialized")

        return self.vector_store.as_retriever(**kwargs)
