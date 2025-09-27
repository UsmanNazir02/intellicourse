"""RAG retriever service for course-related queries."""

import logging
from typing import List, Dict, Any

from langchain.schema import Document
from langchain.schema.runnable import Runnable
from langchain.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from app.services.vector_store import VectorStoreService
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class CourseRetriever:
    """RAG retriever for course-related information."""

    def __init__(self, vector_store_service: VectorStoreService):
        self.vector_store_service = vector_store_service
        self.llm = None
        self._initialize_llm()
        self.rag_prompt = self._create_rag_prompt()

    def _initialize_llm(self):
        """Initialize the language model."""
        try:
            if settings.google_api_key:
                logger.info("Initializing Google Gemini LLM")
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",
                    google_api_key=settings.google_api_key,
                    temperature=0.1,
                    convert_system_message_to_human=True,
                )
            else:
                raise ValueError(
                    "No LLM API key provided. Please set GOOGLE_API_KEY in your environment."
                )

            logger.info("LLM initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing LLM: {str(e)}")
            raise

    def _create_rag_prompt(self) -> ChatPromptTemplate:
        """Create the RAG prompt template."""
        template = """You are an intelligent university course advisor assistant. Use the following context from the course catalog to answer the student's question about courses, prerequisites, schedules, or academic requirements.

Context from Course Catalog:
{context}

Student Question: {question}

Instructions:
1. Answer based primarily on the provided context
2. If the context contains relevant information, provide a detailed and helpful response
3. If the context doesn't contain enough information, clearly state what information is missing
4. Be specific about course codes, prerequisites, credits, and other details when available
5. If asked about prerequisites, list them clearly
6. If asked about course content, summarize the key topics covered
7. Maintain a helpful and professional tone

Answer:"""

        return ChatPromptTemplate.from_template(template)

    def retrieve_context(self, query: str, k: int = 4) -> List[Document]:
        """Retrieve relevant documents for the query."""
        try:
            logger.info(
                f"Retrieving context for course-related query: '{query[:50]}...'"
            )

            # Use similarity search with scores to get the most relevant documents
            results = self.vector_store_service.similarity_search_with_score(
                query=query, k=k
            )

            # Filter results by relevance score (keep only scores above threshold)
            score_threshold = 0.5
            filtered_results = [
                doc for doc, score in results if score >= score_threshold
            ]

            if not filtered_results:
                logger.warning("No relevant documents found above score threshold")
                # Return all results if none meet threshold
                filtered_results = [doc for doc, score in results]

            logger.info(f"Retrieved {len(filtered_results)} relevant documents")
            return filtered_results

        except Exception as e:
            logger.error(f"Error retrieving context: {str(e)}")
            raise

    def format_context(self, documents: List[Document]) -> str:
        """Format retrieved documents into context string."""
        if not documents:
            return "No relevant course information found."

        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            content = doc.page_content.strip()

            context_parts.append(f"Source {i} ({source}):\n{content}\n")

        return "\n".join(context_parts)

    def generate_answer(self, query: str, context: str) -> str:
        """Generate answer using LLM with retrieved context."""
        try:
            logger.info("Generating answer using LLM")

            # Create the prompt with context and query
            messages = self.rag_prompt.format_messages(context=context, question=query)

            # Generate response
            response = self.llm.invoke(messages)
            answer = response.content

            logger.info("Answer generated successfully")
            return answer

        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            raise

    def retrieve_and_generate(self, query: str) -> Dict[str, Any]:
        """Complete RAG pipeline: retrieve context and generate answer."""
        try:
            # Retrieve relevant documents
            retrieved_docs = self.retrieve_context(query)

            # Format context
            context = self.format_context(retrieved_docs)

            # Generate answer
            answer = self.generate_answer(query, context)

            # Prepare retrieved context for response
            retrieved_context = [
                {
                    "content": (
                        doc.page_content[:500] + "..."
                        if len(doc.page_content) > 500
                        else doc.page_content
                    ),
                    "source": doc.metadata.get("source", "Unknown"),
                    "score": None,  # We could add scores here if needed
                }
                for doc in retrieved_docs
            ]

            return {
                "answer": answer,
                "retrieved_context": retrieved_context,
                "source_tool": "course_retriever",
            }

        except Exception as e:
            logger.error(f"Error in RAG pipeline: {str(e)}")
            # Return a fallback response
            return {
                "answer": "I apologize, but I encountered an error while searching for course information. Please try rephrasing your question or contact support if the issue persists.",
                "retrieved_context": [],
                "source_tool": "course_retriever",
            }


class RAGRetrieverRunnable(Runnable):
    """LangChain Runnable wrapper for the RAG retriever."""

    def __init__(self, course_retriever: CourseRetriever):
        self.course_retriever = course_retriever

    def invoke(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Invoke the RAG retriever."""
        query = input_data.get("query", "")
        return self.course_retriever.retrieve_and_generate(query)

    async def ainvoke(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Async invoke the RAG retriever."""
        # For now, we'll use the sync version
        # In production, you might want to implement proper async methods
        return self.invoke(input_data)
