"""
Fixed agent implementation with correct Gemini model and better error handling.
"""

import logging
from typing import Dict, Any, List
from enum import Enum

from langchain.prompts import ChatPromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults

from app.services.retriever import CourseRetriever
from app.core.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()


class QueryType(Enum):
    """Types of queries the agent can handle."""

    COURSE_RELATED = "course_related"
    GENERAL_KNOWLEDGE = "general_knowledge"


class IntelliCourseAgent:
    """Multi-tool agent for handling course and general knowledge queries."""

    def __init__(self, course_retriever: CourseRetriever):
        self.course_retriever = course_retriever
        self.llm = None
        self.web_search_tool = None
        self.router_prompt = None
        self.general_prompt = None

        self._initialize_components()

    def _initialize_components(self):
        """Initialize LLM, tools, and prompts."""
        try:
            # Initialize LLM with correct model name
            if settings.google_api_key:
                from langchain_google_genai import ChatGoogleGenerativeAI

                # Use gemini-2.5-flash (the correct stable model name)
                self.llm = ChatGoogleGenerativeAI(
                    model="gemini-2.5-flash",  # Correct stable model name
                    google_api_key=settings.google_api_key,
                    temperature=0.1,
                    convert_system_message_to_human=True,
                )
            else:
                raise ValueError("No LLM API key provided")

            # Initialize web search tool with error handling
            if settings.tavily_api_key:
                self.web_search_tool = TavilySearchResults(
                    api_key=settings.tavily_api_key, max_results=3
                )
            else:
                logger.warning(
                    "Tavily API key not provided - web search will be unavailable"
                )

            # Initialize prompts
            self._initialize_prompts()

            logger.info("Agent components initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing agent components: {str(e)}")
            raise

    def _initialize_prompts(self):
        """Initialize prompt templates."""

        # Router prompt
        router_template = """You are a query classifier for a university course advisor system. 

Your task is to classify the user's query into one of two categories:
1. "course_related" - Questions about university courses, prerequisites, schedules, degree requirements, academic programs, etc.
2. "general_knowledge" - General questions not specifically about university courses (career advice, industry trends, general educational topics, etc.)

User Query: {query}

Examples:
- "What are the prerequisites for CS 4641?" -> course_related
- "Which courses cover machine learning?" -> course_related  
- "What is the job market like for data scientists?" -> general_knowledge
- "How do I become a software engineer?" -> general_knowledge
- "What courses should I take for a computer science degree?" -> course_related

Respond with ONLY one word: either "course_related" or "general_knowledge"

Classification:"""

        self.router_prompt = ChatPromptTemplate.from_template(router_template)

        # General knowledge prompt
        general_template = """You are a helpful educational assistant. The user has asked a general knowledge question that is not specifically about university course catalogs.

User Query: {query}

Web Search Results:
{web_results}

Instructions:
1. Use the web search results to provide a comprehensive and helpful answer
2. If the search results are relevant, incorporate the information naturally
3. Provide practical advice and insights
4. If search results are insufficient, use your general knowledge
5. Maintain a professional and educational tone
6. Focus on being helpful to a university student

Answer:"""

        self.general_prompt = ChatPromptTemplate.from_template(general_template)

    def _classify_query(self, query: str) -> str:
        """Classify the query type with better error handling."""
        try:
            logger.info(f"Classifying query: '{query[:50]}...'")

            # Format the prompt
            messages = self.router_prompt.format_messages(query=query)

            # Invoke the LLM with proper message format
            response = self.llm.invoke(messages)

            query_type = response.content.strip().lower()

            # Validate the response
            if query_type not in ["course_related", "general_knowledge"]:
                logger.warning(
                    f"Invalid classification response: {query_type}, defaulting to course_related"
                )
                query_type = "course_related"

            logger.info(f"Query classified as: {query_type}")
            return query_type

        except Exception as e:
            logger.error(f"Error in query classification: {str(e)}")
            # Fallback classification logic
            course_keywords = [
                "course",
                "prerequisite",
                "class",
                "degree",
                "major",
                "credit",
                "semester",
                "professor",
                "grade",
                "schedule",
                "curriculum",
            ]

            query_lower = query.lower()
            if any(keyword in query_lower for keyword in course_keywords):
                return "course_related"
            else:
                return "general_knowledge"

    def _handle_course_query(self, query: str) -> Dict[str, Any]:
        """Handle course-related queries using RAG."""
        try:
            logger.info("Processing course-related query")

            result = self.course_retriever.retrieve_and_generate(query)
            result["query_type"] = "course_related"

            return result

        except Exception as e:
            logger.error(f"Error in course query handling: {str(e)}")
            return {
                "answer": "I apologize, but I encountered an error while searching for course information. Please try again or contact support.",
                "source_tool": "course_retriever",
                "retrieved_context": [],
                "query_type": "course_related",
            }

    def _handle_web_search(self, query: str) -> Dict[str, Any]:
        """Handle web search queries with fallback."""
        try:
            logger.info("Processing general knowledge query with web search")

            if not self.web_search_tool:
                # Fallback to LLM-only response
                return self._handle_general_knowledge_fallback(query)

            # Perform web search
            search_results = self.web_search_tool.invoke({"query": query})

            # Format search results
            formatted_results = self._format_search_results(search_results)

            # Generate answer using search results
            messages = self.general_prompt.format_messages(
                query=query, web_results=formatted_results
            )

            response = self.llm.invoke(messages)

            # Prepare retrieved context
            retrieved_context = [
                {
                    "content": (
                        result.get("content", "")[:500] + "..."
                        if len(result.get("content", "")) > 500
                        else result.get("content", "")
                    ),
                    "source": result.get("url", "Web search"),
                    "score": None,
                }
                for result in search_results
            ]

            return {
                "answer": response.content,
                "source_tool": "web_search",
                "retrieved_context": retrieved_context,
                "query_type": "general_knowledge",
            }

        except Exception as e:
            logger.error(f"Error in web search: {str(e)}")
            # Try fallback without web search
            return self._handle_general_knowledge_fallback(query)

    def _handle_general_knowledge_fallback(self, query: str) -> Dict[str, Any]:
        """Handle general knowledge queries without web search."""
        try:
            fallback_template = """You are a helpful educational assistant. Answer the following question using your knowledge, focusing on providing helpful information for university students.

Question: {query}

Please provide a comprehensive and helpful answer based on your knowledge."""

            fallback_prompt = ChatPromptTemplate.from_template(fallback_template)
            messages = fallback_prompt.format_messages(query=query)
            response = self.llm.invoke(messages)

            return {
                "answer": response.content
                + "\n\n(Note: This response is based on my general knowledge as web search was unavailable.)",
                "source_tool": "llm_only",
                "retrieved_context": [],
                "query_type": "general_knowledge",
            }

        except Exception as e:
            logger.error(f"Error in fallback handling: {str(e)}")
            return {
                "answer": "I apologize, but I encountered an error while processing your question. Please try rephrasing your question or contact support.",
                "source_tool": "error",
                "retrieved_context": [],
                "query_type": "general_knowledge",
            }

    def _format_search_results(self, search_results: List[Dict[str, Any]]) -> str:
        """Format web search results for the prompt."""
        if not search_results:
            return "No search results found."

        formatted = []
        for i, result in enumerate(search_results, 1):
            title = result.get("title", "No title")
            content = result.get("content", "No content")
            url = result.get("url", "No URL")

            formatted.append(
                f"Result {i}:\nTitle: {title}\nContent: {content}\nURL: {url}\n"
            )

        return "\n".join(formatted)

    def invoke(self, query: str) -> Dict[str, Any]:
        """Invoke the agent with a query."""
        try:
            logger.info(f"Agent processing query: '{query[:50]}...'")

            # Classify query
            query_type = self._classify_query(query)

            # Route to appropriate handler
            if query_type == "course_related":
                result = self._handle_course_query(query)
            else:
                result = self._handle_web_search(query)

            logger.info("Agent processing completed successfully")
            return result

        except Exception as e:
            logger.error(f"Error in agent processing: {str(e)}")
            return {
                "answer": "I apologize, but I encountered an error while processing your query. Please try again or contact support.",
                "source_tool": "error",
                "retrieved_context": [],
                "query_type": "unknown",
            }
