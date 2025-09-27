IntelliCourse 🎓
An AI-Powered University Course Advisor that helps students navigate course catalogs, understand prerequisites, and get intelligent answers about academic programs.
🚀 Features

Intelligent Query Routing: Automatically determines whether questions are course-related or general knowledge
RAG-Powered Course Search: Retrieves relevant information from university course catalogs using vector search
Web Search Integration: Handles general knowledge questions using web search
RESTful API: Clean, well-documented API endpoints
Multi-Agent Architecture: Uses LangGraph for sophisticated query processing
Vector Database: Efficient semantic search using Pinecone

🏗️ Architecture
IntelliCourse uses a modern AI stack:

FastAPI: High-performance web framework for the REST API
LangChain & LangGraph: AI orchestration and agent workflows
Google Gemini: Large language model for natural language processing
Pinecone: Vector database for semantic search
Sentence Transformers: Embedding model for document vectorization
Tavily Search: Web search capabilities

📋 Prerequisites

Python 3.8 or higher
API keys for:

Google Gemini (or alternative LLM)
Pinecone
Tavily Search



🛠️ Installation
1. Clone the Repository
bashgit clone https://github.com/yourusername/intellicourse.git
cd intellicourse
2. Create Virtual Environment
bashpython -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
3. Install Dependencies
bashpip install -r requirements.txt
4. Setup Environment Variables
Copy the example environment file and fill in your API keys:
bashcp .env.example .env
Edit .env file:
bash# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=True

# LLM Configuration (get from Google AI Studio)
GOOGLE_API_KEY=your_google_gemini_api_key_here

# Vector Database (get from Pinecone)
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_ENVIRONMENT=gcp-starter
PINECONE_INDEX_NAME=intellicourse-index

# Web Search (get from Tavily)
TAVILY_API_KEY=your_tavily_api_key_here

# Embedding Model
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2

# Logging
LOG_LEVEL=INFO
5. Prepare Course Catalog Data

Create the data directory:

bashmkdir -p data/course_catalogs

Add your university's course catalog PDF files to data/course_catalogs/
Start the application:

bashpython -m app.main

Index the documents by calling the indexing endpoint:

bashcurl -X POST "http://localhost:8000/api/v1/index-documents"
🚀 Usage
Starting the Server
bashpython -m app.main
Or using uvicorn directly:
bashuvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
API Endpoints
Health Check
bashcurl http://localhost:8000/api/v1/health
Chat Query
bashcurl -X POST "http://localhost:8000/api/v1/chat" \
     -H "Content-Type: application/json" \
     -d '{"query": "What are the prerequisites for the machine learning course?"}'
System Statistics
bashcurl http://localhost:8000/api/v1/stats
Example Queries
Course-Related Questions:

"What are the prerequisites for CS 4641?"
"Which courses cover Python programming?"
"Tell me about the computer science degree requirements"
"What courses should I take for data science?"

General Knowledge Questions:

"What is the job market like for software engineers?"
"How do I prepare for technical interviews?"
"What programming languages are most in demand?"

🧪 Testing
Run the test suite:
bashpytest tests/ -v
Run tests with coverage:
bashpytest tests/ --cov=app --cov-report=html
📖 API Documentation
Once the server is running, visit:

Interactive API Docs: http://localhost:8000/docs
ReDoc Documentation: http://localhost:8000/redoc

🏭 Project Structure
intellicourse/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI application entry point
│   ├── api/
│   │   ├── __init__.py
│   │   └── endpoints/
│   │       ├── __init__.py
│   │       └── chat.py         # Chat endpoints
│   ├── core/
│   │   ├── __init__.py
│   │   └── config.py           # Configuration management
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py          # Pydantic models
│   ├── services/
│   │   ├── __init__.py
│   │   ├── document_processor.py  # Document processing
│   │   ├── vector_store.py     # Vector database operations
│   │   ├── retriever.py        # RAG retriever logic
│   │   └── agent.py            # LangGraph agent
│   └── utils/
│       ├── __init__.py
│       └── helpers.py          # Utility functions
├── data/
│   └── course_catalogs/        # Store PDF files here
├── tests/
│   ├── __init__.py
│   └── test_api.py
├── .env.example               # Environment template
├── .gitignore
├── requirements.txt
├── README.md
└── setup.py
🔧 Configuration
The application can be configured through environment variables or the .env file:
VariableDescriptionDefaultAPI_HOSTServer host0.0.0.0API_PORTServer port8000DEBUGDebug modeFalseGOOGLE_API_KEYGoogle Gemini API keyRequiredPINECONE_API_KEYPinecone API keyRequiredTAVILY_API_KEYTavily search API keyRequiredEMBEDDING_MODEL_NAMEHugging Face modelsentence-transformers/all-MiniLM-L6-v2LOG_LEVELLogging levelINFO
🔍 How It Works

Query Reception: User sends a question via the /chat endpoint
Query Classification: The router node classifies the query as course-related or general knowledge
Tool Selection: Based on classification, either the course retriever or web search tool is used
Information Retrieval:

Course queries: Semantic search through vectorized course catalog
General queries: Web search using Tavily API


Response Generation: LLM generates a comprehensive answer using retrieved context
Response Delivery: Formatted response with sources and metadata

🎯 Example Responses
Course-Related Query
json{
  "answer": "The Machine Learning course (CS 4641) requires the following prerequisites: CS 1331 (Introduction to Object-Oriented Programming), CS 1332 (Data Structures and Algorithms), MATH 2550 (Introduction to Multivariable Calculus), and MATH 3012 (Applied Combinatorics).",
  "source_tool": "course_retriever",
  "retrieved_context": [
    {
      "content": "CS 4641 Machine Learning: Prerequisites include CS 1331, CS 1332, MATH 2550, and MATH 3012...",
      "source": "computer_science_catalog.pdf",
      "score": null
    }
  ],
  "query_type": "course_related",
  "processing_time": 1.23
}
General Knowledge Query
json{
  "answer": "The job market for data scientists is very strong. According to recent reports, data science roles are expected to grow by 22% through 2030, much faster than average. Key skills in demand include Python, SQL, machine learning, and statistical analysis.",
  "source_tool": "web_search",
  "retrieved_context": [
    {
      "content": "Data science jobs expected to grow 22% through 2030...",
      "source": "Web search",
      "score": null
    }
  ],
  "query_type": "general_knowledge", 
  "processing_time": 2.1
}
🚨 Troubleshooting
Common Issues

"Vector store is empty": Run the document indexing endpoint after adding PDF files
"Service not initialized": Check that all required API keys are set in .env
"No PDF files found": Ensure PDF files are in data/course_catalogs/ directory
Connection errors: Verify API keys are correct and services are accessible

Logs
Check app.log for detailed error messages and application logs.
🤝 Contributing

Fork the repository
Create a feature branch (git checkout -b feature/amazing-feature)
Commit your changes (git commit -m 'Add some amazing feature')
Push to the branch (git push origin feature/amazing-feature)
Open a Pull Request

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
🙏 Acknowledgments

Built with FastAPI
Powered by LangChain and LangGraph
Vector search by Pinecone
Embeddings by Sentence Transformers
Web search by Tavily

📞 Support
If you encounter any issues or have questions, please:

Check the troubleshooting section above
Search existing GitHub Issues
Create a new issue with detailed information about the problem