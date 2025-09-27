"""Configuration management for IntelliCourse."""

import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class Settings(BaseSettings):
    """Application settings."""

    # API Configuration
    api_host: str = Field(default="0.0.0.0", env="API_HOST")
    api_port: int = Field(default=8000, env="API_PORT")
    debug: bool = Field(default=False, env="DEBUG")

    # LLM Configuration
    google_api_key: Optional[str] = Field(default=None, env="GOOGLE_API_KEY")
    groq_api_key: Optional[str] = Field(default=None, env="GROQ_API_KEY")

    # Vector Database Configuration
    pinecone_api_key: str = Field(..., env="PINECONE_API_KEY")
    pinecone_environment: str = Field(default="gcp-starter", env="PINECONE_ENVIRONMENT")
    pinecone_index_name: str = Field(
        default="intellicourse-index", env="PINECONE_INDEX_NAME"
    )

    # Web Search Configuration
    tavily_api_key: str = Field(..., env="TAVILY_API_KEY")

    # Embedding Model Configuration
    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2", env="EMBEDDING_MODEL_NAME"
    )

    # Logging Configuration
    log_level: str = Field(default="INFO", env="LOG_LEVEL")

    # Application Configuration
    app_name: str = "IntelliCourse"
    app_version: str = "1.0.0"
    app_description: str = "AI-Powered University Course Advisor"

    # Document Processing Configuration
    chunk_size: int = 1000
    chunk_overlap: int = 200

    class Config:
        case_sensitive = False
        env_file = ".env"


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get application settings."""
    return settings
