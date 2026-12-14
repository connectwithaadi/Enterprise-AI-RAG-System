
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore"
    )

    # AWS
    aws_region: str = "ap-south-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""

    # Google Embeddings
    google_api_key: str = ""
    google_embedding_model: str = "gemini-embedding-001"
    embed_dim: int = 3072

    # Groq Chat LLM
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-120b"

    # S3
    s3_bucket: str = ""

    # PostgreSQL
    database_url: str = ""

    # Pinecone
    pinecone_api_key: str = ""
    pinecone_index_name: str = "enterprise-ai-rag-system-index"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_ready_timeout: int = 180

    # RAG
    max_upload_bytes: int = 10485760
    min_relevance: float = 0.25

    # HITL and Memory
    hitl_enabled: bool = True
    memory_turns: int = 6


@lru_cache
def settings() -> Settings:
    return Settings()
