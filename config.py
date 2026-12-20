from pydantic_settings import BaseSettings, SettingsConfigDict
class Settings(BaseSettings):
    QDRANT_CLUSTER_ENDPOINT: str
    QDRANT_API_KEY: str
    GEMINI_API_KEY: str
    GROQ_API_KEY: str
    GROQ_FALLBACK_API_KEY: str
    DATABASE_URL: str

    COLLECTION_NAME: str = "rag_learning"
    VECTOR_SIZE: int = 768
    EMBED_MODEL: str = "gemini-embedding-001"
    LLM_MODEL: str = "openai/gpt-oss-20b"
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 100
    BATCH_SIZE: int = 100

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()