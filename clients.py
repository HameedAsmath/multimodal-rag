from google import genai

from qdrant_client import QdrantClient

from config import settings


gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)

qdrant_client = QdrantClient(
    url=settings.QDRANT_CLUSTER_ENDPOINT,
    api_key=settings.QDRANT_API_KEY,
)