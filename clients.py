from google import genai

from qdrant_client import QdrantClient

from config import settings

from portkey_ai import Portkey



gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)

qdrant_client = QdrantClient(
    url=settings.QDRANT_CLUSTER_ENDPOINT,
    api_key=settings.QDRANT_API_KEY,
)

groq_client = Portkey(
    api_key=settings.PORTKEY_API_KEY,
)