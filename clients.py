from google import genai

from qdrant_client import QdrantClient

import config


gemini = genai.Client(api_key=config.GEMINI_API_KEY)

qdrant = QdrantClient(
    url=config.QDRANT_CLUSTER_ENDPOINT,
    api_key=config.QDRANT_API_KEY,
)