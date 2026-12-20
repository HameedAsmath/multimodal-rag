import logfire
from google import genai
from groq import APIError, Groq

from qdrant_client import QdrantClient

from config import settings



gemini_client = genai.Client(api_key=settings.GEMINI_API_KEY)

qdrant_client = QdrantClient(
    url=settings.QDRANT_CLUSTER_ENDPOINT,
    api_key=settings.QDRANT_API_KEY,
)

# No retries on the main key: switch to the fallback key straight away
groq_client = Groq(api_key=settings.GROQ_API_KEY, max_retries=0)
groq_fallback_client = Groq(api_key=settings.GROQ_FALLBACK_API_KEY)


def chat_completion(**kwargs):
    """Call Groq with the main key; on an API error (rate limit, outage, bad key) use the fallback key."""
    try:
        return groq_client.chat.completions.create(**kwargs)
    except APIError as e:
        logfire.warn("groq main key failed, using fallback key: {error}", error=str(e))
        return groq_fallback_client.chat.completions.create(**kwargs)
