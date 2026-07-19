from dotenv import load_dotenv

import os

load_dotenv()

QDRANT_CLUSTER_ENDPOINT = os.getenv("QDRANT_CLUSTER_ENDPOINT")

QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")



COLLECTION_NAME = "rag_learning"

VECTOR_SIZE = 768

EMBED_MODEL = "gemini-embedding-001"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

BATCH_SIZE = 100