from dotenv import load_dotenv

import os

from langchain_text_splitters import RecursiveCharacterTextSplitter

from google import genai

from google.genai import types

from qdrant_client import QdrantClient
from qdrant_client.models import  PointStruct

load_dotenv()
FILE_PATH = "Data/sample.txt"
COLLECTION_NAME = "rag_learning"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
VECTOR_SIZE = 768

# step 1: creating a chunk
with open(FILE_PATH, "r", encoding="utf-8") as f:
    full_text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

chunks = splitter.split_text(full_text)

gemini_api_key = os.getenv("GEMINI_API_KEY")

gemini_client = genai.Client(api_key=gemini_api_key)

qdrant_url = os.getenv("QDRANT_CLUSTER_ENDPOINT")
qdrant_apikey = os.getenv("QDRANT_API_KEY")

qdrant_client = QdrantClient(
    url=qdrant_url,
    api_key=qdrant_apikey,
)

points = []

BATCH_SIZE = 100

# step 2: embedding the chunks
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i:i+BATCH_SIZE]
    result = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=batch,
        config=types.EmbedContentConfig(
            output_dimensionality=VECTOR_SIZE,
            task_type="RETRIEVAL_DOCUMENT",
        ),
    )

    for index,embedding in enumerate(result.embeddings):
        point = PointStruct(
            id=i+index, #100, 101, 102
            vector=embedding.values,
            payload={"text": batch[index]},
        )
        points.append(point)

# step 3: adding the points to the collection
qdrant_client.upsert(
    collection_name=COLLECTION_NAME,
    points=points
)

collection = qdrant_client.get_collection(COLLECTION_NAME)
print(collection.points_count)