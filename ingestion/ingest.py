from google.genai import types
from qdrant_client.models import PointStruct
from clients import gemini_client, qdrant_client

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    COLLECTION_NAME,
    VECTOR_SIZE,
    EMBED_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    BATCH_SIZE,
)


FILE_PATH = "Data/sample.txt"


# step 1: creating a chunk
with open(FILE_PATH, "r", encoding="utf-8") as f:
    full_text = f.read()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

chunks = splitter.split_text(full_text)

points = []

BATCH_SIZE = 100

# step 2: embedding the chunks
for i in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[i:i+BATCH_SIZE]
    result = gemini_client.models.embed_content(
        model=EMBED_MODEL,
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