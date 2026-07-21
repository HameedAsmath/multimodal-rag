from clients import gemini_client, qdrant_client
from config import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google.genai import types
from qdrant_client.models import PointStruct


def ingest_file(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        full_text = f.read()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
    )
    chunks = splitter.split_text(full_text)

    points = []
    for batch_start in range(0, len(chunks), settings.BATCH_SIZE):
        batch = chunks[batch_start:batch_start + settings.BATCH_SIZE]
        result = gemini_client.models.embed_content(
            model=settings.EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                output_dimensionality=settings.VECTOR_SIZE,
                task_type="RETRIEVAL_DOCUMENT",
            ),
        )
        for offset, embedding in enumerate(result.embeddings):
            global_index = batch_start + offset
            points.append(PointStruct(
                id=global_index,
                vector=embedding.values,
                payload={"text": batch[offset]},
            ))

    qdrant_client.upsert(collection_name=settings.COLLECTION_NAME, points=points)

    return len(points)

if __name__ == "__main__":
    count = ingest_file("sample.txt")
    print(f"Stored {count} points.")