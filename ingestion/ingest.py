import logfire
from clients import gemini_client, qdrant_client
from config import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from google.genai import types
from qdrant_client.models import Distance, PointStruct, VectorParams


def ingest_file(file_path):

    with logfire.span("ingest_file", file_path=file_path):

        with logfire.span("chunking") as chunk_span:
            with open(file_path, "r", encoding="utf-8") as f:
                full_text = f.read()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
            )
            chunks = splitter.split_text(full_text)

            chunk_span.set_attribute("chunk_count", len(chunks))

        with logfire.span("embedding {chunk_count} chunks", chunk_count=len(chunks)):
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
                    points.append(PointStruct(
                        id=batch_start + offset,
                        vector=embedding.values,
                        payload={"text": batch[offset]},
                    ))

        with logfire.span("upsert to qdrant"):
            # A fresh Qdrant has no collection yet
            if not qdrant_client.collection_exists(settings.COLLECTION_NAME):
                qdrant_client.create_collection(
                    collection_name=settings.COLLECTION_NAME,
                    vectors_config=VectorParams(
                        size=settings.VECTOR_SIZE,
                        distance=Distance.COSINE,
                    ),
                )
            qdrant_client.upsert(
                collection_name=settings.COLLECTION_NAME,
                points=points,
            )

        return len(points)

if __name__ == "__main__":
    count = ingest_file("sample.txt")
    print(f"Stored {count} points.")