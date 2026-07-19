from google.genai import types
from clients import gemini_client, qdrant_client
from config import (
    COLLECTION_NAME,
    VECTOR_SIZE,
    EMBED_MODEL,
)




# hardcoded
QUESTION = "How does Kubernetes handle a Pod that dies?"
TOP_RESULTS = 3


result = gemini_client.models.embed_content(
    model=EMBED_MODEL,
    contents=[QUESTION],
    config=types.EmbedContentConfig(
        output_dimensionality=VECTOR_SIZE,
        task_type="RETRIEVAL_QUERY",
    ),
)

query_vector = result.embeddings[0].values

search_result = qdrant_client.query_points(
    collection_name=COLLECTION_NAME,
    query=query_vector,
    limit=TOP_RESULTS,
    with_payload=True,
)

print("QUESTION:", QUESTION)
print("=" * 60)

for rank, hit in enumerate(search_result.points, start=1):

    print(f"\n#{rank}  (score: {hit.score:.4f})")

    print(hit.payload["text"]) # typed in question "dies" and "handle." The winning chunk says "resurrected" and "ephemeral." None of your words appear in it