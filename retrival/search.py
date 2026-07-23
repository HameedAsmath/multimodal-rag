from google.genai import types
import logfire
from clients import gemini_client, qdrant_client
from config import settings


def search_chunks(question, top_k=3):

    with logfire.span("search_chunks", question=question, top_k=top_k):
        with logfire.span("embed query"):
            result = gemini_client.models.embed_content(
                model=settings.EMBED_MODEL,
                contents=[question],
                config=types.EmbedContentConfig(
                    output_dimensionality=settings.VECTOR_SIZE,
                    task_type="RETRIEVAL_QUERY",
                ),
            )
            query_vector = result.embeddings[0].values

        with logfire.span("qdrant query"):
            search_result = qdrant_client.query_points(
                collection_name=settings.COLLECTION_NAME,
                query=query_vector,
                limit=top_k,
                with_payload=True,
            )

        result = []
        for res in search_result.points:
            result.append({"score": res.score, "text": res.payload["text"]})
        
        logfire.info("search complete: {hit_count} hits, top score {top_score}", hit_count=len(result),top_score=result[0]["score"] if result else 0.0)
        return result


# Only runs when you do `python -m retrival.search` directly, not on import.
if __name__ == "__main__":
    for rank, hit in enumerate(search_chunks("How does a Pod that dies get handled?"), start=1):
        print(f"\n#{rank} (score: {hit['score']:.4f})")
        print(hit["text"])