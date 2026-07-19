# --- secrets and tools ---

# Reads our .env secret file.
from dotenv import load_dotenv

# Reads the secrets once loaded.
import os

# The Gemini SDK.
from google import genai

# Gemini's settings object (dimension + task-type tag).
from google.genai import types

# The Qdrant phone line.
from qdrant_client import QdrantClient

# Open .env and load secrets into memory.
load_dotenv()


# --- settings ---

# The Qdrant folder holding our vectors.
COLLECTION_NAME = "rag_learning"

# Vector length — must match what's stored.
VECTOR_SIZE = 768

# How many results to bring back. "Top 3 closest chunks."
TOP_K = 3

# The question we're asking. Hard-coded for now; the API makes it dynamic later.
QUESTION = "How does Kubernetes handle a Pod that dies?"


# --- make the two phone lines ---

# Gemini, with our key.
gemini = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# Qdrant, with our url and key.
qdrant = QdrantClient(
    url=os.getenv("QDRANT_CLUSTER_ENDPOINT"),
    api_key=os.getenv("QDRANT_API_KEY"),
)


# --- step A: turn the QUESTION into a vector ---

# Same model, same size as the documents — otherwise they can't be compared.
# The ONE difference: task_type is RETRIEVAL_QUERY, not RETRIEVAL_DOCUMENT.
# This tells Gemini "this is a question doing the searching," which it
# embeds slightly differently on purpose to match documents better.
result = gemini.models.embed_content(
    model="gemini-embedding-001",
    # The question, wrapped in a list like always.
    contents=[QUESTION],
    config=types.EmbedContentConfig(
        output_dimensionality=VECTOR_SIZE,
        task_type="RETRIEVAL_QUERY",
    ),
)

# Pull out the single question-vector.
query_vector = result.embeddings[0].values


# --- step B: ask Qdrant for the nearest chunks ---

# query_points compares our question-vector to every stored vector
# and returns the closest ones, best first.
search_result = qdrant.query_points(
    # Which folder to search.
    collection_name=COLLECTION_NAME,
    # The vector to compare against everything.
    query=query_vector,
    # Bring back this many results.
    limit=TOP_K,
    # Also return the payload (the original text), not just ids/scores.
    with_payload=True,
)


# --- step C: read the results with our own eyes ---

# Print the question so the output is self-explanatory.
print("QUESTION:", QUESTION)
print("=" * 60)

# search_result.points is the list of hits, already sorted best-first.
# enumerate gives us a rank number (starting at 1 for readability).
for rank, hit in enumerate(search_result.points, start=1):

    # The score: how similar this chunk is to the question.
    # With Cosine, higher = closer in meaning. Around 1.0 is very close.
    print(f"\n#{rank}  (score: {hit.score:.4f})")

    # The original text, pulled out of the payload bag we stored earlier.
    print(hit.payload["text"])# typed "dies" and "handle." The winning chunk says "resurrected" and "ephemeral." None of your words appear in it