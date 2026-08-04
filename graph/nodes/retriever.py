# graph/nodes/retriever.py
import logfire
from flashrank import Ranker, RerankRequest
from retrival.search import search_chunks

CANDIDATE_COUNT = 15 # after vector search
FINAL_COUNT = 5 # after ranking

_ranker = None

def get_ranker():
    global _ranker
    if _ranker is None:
        with logfire.span("load flashrank model"):
            _ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
    return _ranker


def retriever_node(state):
    with logfire.span("node: retriever"):
        query = state["search_query"]

        with logfire.span("vector search"):
            candidates = search_chunks(query, top_k=CANDIDATE_COUNT)

        if not candidates:
            return {"hits": []}

        with logfire.span("rerank {n} candidates", n=len(candidates)):
            passages = [
                {"id": i, "text": c["text"]}
                for i, c in enumerate(candidates)
            ]

            reranked = get_ranker().rerank(RerankRequest(query=query, passages=passages))

            top = reranked[:FINAL_COUNT]

            hits = [
                {
                    "text": r["text"],
                    "rerank_score": float(r["score"]),
                    "vector_score": candidates[r["id"]]["score"],
                }
                for r in top
            ]

        logfire.info(
            "retrieved {n} after rerank, top score {s}",
            n=len(hits), s=hits[0]["rerank_score"] if hits else 0.0,
        )
        return {"hits": hits}
