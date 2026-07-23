import logfire

from clients import groq_client

from retrival.search import search_chunks


SYSTEM_PROMPT = """You are a helpful assistant that answers questions using ONLY the context provided.

Rules:
- Answer using only the information in the context below.
- If the context does not contain the answer, say "I don't know based on the provided documents."
- Do not use outside knowledge.
- Be concise."""


def answer_question(question, top_k=3):

    with logfire.span("answer_question", question=question):

        hits = search_chunks(question, top_k=top_k)

        with logfire.span("build prompt"):

            context = "\n\n---\n\n".join(hit["text"] for hit in hits)

            user_message = f"""Context:
{context}

Question: {question}"""

        with logfire.span("groq generation"):

            response = groq_client.chat.completions.create(
                model = "@rag-fallback/llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0,
            )

            answer = response.choices[0].message.content
        return {"answer": answer, "sources": hits}


if __name__ == "__main__":
    result = answer_question("How does Kubernetes handle a Pod that dies?")
    print("ANSWER:\n", result["answer"])
    print("\n--- SOURCES ---")
    for i, s in enumerate(result["sources"], start=1):
        print(f"\n[{i}] (score {s['score']:.3f})")
        print(s["text"][:200], "...")