# graph/nodes/responder.py
import logfire
from clients import groq_client
from config import settings
from graph.nodes.llm_utils import strip_reasoning


RESPONDER_PROMPT = """You are a helpful assistant.

If context documents are provided, answer using ONLY those documents. If they don't contain the answer, say "I don't know based on the provided documents."
If no context is provided, this is conversational — reply naturally using the chat history. Don't invent technical facts.

Be concise."""


def responder_node(state):
    with logfire.span("node: responder"):

        history_text = "\n".join(
            f"{t['role']}: {t['content']}" for t in state.get("history", [])
        ) or "(no previous conversation)"

        # hits is empty on the CONVERSATIONAL branch — the retriever never ran.
        hits = state.get("hits") or []

        if hits:
            context = "\n\n---\n\n".join(h["text"] for h in hits)
            context_block = f"Context documents:\n{context}\n\n"
        else:
            context_block = ""

        user_message = (
            f"Chat history:\n{history_text}\n\n"
            f"{context_block}"
            f"User question: {state['question']}"
        )
        print("context_block", context_block)
        response = groq_client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": RESPONDER_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0,
        )
        answer = strip_reasoning(response.choices[0].message.content)
        print("response", answer)
        return {"answer": answer}