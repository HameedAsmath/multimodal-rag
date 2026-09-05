# graph/nodes/planner.py
import json
import logfire
from clients import groq_client
from config import settings
from graph.nodes.llm_utils import strip_reasoning


PLANNER_PROMPT = """You classify the user's message and prepare a search query.

Decide the route:
- "CONVERSATIONAL" if the message is small talk, thanks, a greeting, or answerable purely from the chat history.
- "TECHNICAL" if answering needs looking up documents.

If TECHNICAL, write a standalone search query. Resolve any pronouns using the chat history.
Example: history mentions Kubernetes, user asks "how does its networking work?"
-> search_query: "Kubernetes networking Service"

Reply with ONLY valid JSON, no markdown, no explanation:
{"route": "CONVERSATIONAL" or "TECHNICAL", "search_query": "..."}"""


def planner_node(state):
    with logfire.span("node: planner"):

        history_text = "\n".join(
            f"{turn['role']}: {turn['content']}" for turn in state.get("history", [])
        ) or "(no previous conversation)"

        response = groq_client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=[
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content":
                    f"Chat history:\n{history_text}\n\nUser message: {state['question']}"},
            ],
            temperature=0,
        )

        raw = strip_reasoning(response.choices[0].message.content)

        # LLMs love wrapping JSON in ```json fences even when told not to.
        # Strip them before parsing.
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        # Parsing can fail — the model is text, not a guarantee.
        # If it does, fall back to TECHNICAL: retrieving unnecessarily is
        # much safer than skipping retrieval when we needed it.
        try:
            plan = json.loads(raw)
            route = plan.get("route", "TECHNICAL")
            search_query = plan.get("search_query") or state["question"]
        except json.JSONDecodeError:
            logfire.warn("planner returned invalid JSON: {raw}", raw=raw)
            route = "TECHNICAL"
            search_query = state["question"]

        logfire.info("planner: route={route} query={q}", route=route, q=search_query)
        return {"route": route, "search_query": search_query}