from nemoguardrails.actions import action

from graph.rag_graph import answer_question


@action(is_system_action=True)
async def call_rag_graph(question: str, thread_id: str = "default") -> str:
    result = answer_question(question, thread_id=thread_id)
    return result["answer"]
