# graph/rag_graph.py
import logfire
from langgraph.graph import StateGraph, START, END
from psycopg_pool import ConnectionPool
from langgraph.checkpoint.postgres import PostgresSaver
from config import settings

from graph.state import RAGState
from graph.nodes.planner import planner_node
from graph.nodes.retriever import retriever_node
from graph.nodes.responder import responder_node

pool = ConnectionPool(
    conninfo=settings.DATABASE_URL,
    max_size=20,
    min_size=1,
    max_idle=300,
    check=ConnectionPool.check_connection,
    kwargs={"autocommit": True, "prepare_threshold": 0},
)

checkpointer = PostgresSaver(pool)
checkpointer.setup()

def route_after_planner(state: RAGState) -> str:
    if state["route"] == "CONVERSATIONAL":
        return "responder"
    return "retriever"


builder = StateGraph(RAGState)

builder.add_node("planner", planner_node)
builder.add_node("retriever", retriever_node)
builder.add_node("responder", responder_node)

builder.add_edge(START, "planner")

builder.add_conditional_edges(
    "planner",
    route_after_planner,
    {
        "responder": "responder",
        "retriever": "retriever"
    },
)

builder.add_edge("retriever", "responder")
builder.add_edge("responder", END)

rag_graph = builder.compile(checkpointer=checkpointer)


def answer_question(question, thread_id="default"):
    with logfire.span("rag graph", question=question):
        config = {"configurable": {"thread_id": thread_id}}
        final = rag_graph.invoke({
            "question": question,
        }, config=config)
        return {
            "answer": final["answer"],
            "route": final["route"],
            "sources": final.get("hits", []),
        }

if __name__ == "__main__":
    r = answer_question("how do they get a stable address?", thread_id="persist-test")
    print(r["answer"])