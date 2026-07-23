# graph/state.py
import operator
from typing import TypedDict, List, Annotated


class RAGState(TypedDict):
    question: str

    history: Annotated[List[dict], operator.add]

    route: str

    search_query: str

    hits: List[dict]

    answer: str