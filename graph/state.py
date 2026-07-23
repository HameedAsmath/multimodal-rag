# graph/state.py
from typing import TypedDict, List, Optional


class RAGState(TypedDict):
    question: str
    
    history: List[dict]

    route: str

    search_query: str

    hits: List[dict]

    answer: str