import logfire
from fastapi import FastAPI
from ingestion.ingest import ingest_file
from retrival.search import search_chunks
from guardrails_rails import rails
from fastapi.middleware.cors import CORSMiddleware
from graph.nodes.llm_utils import strip_reasoning
import os
import psutil



app = FastAPI()
origins = [
    "http://localhost:3000",
    # One or more frontend addresses, separated by commas
    *[u.strip() for u in os.environ.get("FRONTEND_URL", "").split(",") if u.strip()],
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


logfire.configure()
logfire.instrument_fastapi(app)


@app.get("/")
def home():
    return {"status": "alive"}

@app.post("/ingest")
def ingest_endpoint():
    count = ingest_file("Data/sample.txt")
    return {"stored_points": count}

@app.post("/search")
def search_endpoint(question: str, top_result: int = 3):
    results = search_chunks(question, top_result)
    return {"question": question, "results": results}

@app.post("/chat")
async def chat_endpoint(question: str, thread_id: str = "default"):
    response = await rails.generate_async(
        messages=[
            {"role": "context", "content": {"thread_id": thread_id}},
            {"role": "user", "content": question},
        ]
    )
    return {"answer": strip_reasoning(response["content"])}


@app.get("/debug/memory")
def memory_usage():
    process = psutil.Process(os.getpid())
    mb = process.memory_info().rss / (1024 * 1024)
    return {"memory_mb": round(mb, 2)}
