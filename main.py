import logfire
from fastapi import FastAPI
from ingestion.ingest import ingest_file
from retrival.search import search_chunks

app = FastAPI()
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