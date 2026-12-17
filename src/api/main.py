import traceback
from pathlib import Path
from typing import Literal, Optional, List, Dict, Any
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from src.api.greetings import GREETING_RESPONSES
import random

from src.api.graph import run_vehicle_intelligence

app = FastAPI(
    title="Vehicle Intelligence System API",
    description="Hybrid Text-to-SQL & Parent-Child RAG API for Royal Enfield Manuals & Vehicle Specs",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_PROJECT_SRC = str(Path(__file__).resolve().parents[1])


@app.exception_handler(Exception)
async def clean_exception_handler(request: Request, exc: Exception):
    """Log only frames from our src/ folder so the exact error line is immediately visible."""
    tb = traceback.extract_tb(exc.__traceback__)
    src_frames = [f for f in tb if _PROJECT_SRC in f.filename]
    print(f"\n[ERROR] {type(exc).__name__}: {exc}")
    for f in src_frames:
        print(f"  -> {f.filename}:{f.lineno} in {f.name}() | {f.line}")
    return JSONResponse(
        status_code=500,
        content={"error": f"{type(exc).__name__}: {exc}"},
    )


class QueryRequest(BaseModel):
    query: str
    session_id: str = "default"
    top_k: int = 5
    max_parents: int = 2


class QueryResponse(BaseModel):
    query: str
    route: Literal["text_to_sql", "rag"]
    answer: str
    sources: Optional[List[Dict[str, Any]]] = None


# route_query is imported from src.api.router


# run_text_to_sql_pipeline is imported from src.api.text_to_sql_pipeline


# run_rag_pipeline is imported from src.api.rag_pipeline


@app.get("/health")
def health_check():
    return {"status": "ok"}


def _match_greeting(query: str) -> Optional[str]:
    q = query.strip().lower().rstrip(".,!?")
    if q in GREETING_RESPONSES:
        return random.choice(GREETING_RESPONSES[q])
    return None


@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    greeting_reply = _match_greeting(request.query)
    if greeting_reply is not None:
        return QueryResponse(
            query=request.query,
            route="rag",
            answer=greeting_reply,
            sources=[],
        )
    result = run_vehicle_intelligence(
        request.query,
        session_id=request.session_id,
        top_k=request.top_k,
        max_parents=request.max_parents,
    )
    return QueryResponse(**result)
