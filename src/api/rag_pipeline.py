import os
import re
import json
import urllib.request
from itertools import cycle
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, field_validator
from qdrant_client import QdrantClient
from qdrant_client.http import models as rest_models
from rank_bm25 import BM25Okapi

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "Jina"

JINA_API_KEY = os.getenv("JINA_API_KEY", "jina_49a69581ac914116a4313bcdfdc0b87d0LDVxcAvg9JHBOgBpKQwpgXqD_YI")
CF_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").replace('"', "")
CF_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").replace('"', "")
CF_MODEL_ID = "@cf/meta/llama-3.2-3b-instruct"

GROQ_KEYS = list(dict.fromkeys(
    k for k in [
        os.getenv("GROQ_API_KEY_1"),
        os.getenv("GROQ_API_KEY_2"),
        os.getenv("GROQ_API_KEY_3"),
        os.getenv("GROQ_API_KEY_4"),
        os.getenv("GROQ_API_KEY"),
    ] if k
))
groq_key_cycle = cycle(GROQ_KEYS) if GROQ_KEYS else None

qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=15.0)

CANONICAL_MODELS = [
    "Hunter 350", "Classic 350", "Classic 500", "Classic 650",
    "Bullet 350", "Bullet 500", "Bullet 650", "Meteor 350",
    "Super Meteor 650", "Himalayan 411", "Himalayan 440", "Himalayan 450",
    "Scram 411", "Scram 440", "Interceptor 650", "Continental Gt 650",
    "Shotgun 650", "Bear 650", "Guerrilla 450", "Goan Classic 350",
    "Thunderbird 350x", "Thunderbird 500x",
]
CANONICAL_EDITIONS = ["BS6", "BS4"]


class VehicleQueryMetadata(BaseModel):
    brand: Optional[str] = Field(default=None)
    model: Optional[str] = Field(default=None)
    edition: Optional[str] = Field(default=None)

    @field_validator("model", mode="before")
    @classmethod
    def normalize_model(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        v_clean = str(v).strip().lower()
        for c in CANONICAL_MODELS:
            if c.lower() == v_clean:
                return c
        return None

    @field_validator("edition", mode="before")
    @classmethod
    def normalize_edition(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return None
        v_up = str(v).strip().upper()
        if "BS6" in v_up or "BS-VI" in v_up or "BSVI" in v_up:
            return "BS6"
        if "BS4" in v_up or "BS-IV" in v_up or "BSIV" in v_up:
            return "BS4"
        return None


def embed_query(query: str, dim: int = 768) -> List[float]:
    url = "https://api.jina.ai/v1/embeddings"
    payload = {
        "model": "jina-embeddings-v4",
        "task": "retrieval.query",
        "dimensions": dim,
        "input": [{"text": query}],
    }
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {JINA_API_KEY}", "Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["embedding"]


@lru_cache(maxsize=1)
def _get_metadata_chain():
    llm = ChatOpenAI(
        model=CF_MODEL_ID,
        api_key=CF_API_TOKEN,
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1",
        temperature=0.0,
        max_tokens=100,
    )
    return llm.with_structured_output(VehicleQueryMetadata)


def extract_query_metadata(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> VehicleQueryMetadata:
    system_prompt = (
        "You are an expert query metadata parser for Royal Enfield motorcycle manuals.\n"
        f"Valid models: {json.dumps(CANONICAL_MODELS)}. Valid editions: {json.dumps(CANONICAL_EDITIONS)}.\n"
        "If the current query omits the bike model, infer it from the recent conversation if present."
    )
    history_block = ""
    if chat_history:
        lines = [f"{m['role']}: {m['content'][:150]}" for m in chat_history[-4:]]
        history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"
    try:
        chain = _get_metadata_chain()
        meta = chain.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content="Query: What is the recommended tyre pressure for Hunter 350 bs6?"),
            AIMessage(content='{"brand": "Royal Enfield", "model": "Hunter 350", "edition": "BS6"}'),
            HumanMessage(content=f"{history_block}Query: {query}"),
        ])
    except Exception:
        meta = VehicleQueryMetadata()

    # Deterministic fallback: if LLM missed the model on a follow-up, scan recent history
    if not meta.model and chat_history:
        for m in reversed(chat_history):
            text_lower = m.get("content", "").lower()
            for model_name in CANONICAL_MODELS:
                if model_name.lower() in text_lower:
                    meta.model = model_name
                    break
            if meta.model:
                break
    return meta


def build_qdrant_filter(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Optional[rest_models.Filter]:
    meta = extract_query_metadata(query, chat_history=chat_history)
    must = []
    if meta.model:
        must.append(rest_models.FieldCondition(key="model", match=rest_models.MatchValue(value=meta.model)))
    if meta.edition:
        must.append(rest_models.FieldCondition(key="edition", match=rest_models.MatchValue(value=meta.edition)))
    return rest_models.Filter(must=must) if must else None


def _format_hit(hit_id: Any, score: float, payload: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "child_id": hit_id,
        "score": round(score, 4),
        "model": payload.get("model"),
        "edition": payload.get("edition"),
        "manual_name": payload.get("manual_name"),
        "section_title": payload.get("section_title"),
        "sub_section_title": payload.get("sub_section_title"),
        "page_numbers": payload.get("page_numbers"),
        "raw_text": payload.get("raw_text"),
        "parent_id": payload.get("parent_id"),
        "parent_text": payload.get("parent_text"),
        "parent_page_span": payload.get("parent_page_span"),
    }


def semantic_search(query: str, qdrant_filter: Optional[rest_models.Filter] = None, top_k: int = 15) -> List[Dict[str, Any]]:
    vec = embed_query(query)
    hits = qdrant_client.query_points(
        collection_name=COLLECTION_NAME, query=vec, query_filter=qdrant_filter, limit=top_k, with_payload=True
    ).points
    if not hits and qdrant_filter is not None:
        hits = qdrant_client.query_points(
            collection_name=COLLECTION_NAME, query=vec, query_filter=None, limit=top_k, with_payload=True
        ).points
    return [_format_hit(h.id, h.score, h.payload) for h in hits]


def bm25_search(query: str, qdrant_filter: Optional[rest_models.Filter] = None, top_k: int = 15) -> List[Dict[str, Any]]:
    points, offset = [], None
    while True:
        records, next_offset = qdrant_client.scroll(
            collection_name=COLLECTION_NAME, scroll_filter=qdrant_filter, offset=offset, limit=1000, with_payload=True, with_vectors=False
        )
        points.extend(records)
        if next_offset is None:
            break
        offset = next_offset
    if not points and qdrant_filter is not None:
        return bm25_search(query, qdrant_filter=None, top_k=top_k)

    tokenize = lambda t: re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", t.lower())
    bm25 = BM25Okapi([tokenize(p.payload.get("raw_text", "")) for p in points])
    scores = bm25.get_scores(tokenize(query))
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [_format_hit(points[i].id, float(scores[i]), points[i].payload) for i in top_idx if scores[i] > 0]


def reciprocal_rank_fusion(sem_hits: List[Dict[str, Any]], bm25_hits: List[Dict[str, Any]], k: int = 60, top_k: int = 15) -> List[Dict[str, Any]]:
    scores, doc_map = {}, {}
    for rank, d in enumerate(sem_hits, 1):
        cid = d["child_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        doc_map[cid] = d
    for rank, d in enumerate(bm25_hits, 1):
        cid = d["child_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        doc_map.setdefault(cid, d)
    return [{**doc_map[cid], "score": round(scores[cid], 6)} for cid in sorted(scores, key=scores.get, reverse=True)[:top_k]]


def hybrid_search(query: str, top_k: int = 15) -> List[Dict[str, Any]]:
    qf = build_qdrant_filter(query)
    with ThreadPoolExecutor(max_workers=6) as ex:
        f_sem = ex.submit(semantic_search, query, qf, top_k)
        f_bm25 = ex.submit(bm25_search, query, qf, top_k)
        sem_hits, bm25_hits = f_sem.result(), f_bm25.result()
    return reciprocal_rank_fusion(sem_hits, bm25_hits, top_k=top_k)


def rerank_candidates(query: str, candidates: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    payload = {
        "model": "jina-reranker-v3.5",
        "query": query,
        "documents": [c.get("raw_text") or "" for c in candidates],
        "top_n": min(top_n, len(candidates)),
    }
    req = urllib.request.Request(
        "https://api.jina.ai/v1/rerank",
        headers={"Authorization": f"Bearer {JINA_API_KEY}", "Content-Type": "application/json"},
        data=json.dumps(payload).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        results = json.loads(resp.read().decode("utf-8")).get("results", [])
    return [{**candidates[r["index"]], "score": round(r["relevance_score"], 4)} for r in results]


def resolve_parent_contexts(candidates: List[Dict[str, Any]], max_parents: int = 2) -> List[Dict[str, Any]]:
    seen = {}
    for hit in candidates:
        key = hit.get("parent_id") or hit["child_id"]
        if key not in seen:
            seen[key] = {
                "parent_id": key,
                "best_score": hit["score"],
                "model": hit["model"],
                "edition": hit["edition"],
                "manual_name": hit["manual_name"],
                "section_title": hit["section_title"],
                "sub_section_title": hit.get("sub_section_title"),
                "pages": hit.get("parent_page_span") or hit.get("page_numbers") or [],
                "full_context": hit.get("parent_text") or hit.get("raw_text"),
            }
        elif hit["score"] > seen[key]["best_score"]:
            seen[key]["best_score"] = hit["score"]
    return sorted(seen.values(), key=lambda x: x["best_score"], reverse=True)[:max_parents]


def generate_answer(
    query: str,
    parents: List[Dict[str, Any]],
    model_id: str = "openai/gpt-oss-120b",
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> str:
    if not parents:
        return "I could not find relevant information in the motorcycle manuals."
    context = "\n\n".join(
        f"[Source {i}: {p['manual_name']} | Section: {p['section_title']} | Pages: {p['pages']}]\n{p['full_context']}"
        for i, p in enumerate(parents, 1)
    )
    history_block = ""
    if chat_history:
        lines = [f"{m['role']}: {m['content'][:200]}" for m in chat_history[-4:]]
        history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"
    llm = ChatGroq(
        model_name=model_id,
        temperature=0.1,
        max_tokens=1500,
        api_key=next(groq_key_cycle),
    )
    response = llm.invoke([
        SystemMessage(content="Answer using ONLY the provided manual excerpts. State exact numbers and cite the manual name and section."),
        HumanMessage(content=f"{history_block}Context:\n{context}\n\nQuestion: {query}\nAnswer:"),
    ])
    return response.content.strip()


class RAGState(TypedDict):
    query: str
    top_k: int
    max_parents: int
    chat_history: Optional[List[Dict[str, str]]]
    semantic_hits: List[Dict[str, Any]]
    bm25_hits: List[Dict[str, Any]]
    candidates: List[Dict[str, Any]]
    reranked: List[Dict[str, Any]]
    parents: List[Dict[str, Any]]
    answer: str
    sources: List[Dict[str, Any]]


def _retrieve_node(state: RAGState) -> dict:
    # Run semantic and BM25 in parallel, and expose both separately in state for Langfuse tracing
    qf = build_qdrant_filter(state["query"], chat_history=state.get("chat_history"))
    with ThreadPoolExecutor(max_workers=6) as ex:
        f_sem = ex.submit(semantic_search, state["query"], qf, 15)
        f_bm25 = ex.submit(bm25_search, state["query"], qf, 15)
        sem_hits, bm25_hits = f_sem.result(), f_bm25.result()
    fused = reciprocal_rank_fusion(sem_hits, bm25_hits, top_k=15)
    return {
        "semantic_hits": sem_hits,
        "bm25_hits": bm25_hits,
        "candidates": fused,
    }


def _rerank_node(state: RAGState) -> dict:
    return {"reranked": rerank_candidates(state["query"], state["candidates"], top_n=state["top_k"])}


def _resolve_parents_node(state: RAGState) -> dict:
    parents = resolve_parent_contexts(state["reranked"], max_parents=state["max_parents"])
    sources = [
        {"manual_name": p["manual_name"], "section": p["section_title"], "pages": p["pages"], "score": p["best_score"]}
        for p in parents
    ]
    return {"parents": parents, "sources": sources}


def _generate_node(state: RAGState) -> dict:
    return {
        "answer": generate_answer(
            state["query"],
            state["parents"],
            chat_history=state.get("chat_history"),
        )
    }


@lru_cache(maxsize=1)
def get_rag_graph():
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", _retrieve_node)
    workflow.add_node("rerank", _rerank_node)
    workflow.add_node("resolve_parents", _resolve_parents_node)
    workflow.add_node("generate", _generate_node)

    workflow.set_entry_point("retrieve")
    workflow.add_edge("retrieve", "rerank")
    workflow.add_edge("rerank", "resolve_parents")
    workflow.add_edge("resolve_parents", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


def run_rag_pipeline(
    query: str,
    top_k: int = 5,
    max_parents: int = 2,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    app = get_rag_graph()
    final_state = app.invoke({
        "query": query,
        "top_k": top_k,
        "max_parents": max_parents,
        "chat_history": chat_history,
        "semantic_hits": [],
        "bm25_hits": [],
        "candidates": [],
        "reranked": [],
        "parents": [],
        "answer": "",
        "sources": [],
    })
    return {"answer": final_state["answer"], "sources": final_state["sources"]}
