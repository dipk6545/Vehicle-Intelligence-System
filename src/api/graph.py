"""
Top-level LangGraph Orchestrator for the Vehicle Intelligence System.
Routes incoming queries via Cloudflare @cf/meta/llama-3.2-3b-instruct and
dispatches to either the Text-to-SQL LangGraph or the Parent-Child Hybrid RAG LangGraph,
with per-session conversation memory via LangGraph MemorySaver.
"""

import os
from functools import lru_cache
from typing import Annotated, Any, Dict, List, Literal, Optional, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_groq import ChatGroq
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from src.api.rag_pipeline import run_rag_pipeline
from src.api.router import route_query
from src.api.text_to_sql_pipeline import run_text_to_sql_pipeline


class VehicleIntelligenceState(TypedDict):
    query: str
    top_k: int
    max_parents: int
    messages: Annotated[List[BaseMessage], add_messages]
    summary: str
    route: Optional[Literal["text_to_sql", "rag"]]
    answer: str
    sources: List[Dict[str, Any]]


def _recent_history(
    messages: List[BaseMessage],
    summary: str = "",
    limit: int = 6,
) -> List[Dict[str, str]]:
    """Convert recent LangChain messages (plus rolling summary) to role/content dicts."""
    past = messages[:-1] if len(messages) > 1 else []
    out: List[Dict[str, str]] = []
    if summary:
        out.append({"role": "system", "content": f"Summary of earlier conversation: {summary}"})
    for m in past[-limit:]:
        role = "user" if isinstance(m, HumanMessage) else "assistant"
        out.append({"role": role, "content": str(m.content)})
    return out


def route_node(state: VehicleIntelligenceState) -> dict:
    history = _recent_history(state.get("messages", []), state.get("summary", ""))
    return {"route": route_query(state["query"], chat_history=history)}


def text_to_sql_node(state: VehicleIntelligenceState) -> dict:
    history = _recent_history(state.get("messages", []), state.get("summary", ""))
    result = run_text_to_sql_pipeline(state["query"], chat_history=history)
    return {
        "answer": result["answer"],
        "sources": result.get("sources") or [],
        "messages": [AIMessage(content=result["answer"])],
    }


def rag_node(state: VehicleIntelligenceState) -> dict:
    history = _recent_history(state.get("messages", []), state.get("summary", ""))
    result = run_rag_pipeline(
        state["query"],
        top_k=state.get("top_k", 5),
        max_parents=state.get("max_parents", 2),
        chat_history=history,
    )
    return {
        "answer": result["answer"],
        "sources": result.get("sources") or [],
        "messages": [AIMessage(content=result["answer"])],
    }


def decide_route(state: VehicleIntelligenceState) -> str:
    return "text_to_sql" if state.get("route") == "text_to_sql" else "rag"


def summarize_history_node(state: VehicleIntelligenceState) -> dict:
    """Summarize older messages when history exceeds 8 messages and trim them from state."""
    messages = state.get("messages", [])
    if len(messages) <= 8:
        return {}

    existing_summary = state.get("summary", "")
    to_summarize = messages[:-4]
    convo_text = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Assistant'}: {m.content}"
        for m in to_summarize
    )
    prompt = (
        f"Existing summary:\n{existing_summary}\n\nNew messages to fold in:\n{convo_text}"
        if existing_summary
        else f"Summarize this conversation concisely, preserving vehicle models, specs, and user intent:\n{convo_text}"
    )
    api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY_1")
    llm = ChatGroq(model_name="openai/gpt-oss-120b", temperature=0.0, max_tokens=256, api_key=api_key)
    new_summary = llm.invoke([
        SystemMessage(content="You are a concise conversation summarizer."),
        HumanMessage(content=prompt),
    ]).content.strip()

    delete_ops = [RemoveMessage(id=m.id) for m in to_summarize if m.id is not None]
    return {"summary": new_summary, "messages": delete_ops}


def check_sql_fallback(state: VehicleIntelligenceState) -> str:
    """Fallback to RAG if text_to_sql fails (e.g., out-of-schema attribute)."""
    if state.get("answer", "").startswith("Failed to execute SQL query:"):
        return "rag"
    return "summarize"


@lru_cache(maxsize=1)
def get_orchestrator_graph():
    workflow = StateGraph(VehicleIntelligenceState)
    workflow.add_node("router", route_node)
    workflow.add_node("text_to_sql", text_to_sql_node)
    workflow.add_node("rag", rag_node)
    workflow.add_node("summarize", summarize_history_node)

    workflow.set_entry_point("router")
    workflow.add_conditional_edges(
        "router",
        decide_route,
        {"text_to_sql": "text_to_sql", "rag": "rag"},
    )
    workflow.add_conditional_edges(
        "text_to_sql",
        check_sql_fallback,
        {"rag": "rag", "summarize": "summarize"},
    )
    workflow.add_edge("rag", "summarize")
    workflow.add_edge("summarize", END)
    return workflow.compile(checkpointer=MemorySaver())


def run_vehicle_intelligence(
    query: str,
    session_id: str = "default",
    top_k: int = 5,
    max_parents: int = 2,
) -> Dict[str, Any]:
    app = get_orchestrator_graph()
    langfuse = Langfuse()
    handler = CallbackHandler()
    final_state = app.invoke(
        {
            "query": query,
            "top_k": top_k,
            "max_parents": max_parents,
            "messages": [HumanMessage(content=query)],
            "route": None,
            "answer": "",
            "sources": [],
        },
        config={
            "configurable": {"thread_id": session_id},
            "callbacks": [handler],
        },
    )
    langfuse.flush()
    return {
        "query": query,
        "route": final_state["route"],
        "answer": final_state["answer"],
        "sources": final_state["sources"],
    }
