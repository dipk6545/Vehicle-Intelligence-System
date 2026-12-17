"""
Query Router using LangChain ChatOpenAI pointed at Cloudflare Workers AI
(@cf/meta/llama-3.2-3b-instruct) with structured Pydantic output.
"""

import os
from functools import lru_cache
from typing import Dict, List, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

load_dotenv()

CF_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").replace('"', "").strip()
CF_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN", "").replace('"', "").strip()
CF_MODEL_ID = "@cf/openai/gpt-oss-120b"

# Explicitly list SQL columns so the router does not send manual-only specs
# (e.g., engine oil capacity, valve clearance, bolt torque) to text_to_sql.
ROUTER_SYSTEM_PROMPT = """You are a query router for a Vehicle Intelligence System.
Classify the user's question into exactly one of two routes:

1. "text_to_sql": ONLY for questions answerable by the PostgreSQL `vehicles` table, which has these exact columns:
   brand, model, variant, vehicle_category, fuel_type, transmission, engine_cc, power_bhp, torque_nm,
   fuel_capacity_litres, kerb_weight_kg, wheelbase_mm, ground_clearance_mm, seat_height_mm,
   brakes, braking_system, tyre_pressure_front_psi, tyre_pressure_rear_psi, price_inr, mileage_kmpl.
   Use this for catalog specs, prices, mileage, comparisons, filtering, counting, averages, or rankings.

2. "rag": For everything else, especially Royal Enfield owner/service manual questions:
   engine oil capacity/grade, coolant, spark plug gap, valve clearance, chain slack, bolt torque specs,
   maintenance procedures, troubleshooting, warning lights, or service intervals.

Examples:
- "What is the engine oil capacity for Royal Enfield Hunter 350?" -> {"route": "rag"}
- "What is the fuel tank capacity of Royal Enfield Hunter 350?" -> {"route": "text_to_sql"}
- "How do I adjust chain slack on Classic 350?" -> {"route": "rag"}
- "Show me 5 bikes with mileage above 50 kmpl sorted by price" -> {"route": "text_to_sql"}
- "Which is the cheapest bike of Royal Enfield?" -> {"route": "text_to_sql"}

Respond with the structured route decision."""


class RouteDecision(BaseModel):
    route: Literal["text_to_sql", "rag"] = Field(
        description="The target pipeline for the user's query."
    )


@lru_cache(maxsize=1)
def _get_router_chain():
    llm = ChatOpenAI(
        model=CF_MODEL_ID,
        api_key=CF_API_TOKEN,
        base_url=f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1",
        temperature=0.0,
        max_tokens=100,
    )
    return llm.with_structured_output(RouteDecision)


def route_query(query: str, chat_history: Optional[List[Dict[str, str]]] = None) -> Literal["text_to_sql", "rag"]:
    """Route a user query to 'text_to_sql' or 'rag' using LangChain structured output."""
    try:
        chain = _get_router_chain()
        history_block = ""
        if chat_history:
            lines = [f"{m['role']}: {m['content'][:150]}" for m in chat_history[-4:]]
            history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"
        decision: RouteDecision = chain.invoke(
            [
                SystemMessage(content=ROUTER_SYSTEM_PROMPT),
                HumanMessage(content=f"{history_block}Current question: {query}"),
            ]
        )
        print(f"Routing decision for query '{query}': {decision.route}")
        return decision.route
    except Exception:
        return "rag"
