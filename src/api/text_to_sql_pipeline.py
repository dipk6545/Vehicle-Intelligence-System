"""
Modular Text-to-SQL Pipeline for the Vehicle Intelligence System.
Translated from notebooks/01_text_to_sql_experiment.ipynb:
- Dynamic PostgreSQL schema extraction (Supabase)
- Groq multi-key round-robin pool (qwen/qwen3.8-27b planner + openai/gpt-oss-120b self-corrector)
- Pydantic QueryPlan validation & deterministic SQL builder
- LangGraph dual-gate self-correction workflow
"""

import itertools
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

# Load .env from project root
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(_PROJECT_ROOT / ".env", override=True)

VALID_COLUMNS = {
    "id",
    "vehicle_category",
    "brand",
    "model",
    "variant",
    "fuel_type",
    "transmission",
    "engine_cc",
    "power_bhp",
    "torque_nm",
    "fuel_capacity_litres",
    "kerb_weight_kg",
    "wheelbase_mm",
    "ground_clearance_mm",
    "seat_height_mm",
    "brakes",
    "braking_system",
    "tyre_pressure_front_psi",
    "tyre_pressure_rear_psi",
    "price_inr",
    "mileage_kmpl",
    "source",
    "created_at",
}

_groq_keys = [
    k.strip()
    for k in [
        os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEY_1"),
        os.getenv("GROQ_API_KEY_2"),
        os.getenv("GROQ_API_KEY_3"),
        os.getenv("GROQ_API_KEY_4"),
    ]
    if k and k.strip()
]
_key_cycle = itertools.cycle(_groq_keys) if _groq_keys else None


# ---------------------------------------------------------------------------
# Database & LLM Helpers
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL not found! Check your .env file.")
    return create_engine(database_url)


@lru_cache(maxsize=1)
def get_schema_context() -> str:
    type_map = {
        "character varying": "varchar",
        "text": "varchar",
        "integer": "int",
        "numeric": "number",
        "timestamp with time zone": "timestamp",
    }
    engine = get_engine()
    with engine.connect() as conn:
        res = conn.execute(
            text(
                """
                SELECT column_name, data_type
                FROM information_schema.columns
                WHERE table_name = 'vehicles'
                ORDER BY ordinal_position;
                """
            )
        ).fetchall()
    cols = [f"{col}:{type_map.get(dtype, dtype)}" for col, dtype in res]
    return f"vehicles({', '.join(cols)})"


def get_llm(model: str = "qwen/qwen3.8-27b", temperature: float = 0.0) -> ChatGroq:
    if _key_cycle is None:
        raise ValueError("No active GROQ_API_KEY found in environment!")
    active_key = next(_key_cycle)
    return ChatGroq(model_name=model, temperature=temperature, api_key=active_key)


# ---------------------------------------------------------------------------
# Pydantic Query Plan Schema & Validator
# ---------------------------------------------------------------------------


class AggregateSpec(BaseModel):
    func: Literal["COUNT", "AVG", "SUM", "MIN", "MAX"]
    column: str
    alias: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def normalize_func_key(cls, data: Any):
        if isinstance(data, dict) and "function" in data and "func" not in data:
            data["func"] = data.pop("function")
        return data

    @field_validator("column")
    @classmethod
    def check_col(cls, v: str) -> str:
        if v != "*" and v not in VALID_COLUMNS:
            raise ValueError(f"Invalid aggregate column: {v}")
        return v


class FilterSpec(BaseModel):
    column: str
    op: Literal["ILIKE", "NOT ILIKE", "=", "!=", ">", "<", ">=", "<=", "IS NOT NULL", "IS NULL"]
    value: Optional[Any] = None

    @field_validator("column")
    @classmethod
    def check_col(cls, v: str) -> str:
        if v not in VALID_COLUMNS:
            raise ValueError(f"Invalid filter column: {v}")
        return v


class OrderBySpec(BaseModel):
    column: Optional[str] = None
    direction: Literal["ASC", "DESC"] = "ASC"

    @field_validator("column")
    @classmethod
    def check_col(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in VALID_COLUMNS:
            is_valid_alias = any(
                v.lower().startswith(p) for p in ["avg_", "count_", "max_", "min_", "sum_"]
            ) or v.lower().endswith(("_count", "_price", "_mileage", "_power", "_cc"))
            if not is_valid_alias:
                raise ValueError(f"Invalid order_by column: {v}")
        return v


class QueryPlan(BaseModel):
    columns: List[str] = Field(default_factory=list)
    aggregates: List[AggregateSpec] = Field(default_factory=list)
    filters: List[FilterSpec] = Field(default_factory=list)
    group_by: List[str] = Field(default_factory=list)
    order_by: OrderBySpec = Field(default_factory=OrderBySpec)
    # Removed default LIMIT 10; only apply LIMIT when the user explicitly requests one
    limit: Optional[int] = None
    explanation: Optional[str] = ""


def validate_and_parse_plan(raw_text: str) -> QueryPlan:
    cleaned = raw_text.replace("```json", "").replace("```", "").strip()
    parsed = json.loads(cleaned)
    return QueryPlan.model_validate(parsed)


# ---------------------------------------------------------------------------
# Deterministic SQL Builder
# ---------------------------------------------------------------------------


def build_sql_from_json(spec: dict) -> str:
    """Deterministically builds safe PostgreSQL query from validated JSON plan."""
    parts = []

    select_items = []
    for agg in spec.get("aggregates", []):
        func = agg["func"]
        col = agg["column"]
        alias = agg.get("alias") or f"{func.lower()}_{col}"
        if func == "AVG":
            select_items.append(f"ROUND(AVG({col})::numeric, 2) AS {alias}")
        elif func == "COUNT" and col != "*":
            select_items.append(f"COUNT({col}) AS {alias}")
        else:
            select_items.append(f"{func}({col}) AS {alias}")

    for col in spec.get("columns", []):
        if col not in select_items:
            select_items.append(col)

    if not select_items:
        select_items = ["*"]
    parts.append(f"SELECT {', '.join(select_items)}\nFROM vehicles")

    where_clauses = []
    for f in spec.get("filters", []):
        col, op, val = f["column"], f["op"], f.get("value")
        if op in ("IS NOT NULL", "IS NULL"):
            where_clauses.append(f"{col} {op}")
        elif isinstance(val, (int, float)):
            where_clauses.append(f"{col} {op} {val}")
        elif isinstance(val, str):
            clean_val = val.replace("'", "''")
            where_clauses.append(f"{col} {op} '{clean_val}'")
    if where_clauses:
        parts.append(f"WHERE {' AND '.join(where_clauses)}")

    if spec.get("group_by"):
        parts.append(f"GROUP BY {', '.join(spec['group_by'])}")

    order = spec.get("order_by", {})
    if order and order.get("column"):
        parts.append(f"ORDER BY {order['column']} {order.get('direction', 'ASC')}")
    elif not spec.get("aggregates") and not spec.get("group_by"):
        parts.append("ORDER BY id ASC")

    # Removed default LIMIT 10; only append LIMIT if explicitly specified
    limit = spec.get("limit")
    if limit is not None:
        parts.append(f"LIMIT {limit};")
    else:
        parts[-1] = parts[-1] + ";"
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LangGraph State & Nodes
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    question: str
    json_plan: Optional[Dict[str, Any]]
    sql: Optional[str]
    results: Optional[List[Dict[str, Any]]]
    error: Optional[str]
    retry_count: int


def _planner_prompt(schema_context: str) -> str:
    return f"""You are a JSON query planner for the Indian vehicle database `vehicles`.

SCHEMA:
{schema_context}

Return ONLY valid JSON:
{{
  "columns": [],
  "aggregates": [{{"func": "AVG", "column": "price_inr", "alias": "avg_price"}}],
  "filters": [{{"column": "", "op": "", "value": null}}],
  "group_by": [],
  "order_by": {{"column": null, "direction": "ASC"}},
  "limit": null,
  "explanation": ""
}}

RULES:
- Use only schema-defined columns.
- Operators: ILIKE, NOT ILIKE, =, !=, >, <, >=, <=, IS NOT NULL.
- Text matching: ILIKE '%keyword%'.
- CATEGORY RULES:
  * Never filter vehicle_category ILIKE '%car%'. For cars, filter vehicle_category NOT ILIKE '%Bike%' or match seating '%N Seater%'.
  * Seating: vehicle_category ILIKE '%5 Seater%', '%7 Seater%'.
- BRAKES:
  * 'both wheels disc' or 'dual disc': brakes ILIKE '%Disc%Disc%'.
  * 'braking_system' is for ABS/EBD (e.g., '%Dual Channel ABS%').
- PRICES (INR): 1L=100000, 10L=1000000, 1Cr=10000000.
- Numeric sorting requires an IS NOT NULL filter on the sorted column (value: null).
- Removed default limit 10: set "limit": null unless the user asks for a specific count (e.g., top 5).
- No aggregates/filters/grouping: use [].
- If no sorting: order_by.column = null.
- Return raw JSON only, without markdown fences or extra text.
"""


def generate_sql_node(state: AgentState) -> dict:
    active_llm = get_llm(model="qwen/qwen3.8-27b", temperature=0)
    prompt = _planner_prompt(get_schema_context())
    response = active_llm.invoke(
        [
            SystemMessage(content=prompt),
            HumanMessage(content=state["question"]),
        ]
    )
    try:
        validated_plan = validate_and_parse_plan(response.content)
        plan_dict = validated_plan.model_dump()
        # Reject empty plans (no columns, aggregates, or filters) so we don't
        # silently run `SELECT * FROM vehicles LIMIT 10;` on out-of-schema queries.
        if not plan_dict.get("columns") and not plan_dict.get("aggregates") and not plan_dict.get("filters"):
            raise ValueError("Empty QueryPlan: question is not answerable from the vehicles schema.")
        sql_query = build_sql_from_json(plan_dict)
        return {
            "json_plan": plan_dict,
            "sql": sql_query,
            "error": None,
            "retry_count": state.get("retry_count", 0),
        }
    except Exception as e:
        return {
            "json_plan": None,
            "sql": None,
            "error": f"Pydantic / Plan Error: {e}",
            "retry_count": state.get("retry_count", 0),
        }


def execute_sql_node(state: AgentState) -> dict:
    try:
        engine = get_engine()
        with engine.connect() as conn:
            result = conn.execute(text(state["sql"]))
            rows = [dict(r) for r in result.mappings().all()]
        return {
            "results": rows,
            "error": None,
            "retry_count": state.get("retry_count", 0),
        }
    except Exception as e:
        return {
            "results": None,
            "error": f"PostgreSQL Execution Error: {str(e)}",
            "retry_count": state.get("retry_count", 0),
        }


def self_correct_node(state: AgentState) -> dict:
    repair_prompt = f"""You are an expert PostgreSQL repair agent for table `vehicles`.
SCHEMA:
{get_schema_context()}

The previous query plan failed.
USER QUESTION: {state['question']}
ERROR ENCOUNTERED: {state['error']}
FAILED SQL: {state.get('sql', 'None')}

Fix the plan and output ONLY the corrected JSON plan.
Follow the exact same JSON format:
{{
  "columns": [],
  "aggregates": [],
  "filters": [{{"column": "", "op": "", "value": null}}],
  "group_by": [],
  "order_by": {{"column": null, "direction": "ASC"}},
  "limit": 10,
  "explanation": "why this fixes the issue"
}}
Return raw JSON only.
"""
    corrector_llm = get_llm(model="openai/gpt-oss-120b", temperature=0.1)
    response = corrector_llm.invoke(
        [
            SystemMessage(content=repair_prompt),
            HumanMessage(content="Output the corrected JSON plan."),
        ]
    )
    try:
        validated_plan = validate_and_parse_plan(response.content)
        plan_dict = validated_plan.model_dump()
        # Reject empty plans (no columns, aggregates, or filters) so we don't
        # silently run `SELECT * FROM vehicles LIMIT 10;` on out-of-schema queries.
        if not plan_dict.get("columns") and not plan_dict.get("aggregates") and not plan_dict.get("filters"):
            raise ValueError("Empty QueryPlan: question is not answerable from the vehicles schema.")
        sql_query = build_sql_from_json(plan_dict)
        return {
            "json_plan": plan_dict,
            "sql": sql_query,
            "error": None,
            "retry_count": state.get("retry_count", 0) + 1,
        }
    except Exception as e:
        return {
            "error": f"Repair Failed: {e}",
            "retry_count": state.get("retry_count", 0) + 1,
        }


def route_after_generation(state: AgentState) -> str:
    if state.get("error"):
        return "self_correct" if state.get("retry_count", 0) < 3 else END
    return "execute_sql"


def route_after_execution(state: AgentState) -> str:
    if state.get("error"):
        return "self_correct" if state.get("retry_count", 0) < 3 else END
    return END


@lru_cache(maxsize=1)
def get_text_to_sql_app():
    workflow = StateGraph(AgentState)
    workflow.add_node("generate_sql", generate_sql_node)
    workflow.add_node("execute_sql", execute_sql_node)
    workflow.add_node("self_correct", self_correct_node)

    workflow.set_entry_point("generate_sql")
    workflow.add_conditional_edges(
        "generate_sql",
        route_after_generation,
        {"execute_sql": "execute_sql", "self_correct": "self_correct", END: END},
    )
    workflow.add_conditional_edges(
        "execute_sql",
        route_after_execution,
        {"self_correct": "self_correct", END: END},
    )
    workflow.add_edge("self_correct", "execute_sql")
    return workflow.compile()


# ---------------------------------------------------------------------------
# Public Entrypoint
# ---------------------------------------------------------------------------


def format_sql_answer(query: str, sql: str, results: List[Dict[str, Any]]) -> str:
    """Summarize SQL rows into a concise, natural-language answer using ChatGroq."""
    llm = get_llm(model="openai/gpt-oss-120b", temperature=0.1)
    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    "You are a helpful vehicle catalog assistant. "
                    "Answer the user's question clearly and concisely using ONLY the provided SQL query results. "
                    "Format prices in INR (e.g., ₹1,49,900) and include units (kmpl, L, cc, bhp, Nm) where applicable. "
                    "If some rows have null values for certain fields, mention only the available values."
                )
            ),
            HumanMessage(
                content=f"Question: {query}\nSQL: {sql}\nResults: {json.dumps(results, default=str)}"
            ),
        ]
    )
    return response.content.strip()


def run_text_to_sql_pipeline(
    query: str,
    chat_history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Execute the LangGraph Text-to-SQL pipeline and return answer + SQL/rows."""
    effective_query = query
    if chat_history:
        ctx = "\n".join(f"{m['role']}: {m['content'][:150]}" for m in chat_history[-4:])
        effective_query = f"Conversation context:\n{ctx}\n\nCurrent question: {query}"

    app = get_text_to_sql_app()
    final_state = app.invoke({"question": effective_query, "retry_count": 0})

    sql = final_state.get("sql")
    results = final_state.get("results") or []
    error = final_state.get("error")

    if error:
        answer = f"Failed to execute SQL query: {error}"
    elif not results:
        answer = "No matching records found in the vehicles database."
    else:
        answer = format_sql_answer(query, sql, results)

    return {
        "answer": answer,
        "sources": [{"sql": sql, "rows": results, "retries": final_state.get("retry_count", 0)}],
    }
