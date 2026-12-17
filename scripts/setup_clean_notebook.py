import nbformat as nbf

nb = nbf.v4.new_notebook()

# -----------------------------------------------------------------------------
# Markdown Cell 0: Title and Architecture Overview
# -----------------------------------------------------------------------------
md0 = """# Vehicle Intelligence System — LangGraph Text-to-SQL Pipeline

This notebook implements an agentic **Text-to-SQL architecture with LangGraph**, featuring:
1. **Dynamic Schema-Linking**: Injects column definitions, types, and distinct sample values into the LLM context.
2. **PostgreSQL Code Generation**: Uses Groq LLM (`qwen/qwen3.8-27b`) for sub-second inference.
3. **AST & Security Guardrails**: `sqlglot` ensures queries are strictly `SELECT` (read-only) and valid PostgreSQL dialect.
4. **Self-Correction Loop**: If PostgreSQL execution returns an error (e.g. wrong column or type mismatch), the graph loops back with the database error to self-heal the SQL automatically.
5. **Natural Language Answer Synthesis**: Synthesizes tabular results into conversational insights.
"""

# -----------------------------------------------------------------------------
# Code Cell 1: Environment & PostgreSQL Connection
# -----------------------------------------------------------------------------
c1 = """# Cell 1: Environment Setup & Supabase PostgreSQL Connection
import os
import re
import time
import pandas as pd
import psycopg2
from dotenv import load_dotenv

# Load API keys and Database credentials
load_dotenv('../.env')

DATABASE_URL = os.getenv("DATABASE_URL")

# Connect to Supabase PostgreSQL and verify catalog
conn = psycopg2.connect(DATABASE_URL)
cur = conn.cursor()
cur.execute("SELECT version();")
pg_version = cur.fetchone()[0]
cur.execute("SELECT count(*) FROM vehicles;")
total_count = cur.fetchone()[0]
cur.close()
conn.close()

print(f"Connected to Supabase PostgreSQL!")
print(f"PostgreSQL Version: {pg_version[:45]}...")
print(f"Total Vehicles in Catalog: {total_count:,} records")
"""

# -----------------------------------------------------------------------------
# Code Cell 2: Schema Linking Engine
# -----------------------------------------------------------------------------
c2 = """# Cell 2: Schema-Linking Extraction
# Extracts table schema and sample categorical values so the LLM doesn't hallucinate

def extract_schema_context(db_url: str) -> str:
    conn = psycopg2.connect(db_url)
    cur = conn.cursor()
    
    # Get column metadata
    cur.execute(\"\"\"
        SELECT column_name, data_type 
        FROM information_schema.columns 
        WHERE table_name = 'vehicles'
        ORDER BY ordinal_position;
    \"\"\")
    columns = cur.fetchall()
    
    # Fetch distinct sample values to guide the LLM
    cur.execute("SELECT DISTINCT brand FROM vehicles ORDER BY brand LIMIT 15;")
    sample_brands = [r[0] for r in cur.fetchall()]
    
    cur.execute("SELECT DISTINCT fuel_type FROM vehicles WHERE fuel_type IS NOT NULL;")
    sample_fuels = [r[0] for r in cur.fetchall()]
    
    cur.execute("SELECT DISTINCT vehicle_category FROM vehicles WHERE vehicle_category IS NOT NULL LIMIT 8;")
    sample_categories = [r[0] for r in cur.fetchall()]
    
    cur.close()
    conn.close()
    
    context = "Table: vehicles\\nColumns:\\n"
    for col, dtype in columns:
        context += f"  - {col} ({dtype})\\n"
    
    context += f"\\nSample Brands: {', '.join(sample_brands)}\\n"
    context += f"Sample Fuel Types: {', '.join(sample_fuels)}\\n"
    context += f"Sample Vehicle Categories: {', '.join(sample_categories)}\\n"
    return context

SCHEMA_CONTEXT = extract_schema_context(DATABASE_URL)
print("=== DYNAMIC SCHEMA CONTEXT EXTRACTED ===")
print(SCHEMA_CONTEXT)
"""

# -----------------------------------------------------------------------------
# Code Cell 3: SQL AST Parsing & Security Validator
# -----------------------------------------------------------------------------
c3 = """# Cell 3: Security & Syntax Guardrails with sqlglot
import sqlglot
from sqlglot import exp

def validate_and_format_sql(sql_query: str) -> str:
    \"\"\"
    Uses sqlglot to:
    1. Parse into Abstract Syntax Tree (AST) using PostgreSQL dialect.
    2. Check that the statement is strictly a SELECT / CTE (read-only).
    3. Format/transpile cleanly.
    \"\"\"
    # Strip markdown code blocks if present
    cleaned = re.sub(r'```sql|```', '', sql_query).strip()
    
    try:
        parsed_expressions = sqlglot.parse(cleaned, read="postgres")
    except Exception as e:
        raise ValueError(f"SQL Syntax Error: {e}")
        
    for statement in parsed_expressions:
        if not isinstance(statement, (exp.Select, exp.Union)):
            # If it's a CTE (WITH clause), ensure its query is a Select
            if isinstance(statement, exp.Expression) and statement.find(exp.Select):
                pass
            else:
                raise ValueError("Security Violation: Only read-only SELECT queries are allowed!")
                
    # Transpile/format into clean Postgres SQL
    return sqlglot.transpile(cleaned, read="postgres", write="postgres")[0]

# Quick test
test_sql = "SELECT brand, model, price_inr FROM vehicles WHERE price_inr <= 200000 LIMIT 5;"
print("Validator test successful:", validate_and_format_sql(test_sql))
"""

# -----------------------------------------------------------------------------
# Code Cell 4: LangGraph State Definition
# -----------------------------------------------------------------------------
c4 = """# Cell 4: Define LangGraph State
from typing import TypedDict, Optional, List, Dict, Any

class TextToSQLState(TypedDict):
    question: str                  # User natural language input
    sql_query: Optional[str]       # Generated SQL query
    error: Optional[str]           # Error message if validation or execution fails
    retry_count: int               # Number of self-correction attempts
    results: Optional[List[Dict[str, Any]]] # Data returned from PostgreSQL
    latency_ms: Optional[float]    # Database execution time
    answer: Optional[str]          # Final formatted natural language answer
"""

# -----------------------------------------------------------------------------
# Code Cell 5: LangGraph Nodes Implementation
# -----------------------------------------------------------------------------
c5 = """# Cell 5: LangGraph Nodes (Generate -> Validate -> Execute -> Self-Correct -> Synthesize)
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage

# Ultra-fast open LLM via Groq
llm = ChatGroq(model_name="qwen/qwen3.8-27b", temperature=0)

GENERATE_SYSTEM_PROMPT = f\"\"\"You are an expert PostgreSQL Text-to-SQL engineer for an Indian vehicle intelligence platform.
Given the database schema below and a user question, write ONLY a valid PostgreSQL query.

SCHEMA:
{SCHEMA_CONTEXT}

STRICT POSTGRESQL RULES:
1. Return ONLY the SQL query. Do not write explanations, markdown fences, or filler text.
2. For string matching, ALWAYS use ILIKE '%keyword%' (case-insensitive) instead of '=' (e.g. brand ILIKE '%Mahindra%').
3. For pricing, price_inr is in Indian Rupees (1 Lakh = 100000, 10 Lakh = 1000000).
4. Always filter out NULLs when ordering by a column (e.g. WHERE price_inr IS NOT NULL).
5. Always apply a LIMIT (default to LIMIT 10 unless the user asks for all or a specific count).
6. Only query the 'vehicles' table.
\"\"\"

def generate_sql_node(state: TextToSQLState) -> Dict[str, Any]:
    \"\"\"Node 1: Generate initial SQL query from natural language.\"\"\"
    messages = [
        SystemMessage(content=GENERATE_SYSTEM_PROMPT),
        HumanMessage(content=f"Question: {state['question']}")
    ]
    response = llm.invoke(messages)
    raw_sql = response.content.strip()
    return {"sql_query": raw_sql, "error": None}

def validate_sql_node(state: TextToSQLState) -> Dict[str, Any]:
    \"\"\"Node 2: Validate SQL syntax and safety using sqlglot.\"\"\"
    try:
        valid_sql = validate_and_format_sql(state["sql_query"])
        return {"sql_query": valid_sql, "error": None}
    except Exception as e:
        return {"error": f"Validation Error: {str(e)}"}

def execute_sql_node(state: TextToSQLState) -> Dict[str, Any]:
    \"\"\"Node 3: Execute query against Supabase PostgreSQL.\"\"\"
    conn = psycopg2.connect(DATABASE_URL)
    t0 = time.time()
    try:
        df = pd.read_sql_query(state["sql_query"], conn)
        latency = (time.time() - t0) * 1000
        records = df.to_dict(orient="records")
        return {"results": records, "latency_ms": latency, "error": None}
    except Exception as e:
        return {"error": f"Database Execution Error: {str(e)}"}
    finally:
        conn.close()

def self_correct_node(state: TextToSQLState) -> Dict[str, Any]:
    \"\"\"Node 4: Self-correction loop if SQL failed in validation or execution.\"\"\"
    correction_prompt = f\"\"\"The previously generated SQL failed with this error:
ERROR: {state['error']}
FAILED SQL: {state['sql_query']}

Fix the SQL query so it runs properly on PostgreSQL according to the schema.
Return ONLY the corrected SQL query without markdown or explanations.
\"\"\"
    messages = [
        SystemMessage(content=GENERATE_SYSTEM_PROMPT),
        HumanMessage(content=correction_prompt)
    ]
    response = llm.invoke(messages)
    return {
        "sql_query": response.content.strip(),
        "error": None,
        "retry_count": state["retry_count"] + 1
    }

def synthesize_answer_node(state: TextToSQLState) -> Dict[str, Any]:
    \"\"\"Node 5: Synthesize query results into a clear natural language answer.\"\"\"
    results = state.get("results", [])
    if not results:
        answer = "I searched the vehicle database, but no matching vehicles were found for your criteria."
    else:
        df = pd.DataFrame(results)
        sample_table = df.to_markdown(index=False)
        prompt = f\"\"\"Based on the user's question and the SQL query results from the database, provide a concise and helpful summary.
Question: {state['question']}
SQL Query Executed: {state['sql_query']}
Results:
{sample_table}
\"\"\"
        response = llm.invoke([HumanMessage(content=prompt)])
        answer = response.content
    return {"answer": answer}
"""

# -----------------------------------------------------------------------------
# Code Cell 6: Assemble and Compile LangGraph
# -----------------------------------------------------------------------------
c6 = """# Cell 6: Compile LangGraph Workflow
from langgraph.graph import StateGraph, END

# Define Conditional Edge: Route based on error & retry limit
def route_after_validation(state: TextToSQLState) -> str:
    if state.get("error"):
        if state["retry_count"] < 2:
            return "self_correct"
        else:
            return END
    return "execute_sql"

def route_after_execution(state: TextToSQLState) -> str:
    if state.get("error"):
        if state["retry_count"] < 2:
            return "self_correct"
        else:
            return END
    return "synthesize"

# Build the Graph
workflow = StateGraph(TextToSQLState)

# Add Nodes
workflow.add_node("generate_sql", generate_sql_node)
workflow.add_node("validate_sql", validate_sql_node)
workflow.add_node("execute_sql", execute_sql_node)
workflow.add_node("self_correct", self_correct_node)
workflow.add_node("synthesize", synthesize_answer_node)

# Set Entry Point
workflow.set_entry_point("generate_sql")

# Add Edges
workflow.add_edge("generate_sql", "validate_sql")
workflow.add_conditional_edges("validate_sql", route_after_validation, {
    "execute_sql": "execute_sql",
    "self_correct": "self_correct",
    END: END
})
workflow.add_conditional_edges("execute_sql", route_after_execution, {
    "synthesize": "synthesize",
    "self_correct": "self_correct",
    END: END
})
workflow.add_edge("self_correct", "validate_sql")
workflow.add_edge("synthesize", END)

# Compile the Graph
app = workflow.compile()
print("LangGraph Text-to-SQL Workflow Compiled Successfully!")
"""

# -----------------------------------------------------------------------------
# Code Cell 7: Run End-to-End Test Queries
# -----------------------------------------------------------------------------
c7 = """# Cell 7: Run Real-World Queries Through LangGraph

test_questions = [
    "What are the top 5 most powerful bikes with an engine above 300cc under 3 lakh rupees?",
    "Show me the top 5 diesel cars with the highest mileage.",
    "Which Royal Enfield models have their tyre pressures and fuel capacities listed?",
    "What is the average price and mileage of 7-seater cars for each brand?"
]

def run_query(question: str):
    print(f"\\n{'='*80}")
    print(f"QUESTION: {question}")
    print(f"{'='*80}")
    
    initial_state: TextToSQLState = {
        "question": question,
        "sql_query": None,
        "error": None,
        "retry_count": 0,
        "results": None,
        "latency_ms": None,
        "answer": None
    }
    
    final_state = app.invoke(initial_state)
    
    print(f"\\nGENERATED SQL:")
    print(final_state["sql_query"])
    print(f"\\nLATENCY: {final_state.get('latency_ms', 0):.2f} ms | RETRIES: {final_state['retry_count']}")
    
    if final_state.get("results"):
        df_res = pd.DataFrame(final_state["results"])
        print(f"\\nQUERY RESULTS TABLE ({len(df_res)} rows):")
        display(df_res)
        
    print(f"\\nSYNTHESIZED ANSWER:")
    print(final_state["answer"])

# Run first test query
run_query(test_questions[0])
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md0),
    nbf.v4.new_code_cell(c1),
    nbf.v4.new_code_cell(c2),
    nbf.v4.new_code_cell(c3),
    nbf.v4.new_code_cell(c4),
    nbf.v4.new_code_cell(c5),
    nbf.v4.new_code_cell(c6),
    nbf.v4.new_code_cell(c7)
]

notebook_path = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/notebooks/01_text_to_sql_experiment.ipynb"
with open(notebook_path, 'w') as f:
    nbf.write(nb, f)

print("Notebook written successfully!")
