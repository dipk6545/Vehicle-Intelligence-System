import nbformat as nbf

notebook_path = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/notebooks/01_text_to_sql_experiment.ipynb"
with open(notebook_path, "r") as f:
    nb = nbf.read(f, as_version=4)

# Updated Cell 4 with your exact optimized prompt
c4 = """# ==============================================================
# CELL 4: Node 1 - Generate SQL (User Optimized Prompt)
# ==============================================================
from langchain_core.messages import SystemMessage, HumanMessage

SYSTEM_PROMPT = f\"\"\"You are a PostgreSQL Text-to-SQL expert for an Indian vehicle intelligence platform.

SCHEMA:
{SCHEMA_CONTEXT}

RULES:
- Query only `vehicles`; use only schema-defined columns.
- Return exactly one raw PostgreSQL SELECT query. No markdown, comments or explanations.
- Use `ILIKE '%keyword%'` for all partial string matching.
- Match seating categories with spaces: '%6 Seater%', '%7 Seater%'.
- Use 'brakes' for disc/drum, 'braking_system' for ABS/EBD.
- Convert prices: 1 Lakh = 100000; 10 Lakh = 1000000; 1 Crore = 10000000.
- Exclude NULL numeric values when sorting or ranking.
- Select only required columns; never use SELECT *.
- Use appropriate WHERE, GROUP BY, HAVING, aggregate functions and ORDER BY.
- Default LIMIT 10; use the requested limit when specified.
- Generate read-only SQL. Never modify database data.
- Use valid PostgreSQL syntax.

EXAMPLES:

Q: 5 most expensive 6-seater cars?
SELECT brand, model, variant, price_inr FROM vehicles WHERE vehicle_category ILIKE '%6 Seater%' AND price_inr IS NOT NULL ORDER BY price_inr DESC LIMIT 5;

Q: Cheapest automatic cars under 10 lakh?
SELECT brand, model, variant, transmission, price_inr FROM vehicles WHERE transmission ILIKE '%automatic%' AND price_inr <= 1000000 AND price_inr IS NOT NULL ORDER BY price_inr ASC LIMIT 10;

Q: Tyre pressure for Hunter 350?
SELECT brand, model, tyre_pressure_front_psi, tyre_pressure_rear_psi, fuel_capacity_litres FROM vehicles WHERE model ILIKE '%hunter 350%' LIMIT 5;

Q: Average price of 7-seater cars by brand?
SELECT brand, ROUND(AVG(price_inr), 2) AS avg_price FROM vehicles WHERE vehicle_category ILIKE '%7 Seater%' AND price_inr IS NOT NULL GROUP BY brand ORDER BY avg_price ASC LIMIT 10;

Validate table names, columns, SQL syntax, currency conversion and LIMIT before returning. Output SQL only.
\"\"\"

def generate_sql_node(state: AgentState) -> dict:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=state["question"])
    ]
    response = llm.invoke(messages)
    clean_sql = response.content.replace("```sql", "").replace("```", "").strip()
    return {"sql": clean_sql, "error": None}

print("Updated 'generate_sql_node' with your optimized prompt successfully!")
"""

# Cell 4 is index 3 (0-based)
nb.cells[3] = nbf.v4.new_code_cell(c4)

with open(notebook_path, "w") as f:
    nbf.write(nb, f)

print("Cell 4 successfully updated in the notebook!")
