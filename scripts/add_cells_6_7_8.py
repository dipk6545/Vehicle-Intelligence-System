import nbformat as nbf

notebook_path = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/notebooks/01_text_to_sql_experiment.ipynb"
with open(notebook_path, "r") as f:
    nb = nbf.read(f, as_version=4)

# Cell 6: Self-Correction Node
c6 = """# Node 3: Self-Correction Node
# If PostgreSQL rejects a query, this node gives the LLM the exact error message
# so it can inspect its mistake and output a corrected SQL query.

def self_correct_node(state: AgentState) -> dict:
    correction_prompt = f\"\"\"The previously generated SQL failed to execute on PostgreSQL.

FAILED SQL:
{state['sql']}

POSTGRESQL ERROR:
{state['error']}

Please inspect the error and the database schema:
{SCHEMA_CONTEXT}

Fix the SQL query so it runs properly.
Rules:
- Return ONLY the raw corrected SQL query.
- Do not write explanations or markdown blocks.
\"\"\"
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=correction_prompt)
    ]
    response = llm.invoke(messages)
    clean_sql = response.content.replace("```sql", "").replace("```", "").strip()
    
    # Update state: new SQL, clear previous error, increment retry count
    return {
        "sql": clean_sql,
        "error": None,
        "retry_count": state["retry_count"] + 1
    }

print("Node 'self_correct_node' defined successfully!")
"""

# Cell 7: Assemble & Compile LangGraph
c7 = """# Cell 7: Assemble & Compile the LangGraph Workflow
from langgraph.graph import StateGraph, END

# Conditional Routing Logic:
# After executing SQL, decide where to go based on whether there was an error.
def decide_next_step(state: AgentState) -> str:
    # If there was an error and we haven't exceeded 2 retries, go self-correct!
    if state.get("error"):
        if state["retry_count"] < 2:
            print(f"⚠️ SQL Error detected: {state['error']}. Routing to Self-Correction (Attempt {state['retry_count'] + 1})...")
            return "self_correct"
        else:
            print("❌ Max retries reached. Stopping.")
            return END
    # If success (no error), we are done!
    return END

# 1. Initialize Graph with our AgentState
workflow = StateGraph(AgentState)

# 2. Add our Nodes
workflow.add_node("generate_sql", generate_sql_node)
workflow.add_node("execute_sql", execute_sql_node)
workflow.add_node("self_correct", self_correct_node)

# 3. Define the Flow (Edges)
# Start at generate_sql
workflow.set_entry_point("generate_sql")

# generate_sql always goes to execute_sql
workflow.add_edge("generate_sql", "execute_sql")

# After execute_sql, use conditional routing:
workflow.add_conditional_edges(
    "execute_sql",
    decide_next_step,
    {
        "self_correct": "self_correct",
        END: END
    }
)

# After self_correct, loop BACK to execute_sql to test the fix!
workflow.add_edge("self_correct", "execute_sql")

# 4. Compile the Graph into an executable Agent
app = workflow.compile()
print("LangGraph Agent Compiled Successfully with Self-Correction Loop!")
"""

# Cell 8: Test Query
c8 = """# Cell 8: Test the LangGraph Agent on Real Natural Language Queries

def ask_agent(user_question: str):
    print(f"\\n{'='*70}\\nQUESTION: {user_question}\\n{'='*70}")
    
    initial_state: AgentState = {
        "question": user_question,
        "sql": None,
        "error": None,
        "results": None,
        "retry_count": 0
    }
    
    # Run the graph
    final_state = app.invoke(initial_state)
    
    print(f"\\nFINAL EXECUTED SQL:\\n{final_state['sql']}\\n")
    print(f"RETRIES NEEDED: {final_state['retry_count']}")
    
    results = final_state.get("results")
    if results:
        print(f"ROWS RETURNED: {len(results)}\\n")
        # Pretty print results as clean records
        for idx, row in enumerate(results[:5], 1):
            print(f"  [{idx}] {row}")
    else:
        print(f"No results or failed with error: {final_state.get('error')}")

# Run a test query!
ask_agent("Show me the top 5 most powerful bikes with engine above 300cc under 3 lakh rupees")
"""

nb.cells.extend([
    nbf.v4.new_code_cell(c6),
    nbf.v4.new_code_cell(c7),
    nbf.v4.new_code_cell(c8)
])

with open(notebook_path, "w") as f:
    nbf.write(nb, f)

print("Added Cells 6, 7, and 8 to the notebook!")
