import nbformat as nbf

notebook_path = "/mnt/HDD/Agentic Ai Projects/Vehicle Intelligence System/notebooks/01_text_to_sql_experiment.ipynb"
with open(notebook_path, "r") as f:
    nb = nbf.read(f, as_version=4)

# Keep strictly Cells 1 to 5 only (indexes 0 to 4)
nb.cells = nb.cells[:5]

with open(notebook_path, "w") as f:
    nbf.write(nb, f)

print(f"Reverted! Notebook now has only {len(nb.cells)} cells.")
