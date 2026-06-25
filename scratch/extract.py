import json

with open('implementation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

code_cells = []
for idx, cell in enumerate(nb.get('cells', [])):
    if cell.get('cell_type') == 'code':
        source = "".join(cell.get('source', []))
        code_cells.append(f"# --- CELL {idx} ---\n{source}\n")

with open('scratch/notebook_code.py', 'w', encoding='utf-8') as f:
    f.write("\n".join(code_cells))

print("Done extracting!")
