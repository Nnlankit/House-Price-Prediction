import json

with open('implementation.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

output_lines = []
for cell in nb.get('cells', []):
    if cell.get('cell_type') == 'code':
        source = "".join(cell.get('source', []))
        if any(term in source for term in ['gb_search.fit', 'Gradient Boosting (RandomizedSearchCV)', 'best_gb', 'best_model_gradient_boosting']):
            output_lines.append("CELL SOURCE:")
            output_lines.append(source)
            output_lines.append("CELL OUTPUTS:")
            for out in cell.get('outputs', []):
                if 'text' in out:
                    output_lines.append("".join(out['text']))
                elif 'data' in out:
                    output_lines.append(out['data'].get('text/plain', ''))
            output_lines.append("-" * 50)

with open('scratch/best_params.txt', 'w', encoding='utf-8') as f:
    f.write("\n".join(output_lines))

print("Successfully written scratch/best_params.txt")
