import re
from collections import defaultdict
from pathlib import Path

LOG_FILE = Path("m9_results.txt")

def read_text_smart(path: Path) -> str:
    data = path.read_bytes()

    # UTF-16 often starts with BOM: FF FE (LE) or FE FF (BE)
    if data.startswith(b"\xff\xfe") or data.startswith(b"\xfe\xff"):
        return data.decode("utf-16", errors="ignore")

    # If it contains tons of NULs, it's almost surely UTF-16 without BOM (likely LE on Windows)
    nul_ratio = data.count(b"\x00") / max(1, len(data))
    if nul_ratio > 0.1:
        return data.decode("utf-16-le", errors="ignore")

    # Default
    return data.decode("utf-8", errors="ignore")

text = read_text_smart(LOG_FILE)

# auc[minedge][delta][cutoff] = value
auc = {1: defaultdict(dict), 3: defaultdict(dict)}

loaded_re = re.compile(r"Loaded:\s+.*?SemanticGraph_delta_(\d+)_cutoff_(\d+)_minedge_(\d+)\.pkl")
best_re   = re.compile(r"Best\s*AUC:\s*([0-9]*\.[0-9]+)")

loaded_matches = list(loaded_re.finditer(text))
best_matches = list(best_re.finditer(text))
print(f"DEBUG: Loaded matches found: {len(loaded_matches)}")
print(f"DEBUG: Best AUC matches found: {len(best_matches)}")

# Parse per block: for each Loaded, search until the next Loaded for Best AUC
for i, m in enumerate(loaded_matches):
    d = int(m.group(1))
    c = int(m.group(2))
    me = int(m.group(3))

    start = m.end()
    end = loaded_matches[i + 1].start() if i + 1 < len(loaded_matches) else len(text)
    block = text[start:end]

    m_auc = best_re.search(block)
    if not m_auc:
        continue

    val = float(m_auc.group(1))
    if me in auc:
        auc[me][d][c] = val

def print_table(minedge: int):
    deltas = [1, 3, 5]
    cutoffs = [0, 5, 25]

    print(f"\nArea under the Curve (AUC) for prediction of new edge_weights of {minedge}\n")
    print("cutoff=0\tcutoff=5\tcutoff=25")
    for d in deltas:
        row = []
        for c in cutoffs:
            v = auc[minedge].get(d, {}).get(c, None)
            row.append("-" if v is None else f"{v:.4f}")
        print(f"delta={d}\t" + "\t".join(row))

print_table(1)
print_table(3)
