"""Run notebook.ipynb from an empty folder without Jupyter (pip lines skipped; pictures saved). python run_notebook.py NOTEBOOK EMPTY_DIR"""
import json, os, sys, time, traceback
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
nb = json.load(open(sys.argv[1])); os.makedirs(sys.argv[2], exist_ok=True); os.chdir(sys.argv[2]); sys.path.insert(0, ""); n = [0]
def show(*a, **k):
    for f in plt.get_fignums(): plt.figure(f).savefig(f"figure_{n[0]:02d}.png", dpi=45, bbox_inches="tight"); n[0] += 1
    plt.close("all")
plt.show = show; G = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    s = "".join(c["source"]); t = time.time()
    if s.startswith("%%writefile"): h, b = s.split("\n", 1); Path(h.split()[1]).write_text(b); continue
    s = "\n".join(l[:len(l) - len(l.lstrip())] + "pass" if l.lstrip().startswith("!") else l for l in s.split("\n"))
    exec(compile(s, f"cell{i}", "exec"), G); print(f"cell {i} ok, {time.time() - t:.1f} s", flush=True)
print("NOTEBOOK_OK", n[0], "figures")
