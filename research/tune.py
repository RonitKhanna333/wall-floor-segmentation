"""Choose the engine's settings on VALIDATION photos: input size, mirrored copy, several sizes, edge refinement.
python tune.py MODEL OUT.json [limit]"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np
from engine import Engine, guided, islands
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src")); from metrics import image_stats, summary
D = Path.home() / "nirwana-data"; e = Engine(sys.argv[1]); R = [r["name"] for r in json.load(open(D / "index.json")) if r["split"] == "val"][:int(sys.argv[3]) if len(sys.argv) > 3 else None]
S = {"256": ((256, 0),), "320": ((320, 0),), "384": ((384, 0),), "384m": ((384, 1),), "448": ((448, 0),), "512": ((512, 0),), "512m": ((512, 1),), "320+448m": ((320, 1), (448, 1)), "320+448+576m": ((320, 1), (448, 1), (576, 1)), "256+384+512m": ((256, 1), (384, 1), (512, 1))}; O = {}
P = [(cv2.imread(str(D / "val" / f"{n}.jpg"))[..., ::-1].copy(), cv2.imread(str(D / "val" / f"{n}.png"), 0)) for n in R]
for k, v in S.items():
    A = {"plain": [], "islands": [], "edges r2": [], "edges r4": []}; t = time.time()
    for im, y in P:
        p = e.scores(im, v); g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255; c = p.argmax(2).astype(np.uint8); A["plain"].append(image_stats(c, y)); A["islands"].append(image_stats(islands(c.copy()), y))
        for r in (2, 4): A[f"edges r{r}"].append(image_stats(guided(p, g, r).argmax(2), y))
    for q, L in A.items(): O[f"{k} {q}"] = {a: round(float(b), 4) for a, b in summary(np.stack(L)).items()}; print(k, q, O[f"{k} {q}"], flush=True)
json.dump(O, open(sys.argv[2], "w"), indent=1); print("TUNE_OK", max(O, key=lambda k: O[k]["miou"]))
