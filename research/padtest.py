"""Validation: three ways to reach a size the network accepts (multiples of 32). python padtest.py MODEL"""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from engine import Engine, MU, SD
from metrics import image_stats, summary, paired_ci
D = Path.home() / "nirwana-data"; e = Engine(sys.argv[1]); R = [r["name"] for r in json.load(open(D / "index.json")) if r["split"] == "val"]
def go(im, side, how):
    H, W = im.shape[:2]; k = side / max(H, W); h, w = max(8, round(H * k)), max(8, round(W * k))
    if how == "snap": h, w = (max(32, round(v / 32) * 32) for v in (H * k, W * k))
    x = (cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR) - MU) / SD
    b, r = -h % 32, -w % 32
    if how == "reflect": x = cv2.copyMakeBorder(x, 0, b, 0, r, cv2.BORDER_REFLECT_101)
    if how == "replicate": x = cv2.copyMakeBorder(x, 0, b, 0, r, cv2.BORDER_REPLICATE)
    z = e.run(x.transpose(2, 0, 1)[None].astype(np.float32))[0][:, :h, :w]; z = np.exp(z - z.max(0)); return cv2.resize((z / z.sum(0)).transpose(1, 2, 0), (W, H)).argmax(2), bool(b or r)
A = {}; padded = {}
for n in R:
    im = cv2.imread(str(D / "val" / f"{n}.jpg"))[..., ::-1].copy(); y = cv2.imread(str(D / "val" / f"{n}.png"), 0)
    for s in (384, 448, 512):
        for how in ("replicate", "reflect", "snap"):
            c, q = go(im, s, how); A.setdefault((s, how), []).append(image_stats(c, y))
            if how == "replicate": padded.setdefault(s, []).append(q)
A = {k: np.stack(v) for k, v in A.items()}
for (s, how), v in A.items():
    p = np.array(padded[s]); print(s, how, {k: round(float(q), 4) for k, q in summary(v).items()}, f"| {p.sum()} photos that need padding: {summary(v[p])['miou']:.4f}", flush=True)
for s in (384, 448, 512): print(s, "snap - replicate, 95%:", paired_ci(A[s, "replicate"], A[s, "snap"]))
