"""Failure cases: photo | human label | our mask, lowest mean IoU among photos holding at least 5% wall and 5% floor.
python worst.py MODEL SPLIT OUT.jpg [N] [ordinary]   (ordinary = household and office rooms only)"""
import json, sys
from pathlib import Path
import cv2, numpy as np
from engine import Engine
D = Path.home() / "nirwana-data"; e = Engine(sys.argv[1]); sp = sys.argv[2]; N = int(sys.argv[4]) if len(sys.argv) > 4 else 8; L = []
SKIP = {"ADE_val_00001744"}  # paintings of nudes, not suitable for this page
ORD = eval(next(l for l in open(Path(__file__).parent / "final.py") if l.startswith("ORD =")).split("=", 1)[1]); sc = dict(l.split()[:2] for l in open(D / "sceneCategories.txt"))
def tint(im, c):
    o = im.copy()
    for k, q in ((1, (66, 135, 245)), (2, (245, 150, 40))): o[c == k] = (.45 * o[c == k] + .55 * np.array(q)).astype(np.uint8)
    o[c == 255] //= 3; return o
for r in json.load(open(D / "index.json")):
    if r["split"] != sp or r["name"] in SKIP or ("ordinary" in sys.argv and sc.get(r["name"]) not in ORD): continue
    y = cv2.imread(str(D / sp / f"{r['name']}.png"), 0); im = cv2.imread(str(D / sp / f"{r['name']}.jpg"))[..., ::-1].copy()
    if min((y == 1).mean(), (y == 2).mean()) < .05: continue
    c = e(im).label; v = y != 255; L.append((np.mean([((c == k) & (y == k)).sum() / (((c == k) | (y == k)) & v).sum() for k in (1, 2)]), r["name"], im, y, c)); L = sorted(L, key=lambda t: t[0])[:N]
cell = lambda a: cv2.copyMakeBorder(a, 0, 260 - a.shape[0], 0, 340 - a.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
def fit(a): k = min(330 / a.shape[1], 250 / a.shape[0]); return cell(cv2.resize(a, (int(a.shape[1] * k), int(a.shape[0] * k)), interpolation=cv2.INTER_AREA))
R = [np.hstack([fit(im), fit(tint(im, y)), fit(tint(im, c))]) for _, _, im, y, c in L]; R = [np.hstack(R[i:i + 2]) for i in range(0, len(R) // 2 * 2, 2)]
cv2.imwrite(sys.argv[3], np.vstack(R)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85]); print([(n, round(float(s), 3)) for s, n, *_ in L]); print("WORST_OK")
