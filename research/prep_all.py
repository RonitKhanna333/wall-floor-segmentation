"""All of ADE20K's TRAINING photos (indoor and outdoor) with all 150 labels, longest side 512.
Our validation photos are left out here, and ADE20K's own validation set (our test set) is never read.
python prep_all.py RAW OUT INDEX(json of the 3-class data) CATEGORIES(json)"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np

def one(j):
    ip, lp, o, n = j; cv2.setNumThreads(1); im, lb = cv2.imread(ip), cv2.imread(lp, 0); h, w = lb.shape; s = min(1, 512 / max(h, w)); q = (round(w * s), round(h * s))
    cv2.imwrite(f"{o}/{n}.jpg", cv2.resize(im, q, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90]); cv2.imwrite(f"{o}/{n}.png", cv2.resize(lb, q, interpolation=cv2.INTER_NEAREST))
    c = np.bincount(lb.ravel(), minlength=151) / max((lb > 0).sum(), 1); return round(float(c[1]), 3), round(float(c[4]), 3)

if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2]); (out / "ade").mkdir(parents=True, exist_ok=True)
    val = {r["name"] for r in json.load(open(sys.argv[3])) if r["split"] == "val"}; ind = set(json.load(open(sys.argv[4])))
    sc = dict(l.split()[:2] for l in open(raw / "sceneCategories.txt") if l.strip()); ns = [n for n in sorted(sc) if "_train_" in n and n not in val]
    J = [(str(raw / f"images/training/{n}.jpg"), str(raw / f"annotations/training/{n}.png"), str(out / "ade"), n) for n in ns]
    with ProcessPoolExecutor(8) as ex: S = list(ex.map(one, J, chunksize=32))
    json.dump([dict(name=n, scene=sc[n], indoor=sc[n] in ind, wall=a, floor=b) for n, (a, b) in zip(ns, S)], open(out / "ade.json", "w"))
    print("photos", len(ns), "indoor", sum(sc[n] in ind for n in ns), "left out for validation", len(val), "PREP_ALL_OK")
