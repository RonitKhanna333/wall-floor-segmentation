"""ADE20K -> indoor images with labels 0 other, 1 wall, 2 floor, 255 unlabelled (ignored).
Indoor categories are chosen from TRAINING labels only, then applied to the test images by scene
name, so no test image is picked by looking at its own mask.
Splits: train, val (10% of ADE train, used to choose models), test (ADE val), tilt (test, rotated)."""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from geometry import estimate_up

LONG = 384
LUT = np.zeros(256, np.uint8); LUT[0], LUT[1], LUT[4] = 255, 1, 2
if "ceiling" in sys.argv: LUT[6] = 3  # optional fourth class; scoring still uses wall and floor only


def shares(p):
    c = np.bincount(cv2.imread(p, cv2.IMREAD_GRAYSCALE).ravel(), minlength=151)
    t = max(c[1:].sum(), 1)
    return (c[1] + c[4] + c[6]) / t, c[3] / t


def save(rgb, lab, out, split, name):
    u, k = estimate_up(rgb)
    h, w = lab.shape
    s = LONG / max(h, w); size = (round(w * s), round(h * s))
    im = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    lb = cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(f"{out}/{split}/{name}.jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(f"{out}/{split}/{name}.png", lb)
    return dict(split=split, name=name, up=u.tolist(), lines=k)


def rotate(rgb, lab, deg):
    """Rotate, then crop the largest centred box of the same shape without empty corners."""
    h, w = lab.shape
    c, s = abs(np.cos(np.radians(deg))), abs(np.sin(np.radians(deg)))
    k = min(w / (w * c + h * s), h / (w * s + h * c))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)
    r = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR)
    l = cv2.warpAffine(lab, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=255)
    H, W = int(h * k) - 2, int(w * k) - 2; y, x = (h - H) // 2, (w - W) // 2
    return r[y:y + H, x:x + W].copy(), l[y:y + H, x:x + W].copy()


def one(job):
    ip, lp, out, split, name, deg = job
    cv2.setNumThreads(1)
    rgb = cv2.imread(ip)[..., ::-1].copy(); lab = LUT[cv2.imread(lp, cv2.IMREAD_GRAYSCALE)]
    rows = [save(rgb, lab, out, split, name)]
    if split == "test":
        rows.append(dict(save(*rotate(rgb, lab, deg), out, "tilt", name), deg=deg))
    return rows


def main(raw, out, workers=6):
    raw, out = Path(raw), Path(out)
    for s in ("train", "val", "test", "tilt"): (out / s).mkdir(parents=True, exist_ok=True)
    scene = dict(l.split()[:2] for l in open(raw / "sceneCategories.txt") if l.strip())
    P = lambda n: (str(raw / "images" / d(n) / f"{n}.jpg"), str(raw / "annotations" / d(n) / f"{n}.png"))
    d = lambda n: "training" if "_train_" in n else "validation"
    names = sorted(scene); tr = [n for n in names if d(n) == "training"]
    rng = np.random.default_rng(0)
    with ProcessPoolExecutor(workers) as ex:
        by = defaultdict(list)
        for n, v in zip(tr, ex.map(shares, [P(n)[1] for n in tr], chunksize=64)): by[scene[n]].append(v)
        indoor = {c for c, v in by.items() if len(v) >= 5 and np.mean(v, 0)[0] > .25 and np.mean(v, 0)[1] < .02}
        keep = [n for n in names if scene[n] in indoor]
        t = [n for n in keep if d(n) == "training"]; val = set(rng.permutation(t)[:len(t) // 10])
        jobs = [(*P(n), str(out), "test" if d(n) == "validation" else "val" if n in val else "train", n,
                 float(rng.choice([-1, 1]) * rng.uniform(8, 18))) for n in keep]
        rows = [r for rs in ex.map(one, jobs, chunksize=16) for r in rs]
    json.dump(rows, open(out / "index.json", "w"))
    json.dump({c: len(by[c]) for c in sorted(indoor)}, open(out / "indoor_categories.json", "w"), indent=0)
    for s in ("train", "val", "test", "tilt"):
        r = [x for x in rows if x["split"] == s]
        print(s, len(r), "tilt found in", round(np.mean([x["lines"] > 0 for x in r]), 3))
    print("indoor categories", len(indoor)); print("PREP_OK")


if __name__ == "__main__":
    main(*sys.argv[1:3])
