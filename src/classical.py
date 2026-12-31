"""Model A: no neural network. SLIC superpixels -> hand-made features -> random forest.
Model A0: position prior, i.e. always answer with the most common class at each place."""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import cv2
import numpy as np
from skimage.segmentation import slic
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, str(Path(__file__).parent))
from geometry import calibrate, elevation_map
from metrics import image_stats, summary


def load(root, r):
    p = Path(root) / r["split"] / r["name"]
    return cv2.imread(f"{p}.jpg")[..., ::-1].copy(), cv2.imread(f"{p}.png", cv2.IMREAD_GRAYSCALE)


def features(rgb, up, n=250):
    h, w = rgb.shape[:2]; lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32); g = lab[..., 0]
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    yy, xx = np.mgrid[:h, :w].astype(np.float32); el = elevation_map(h, w, calibrate(up))
    sp = slic(rgb, n, compactness=12, start_label=0, channel_axis=2); k = sp.max() + 1; s = sp.ravel(); c = np.maximum(np.bincount(s, minlength=k), 1)
    mean = lambda v: np.bincount(s, v.ravel(), k) / c
    chans = [*lab.transpose(2, 0, 1), np.abs(gx), np.abs(gy), el, yy / h, np.abs(xx / w - .5), lab[..., 0] ** 2, lab[..., 1] ** 2, lab[..., 2] ** 2]
    F = np.stack([mean(v) for v in chans], 1)
    F[:, 8:] = np.sqrt(np.maximum(F[:, 8:] - F[:, :3] ** 2, 0))  # standard deviations
    rel = F[:, :3] - np.average(F[:, :3], 0, c)                  # colour relative to the whole photo
    return sp, np.c_[F, rel, c / (h * w)].astype(np.float32)


def train_part(root, r):
    cv2.setNumThreads(1); rgb, lab = load(root, r); sp, F = features(rgb, r["up"]); k = len(F)
    H = np.stack([np.bincount(sp[lab == c], minlength=k) for c in (0, 1, 2)], 1); ok = H.sum(1) > 0
    return F[ok], H[ok].argmax(1), H[ok].sum(1), cv2.resize(np.eye(3, dtype=np.float32)[np.where(lab == 255, 0, lab)], (64, 64))


def test_part(rf, prior, root, r):
    cv2.setNumThreads(1); rgb, lab = load(root, r); t = time.perf_counter(); sp, F = features(rgb, r["up"])
    p = rf.predict_proba(F).argmax(1)[sp]; t = time.perf_counter() - t
    return image_stats(p, lab), image_stats(cv2.resize(prior, lab.shape[::-1]).argmax(2), lab), t


def main(root, out, ntrain=1500, workers=4):
    import joblib
    rows = json.load(open(Path(root) / "index.json")); get = lambda s: [r for r in rows if r["split"] == s]
    tr = get("train"); tr = [tr[i] for i in np.random.default_rng(0).permutation(len(tr))[:ntrain]]
    Path(out).mkdir(parents=True, exist_ok=True); res = {}
    with ProcessPoolExecutor(workers) as ex:
        X, y, wt, pr = zip(*ex.map(partial(train_part, root), tr, chunksize=16))
        rf = RandomForestClassifier(150, min_samples_leaf=8, max_features=5, n_jobs=workers, random_state=0)
        rf.fit(np.concatenate(X), np.concatenate(y), np.concatenate(wt)); rf.n_jobs = 1; prior = np.mean(pr, 0)
        joblib.dump(rf, Path(out) / "rf.joblib", compress=3)
        for s in ("test", "tilt"):
            a, b, t = zip(*ex.map(partial(test_part, rf, prior, root), get(s), chunksize=16))
            for n, v in (("A_forest", a), ("A0_prior", b)):
                np.save(Path(out) / f"{n}_{s}.npy", np.stack(v)); res[f"{n}_{s}"] = {k: float(x) for k, x in summary(np.stack(v)).items()}
            res[f"A_forest_{s}"]["ms"] = 1000 * float(np.median(t))
    json.dump(res, open(Path(out) / "classical.json", "w"), indent=1); print(json.dumps(res, indent=1)); print("CLASSICAL_OK")


if __name__ == "__main__":
    main(*sys.argv[1:3])
