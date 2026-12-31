"""Score trained models on test and tilt, compare them on the same images, time them, show the worst cases.
python src/evaluate.py DATA RUNS OUT   (RUNS/<name>/best.pt for each model)"""
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent))
from data import MEAN, STD, Rooms
from metrics import paired_ci, summary
from predict import load_model, overlay
from train import evaluate, predict


def bench(net, long, fp16, n=40):
    dev = next(net.parameters()).device.type; x = torch.randn(1, 3 if net.geom == "none" else 4, long * 3 // 4 // 32 * 32, long, device=dev); t = []
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(), torch.autocast(dev, enabled=fp16):
        for i in range(n + 10):
            if dev == "cuda": torch.cuda.synchronize()
            a = time.perf_counter(); net(x)
            if dev == "cuda": torch.cuda.synchronize()
            t.append(1000 * (time.perf_counter() - a))
    r = dict(device=dev, long=long, fp16=fp16, ms_median=float(np.median(t[10:])), ms_p95=float(np.percentile(t[10:], 95)))
    if dev == "cuda": r["peak_MB"] = torch.cuda.max_memory_allocated() / 2**20
    return r


def horizon_check(data):
    """Is the horizon rule true on real labels with our estimated tilt, and is it truer than assuming a level camera?"""
    from geometry import LEVEL, elevation_map
    out = {}
    for s in ("val", "tilt"):
        v = np.zeros(3); ds = Rooms(data, s, "elev")
        for r in ds.rows:
            f = cv2.imread(str(ds.root / s / f"{r['name']}.png"), 0) == 2
            v += [f.sum(), (f & (elevation_map(*f.shape, np.array(r["up"])) > .052)).sum(), (f & (elevation_map(*f.shape, LEVEL) > .052)).sum()]
        out[s] = dict(floor_above_horizon_estimated=v[1] / v[0], floor_above_horizon_level=v[2] / v[0])
    return out


def main(data, runs, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); S, R = {}, dict(horizon=horizon_check(data)); dev = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(Path(runs).glob("*/best.pt"))
    for p in paths:
        n = p.parent.name; net = load_model(p, dev); R[n] = dict(params_M=sum(q.numel() for q in net.parameters()) / 1e6)
        for s in ("test", "tilt"): S[n, s] = evaluate(net, Rooms(data, s, net.geom), dev); np.save(out / f"{n}_{s}.npy", S[n, s]); R[n][s] = {k: float(v) for k, v in summary(S[n, s]).items()}
        R[n]["speed"] = [bench(net, l, f) for l in (384, 256) for f in ((False, True) if dev == "cuda" else (False,))]; print(n, json.dumps(R[n]), flush=True)
    names = [p.parent.name for p in paths]
    R["ci95_miou_gain"] = {f"{b} - {a} ({s})": [float(v) for v in paired_ci(S[a, s], S[b, s])] for s in ("test", "tilt") for a, b in zip(names, names[1:])}
    json.dump(R, open(out / "results.json", "w"), indent=1); print(json.dumps(R["ci95_miou_gain"], indent=1), json.dumps(R["horizon"], indent=1))
    # Worst cases of the scratch model with the best VALIDATION score, among images that really contain both classes.
    best = max((p for p in paths if not p.parent.name.startswith("F")), key=lambda p: torch.load(p, map_location="cpu", weights_only=True)["val"]["miou"])
    net = load_model(best, dev); ds = Rooms(data, "test", net.geom); s = S[best.parent.name, "test"]; iou = (s[:, :, 0] / np.maximum(s[:, :, 1], 1)).mean(1)
    iou[(s[:, :, 5] == 0).any(1)] = 9; rows = []
    for i in np.argsort(iou)[:12]:
        x, y, _ = ds[int(i)]; c = predict(net, x, dev).argmax(0).cpu().numpy(); y = y.numpy(); im = ((x[:3].numpy().transpose(1, 2, 0) * STD + MEAN) * 255).clip(0, 255).astype(np.uint8)
        rows.append(cv2.resize(np.hstack([im, overlay(im, y == 1, y == 2), overlay(im, c == 1, c == 2)]), (900, 225)))
    cv2.imwrite(str(out / "worst_cases.jpg"), np.vstack(rows)[..., ::-1]); print("best scratch model:", best.parent.name); print("EVAL_OK")


if __name__ == "__main__":
    main(*sys.argv[1:4])
