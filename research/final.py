"""The one final scoring on the test photos and the tilted test photos. Run once, after every choice was made on validation.
python final.py OUT main=PATH small=PATH ... --mode main:384m   (settings chosen by tune.py; every model is also scored with one plain pass: main at 512 px, equations-only at 256 px, all others at 384 px)"""
import json, sys
from pathlib import Path
import cv2, numpy as np
import engine as E
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src")); from metrics import image_stats, paired_ci, summary
D = Path.home() / "nirwana-data"; P = Path(__file__).resolve().parent.parent; W = P / "weights"; out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
M = dict(a.split("=") for a in sys.argv[2:] if "=" in a and not a.startswith("--")); M |= dict(old_unet=W / "B_unet/best.pt", old_slim=W / "G_slim/best.pt", old_imagenet=W / "F_imagenet_encoder/best.pt"); best = json.loads(Path(out / "chosen.json").read_text()) if (out / "chosen.json").exists() else {}  # {"main": {"passes": [[448, true]], "refine": 0, "islands": true}}
ORD = ("bedroom", "living_room", "kitchen", "dining_room", "bathroom", "office", "home_office", "hotel_room", "corridor", "childs_room", "attic", "basement", "conference_room", "classroom", "dorm_room", "waiting_room", "nursery", "closet")
idx = json.load(open(D / "index.json")); sc = dict(l.split()[:2] for l in open(D / "sceneCategories.txt")) if (D / "sceneCategories.txt").exists() else {}
R = {}; S = {}; DRY = "--dry" in sys.argv  # --dry: 12 validation photos, to test this script without touching the test set
def engine(name, path):
    """The equations-only network has 7 room classes and normals; fold them into other / wall / floor."""
    if name.startswith("old_"):  # our first models, scored here with the same mirrored edges as the new ones
        from predict import load_model; import torch; n = load_model(path); d = next(n.parameters()).device; e = object.__new__(E.Engine)
        if n.geom != "none":  # needs its tilt channel: use its own whole pipeline as first submitted, only with mirrored edges
            import predict, types, torch.nn.functional as TF
            predict.F = types.SimpleNamespace(pad=lambda x, p, mode: TF.pad(x, p, mode="reflect"), interpolate=TF.interpolate)
            e.scores = lambda im, passes: (lambda r: np.stack([~(r["wall"] | r["floor"]), r["wall"], r["floor"]], 2).astype(np.float32))(predict.segment(n, im, passes[0][0])); return e
        def run(x):
            with torch.inference_mode(), torch.autocast(d.type, enabled=d.type == "cuda"): return n(torch.from_numpy(x).to(d)).float().cpu().numpy()
        e.run = run; return e
    if name != "rooms": return E.Engine(path)
    import torch; from net import Net
    n = Net(11, helpers=0); n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(path, map_location="cpu").items()}); d = "cuda" if torch.cuda.is_available() else "cpu"; n = n.to(d).eval(); e = object.__new__(E.Engine)
    def run(x):
        with torch.inference_mode(): z = n(torch.from_numpy(x).to(d))[:, :7].float().softmax(1).cpu().numpy()
        return np.log(np.stack([z[:, [0, 3, 4, 5, 6]].sum(1), z[:, 1], z[:, 2]], 1).clip(1e-6))
    e.run = run; return e
def put(name, split, A, names):
    S[name, split] = A; np.save(out / f"{name}_{split}.npy", A); r = {k: float(v) for k, v in summary(A).items()}
    if sc: k = np.array([sc[n] in ORD for n in names]); r["ordinary_rooms"] = dict(photos=int(k.sum()), miou=float(summary(A[k])["miou"]))
    R.setdefault(name, {})[split] = r; print(name, split, json.dumps(r), flush=True)
for split in ("val",) if DRY else ("test", "tilt"):
    names = [r["name"] for r in idx if r["split"] == split][:12 if DRY else None]; Q = [(cv2.imread(str(D / split / f"{n}.jpg"))[..., ::-1].copy(), cv2.imread(str(D / split / f"{n}.png"), 0)) for n in names]
    for m, path in M.items():
        e = engine(m, path); put(m, split, np.stack([image_stats(e.scores(im, (({"rooms": 256, "main": 512}.get(m, 384), False),)).argmax(2), y) for im, y in Q]), names)
        if m in best:
            b = best[m]; A = []
            for im, y in Q:
                p = e.scores(im, [tuple(v) for v in b["passes"]])
                if b.get("refine"): p = E.guided(p, cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255, b["refine"])
                c = p.argmax(2).astype(np.uint8); A.append(image_stats(E.islands(c) if b.get("islands") else c, y))
            put(m + "_best", split, np.stack(A), names)
    if DRY: continue
    for old, f in (("classical", "results/A_forest"),): put(old, split, np.load(P / f"{f}_{split}.npy"), names)
ref = [n for n in ("old_slim", "old_imagenet", "small", "s_random") if n in R]; R["ci95"] = {}
for s in () if DRY else ("test", "tilt"):
    for a in ref:
        for b in R:
            if b in ("ci95", a) or b not in ("main", "main_best", "small", "s_rooms", "s_imagenet"): continue
            d = summary(S[b, s])["miou"] - summary(S[a, s])["miou"]; R["ci95"][f"{b} - {a} ({s})"] = [float(d), *map(float, paired_ci(S[a, s], S[b, s]))]
json.dump(R, open(out / "final.json", "w"), indent=1); print(json.dumps(R["ci95"], indent=1)); print("FINAL_OK")
