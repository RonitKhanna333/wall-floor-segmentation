"""Collects the finished site in one folder: page, runtime, models, samples, pictures. python make.py OUT ORT_DIST_FOLDER"""
import json, shutil, sys
from pathlib import Path
import cv2, numpy as np, torch
H = Path(__file__).resolve().parent; P = H.parent; sys.path.insert(0, str(P / "research")); O = Path(sys.argv[1]); D = Path(sys.argv[2])
from engine import MU, SD, read
from net import Net
from rooms import make
for d in ("ort", "models", "samples", "img"): (O / d).mkdir(parents=True, exist_ok=True)
for f in ("index.html", "style.css", "app.js", "core.js", "worker.js", "vercel.json"): shutil.copy(H / f, O / f)
for f in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"): shutil.copy(D / f, O / "ort" / f)
for m in ("small", "main"): shutil.copy(P / f"weights/release/{m}.onnx", O / f"models/{m}-v1.onnx")
S = ["livingb_3", "living_3", "hotelb_1", "classroom_4", "living_2", "corridor_1"]
C = {c["file"]: c for c in json.load(open(P / "samples/credits.json"))}
json.dump([dict(title=C[s + ".jpg"]["title"].removeprefix("File:").rsplit(".", 1)[0], page=C[s + ".jpg"]["page"], author=C[s + ".jpg"]["author"], licence=C[s + ".jpg"]["licence"]) for s in S], open(O / "samples/credits.json", "w"), ensure_ascii=False)
def cover(im, w, h):
    k = max(w / im.shape[1], h / im.shape[0]); a = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA); y, x = (a.shape[0] - h) // 2, (a.shape[1] - w) // 2; return a[y:y + h, x:x + w]
def out(p, im, q=82): cv2.imwrite(str(O / p), im[..., ::-1], [cv2.IMWRITE_WEBP_QUALITY, q])
for s in S: shutil.copy(P / f"samples/{s}.jpg", O / f"samples/{s}.jpg"); out(f"samples/{s}-s.webp", cover(read(P / f"samples/{s}.jpg"), 332, 250))
rooms = [[v[i] for v in make(4, 360, torch.Generator().manual_seed(k))[:2]] for k, i in ((0, 1), (6, 0), (4, 1), (9, 3))]; im, lab = zip(*rooms); pal = np.array([[90, 90, 94], [66, 135, 245], [245, 150, 40], [200, 215, 235], [120, 120, 125], [240, 210, 110], [120, 120, 125]], np.uint8)
grid = lambda L: np.vstack([np.hstack(L[:2]), np.hstack(L[2:])])
out("img/room.webp", grid([v.byte().permute(1, 2, 0).numpy() for v in im])); out("img/label.webp", grid([pal[v.numpy()] for v in lab]))
n = Net(11, helpers=0); n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(P / "weights/release/rooms.pt", map_location="cpu").items()}); n.eval(); L = []
for s in ("corridor_1", "corridor_2", "empty_3", "hotelb_0"):
    r = read(P / f"samples/{s}.jpg"); h, w = r.shape[:2]; k = 256 / max(h, w); x = cv2.resize(r, (round(w * k) // 32 * 32, round(h * k) // 32 * 32), interpolation=cv2.INTER_AREA)
    with torch.inference_mode(): c = n(torch.from_numpy(((x - MU) / SD).transpose(2, 0, 1)[None].astype(np.float32)))[0, :7].argmax(0).numpy()
    c = cv2.resize(c.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST); o = r.copy()
    for k, q in ((1, (66, 135, 245)), (2, (245, 150, 40))): o[c == k] = (.45 * o[c == k] + .55 * np.array(q)).astype(np.uint8)
    L.append(cover(o, 360, 360))
out("img/blind.webp", grid(L)); print("SITE_OK", sum(f.stat().st_size for f in O.rglob("*") if f.is_file()) // 10**6, "MB")
