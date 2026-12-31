"""Did an engine change alter the masks? Old engine file against the new one on the validation photos.
python same_masks.py OLD_ENGINE.py"""
import importlib.util as U, json, sys
from pathlib import Path
import cv2, numpy as np
P = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(P / "src")); import engine as new
from metrics import image_stats, summary
sp = U.spec_from_file_location("old_engine", sys.argv[1]); old = U.module_from_spec(sp); sys.modules["old_engine"] = old; sp.loader.exec_module(old)
D = Path.home() / "nirwana-data/val"; R = [r["name"] for r in json.load(open(D.parent / "index.json")) if r["split"] == "val"]; W = P / "weights/release"
E = {"old main.pt": old.Engine(W / "main.pt", "cuda"), "new main.pt": new.Engine(W / "main.pt", "cuda"), "new main.onnx": new.Engine(W / "main.onnx"), "old small.pt": old.Engine(W / "small.pt", "cuda"), "new small.pt": new.Engine(W / "small.pt", "cuda"), "new small.onnx": new.Engine(W / "small.onnx")}
A = {k: [] for k in E}; S = {k: [] for k in E}
for n in R:
    im = cv2.imread(str(D / f"{n}.jpg"))[..., ::-1].copy(); y = cv2.imread(str(D / f"{n}.png"), 0); L = {k: e(im, "best" if "main" in k else "fast").label for k, e in E.items()}
    for k, c in L.items(): S[k].append(image_stats(c, y)); A[k].append(np.mean(c == L["old " + k.split()[1].split(".")[0] + ".pt"]))
O = {k: dict(miou=round(float(summary(np.stack(S[k]))["miou"]), 4), wall_bf1=round(float(summary(np.stack(S[k]))["wall_bf1"]), 4), same_pixels=round(float(np.mean(A[k])), 5), worst_photo=round(float(min(A[k])), 4)) for k in E}
for k, v in O.items(): print(k, v)
json.dump(O, open(P / "results/final/same_masks.json", "w"), indent=1)
