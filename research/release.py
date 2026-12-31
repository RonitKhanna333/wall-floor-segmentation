"""Copy the trained weights to ../weights/release, export ONNX, and prove that ONNX gives the same masks.
python release.py MAIN.pt SMALL.pt ROOMS.pt [OUT]"""
import shutil, sys
from pathlib import Path
import numpy as np, torch
from engine import Engine, read
from net import load
P = Path(__file__).resolve().parent.parent; out = Path(sys.argv[4]) if len(sys.argv) > 4 else P / "weights/release"; out.mkdir(parents=True, exist_ok=True)
for a, n in zip(sys.argv[1:4], ("main", "small", "rooms")): shutil.copy(a, out / f"{n}.pt")
photos = sorted((P / "samples").glob("*.jpg"))
for n in ("small",):
    net = load(out / f"{n}.pt"); x = torch.zeros(1, 3, 288, 384)
    torch.onnx.export(net, (x,), str(out / f"{n}.onnx"), input_names=["photo"], output_names=["scores"], dynamic_axes={"photo": {2: "h", 3: "w"}, "scores": {2: "h", 3: "w"}}, opset_version=17, dynamo=False)
    a, b = Engine(out / f"{n}.pt", device="cpu"), Engine(out / f"{n}.onnx"); W = []
    for p in photos: im = read(p); W.append(np.mean(a(im).label == b(im).label))
    print(n, "onnx agrees with pytorch on", f"{100 * min(W):.3f}% of pixels in the worst of {len(W)} photos"); assert min(W) > .999
for f in sorted(out.iterdir()): print(f.name, round(f.stat().st_size / 1e6, 1), "MB")
print("RELEASE_OK")
