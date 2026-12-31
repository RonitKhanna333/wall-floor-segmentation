"""Writes photos and the Python engine's labels, then lets parity.mjs compare. python parity.py ORT.mjs"""
import glob, json, os, subprocess, sys, tempfile
P = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, P + "/research")
import numpy as np
from engine import Engine, read
W = P + "/weights/release"; E = {"fast": Engine(W + "/small.onnx"), "best": Engine(W + "/main.onnx")}
with tempfile.TemporaryDirectory() as d:
    L = []
    for p in sorted(glob.glob(P + "/samples/*.jpg")):
        im = read(p); n = os.path.basename(p)[:-4]; h, w = im.shape[:2]; r = dict(name=n, W=w, H=h)
        np.dstack([im, np.full((h, w), 255, np.uint8)]).tofile(f"{d}/{n}.rgba")
        for m, e in E.items(): q = e(im, m); q.label.astype(np.uint8).tofile(f"{d}/{n}.{m}"); r[m] = q.confidence
        L.append(r)
    json.dump(L, open(d + "/list.json", "w")); subprocess.run(["node", os.path.dirname(os.path.abspath(__file__)) + "/parity.mjs", d, sys.argv[1], W], check=True)
