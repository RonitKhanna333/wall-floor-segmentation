"""Checks with known answers, run before spending hours on training."""
import sys
from pathlib import Path
import numpy as np
import cv2
import torch
sys.path.insert(0, str(Path(__file__).parent))
from geometry import LEVEL, calibrate, elevation_map, estimate_up, intrinsics
from data import SIDE, warp
from metrics import image_stats, summary
from model import build
from train import loss_fn


def synth(pitch, roll, h=480, w=640):
    """Draw vertical 3D edges as seen by a camera with a known tilt."""
    a, b = np.radians([pitch, roll])
    u = np.array([np.sin(b) * np.cos(a), -np.cos(b) * np.cos(a), np.sin(a)]); f, cx, cy = intrinsics(h, w)
    im = np.full((h, w, 3), 200, np.uint8)
    for x in np.linspace(-1.2, 1.2, 9):
        q = [np.array([x, 0, 3.]) + t * u for t in (-.8, .8)]
        p = [(int(f * v[0] / v[2] + cx), int(f * v[1] / v[2] + cy)) for v in q]; cv2.line(im, *p, (30, 30, 30), 3, cv2.LINE_AA)
    return im, u


for pitch, roll in [(0, 0), (-15, 0), (12, 0), (0, 10), (-15, -8), (10, 12)]:
    im, u = synth(pitch, roll); v, n = estimate_up(im); err = np.degrees(np.arccos(np.clip(u @ v, -1, 1)))
    print(f"pitch {pitch:4d} roll {roll:4d}: error {err:.2f} deg, {n} lines"); assert n and err < 3
_, u = synth(-20, 9); c = calibrate(u); assert abs(np.degrees(np.arctan2(c[0], -c[1])) - 9) < 1e-6 and abs(np.degrees(np.arcsin(c[2])) + 5) < 1e-6
e = elevation_map(480, 640, LEVEL); assert (e[:239] > 0).all() and (e[241:] < 0).all()
# Any point on a level floor must land below the horizon, for any tilt.
im, u = synth(-15, 8); f, cx, cy = intrinsics(480, 640); e = elevation_map(480, 640, u); rng = np.random.default_rng(0)
X = rng.uniform([-4, -4, 1], [4, 4, 9], (4000, 3)); X -= ((X @ u + 1.5)[:, None]) * u; X = X[X[:, 2] > .2]
px, py = (f * X[:, 0] / X[:, 2] + cx).astype(int), (f * X[:, 1] / X[:, 2] + cy).astype(int); ok = (px >= 0) & (px < 640) & (py >= 0) & (py < 480)
assert ok.sum() > 50 and (e[py[ok], px[ok]] < .01).all(); print("horizon rule holds for", ok.sum(), "points")
g = np.zeros((60, 80), np.uint8); g[:30] = 1; g[40:] = 2; s = summary(image_stats(g, g)[None]); assert min(s.values()) > .999
p = g.copy(); p[:15] = 0; s = summary(image_stats(p, g)[None]); assert abs(s["wall_iou"] - .5) < 1e-6; print("metrics ok")
for arch, geom in (("unet", "none"), ("unet", "elev"), ("slim", "elev")):
    net = build(arch, geom); x = torch.randn(2, 3 + (geom != "none"), 96, 128); y = torch.randint(0, 3, (2, 96, 128)); y[0, :9] = 255
    z = net(x); assert z.shape == (2, 3, 96, 128); l = loss_fn(z, y, torch.randn(2, 96, 128), .5); l.backward()
    assert torch.isfinite(l) and all(q.grad is not None for q in net.parameters())
# The GPU crop must match OpenCV's warp, and its elevation must match the elevation map.
rng = np.random.default_rng(0); h, w, S = 288, 384, 160
im = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), np.uint8), (0, 0), 4).astype(np.float32); lab = np.zeros((h, w), np.uint8); lab[:, 200:] = 1; lab[170:] = 2; _, u = synth(-10, 7)
P = np.zeros((4, SIDE, SIDE), np.float32); P[:3, :h, :w] = im.transpose(2, 0, 1); P[3, :h, :w] = lab; P = torch.from_numpy(P)[None]; T = lambda v: torch.tensor([v], dtype=torch.float32)
for flip, s, deg in ((False, 1., 0.), (False, 1.3, 11.), (True, .9, -9.)):
    z, y, el, _ = warp(P[:, :3], P[:, 3:], T([h, w]), T(u), torch.tensor([flip]), T(s), T(deg), T([190., 140.]), S)
    k = lambda a: a[:, ::-1].copy() if flip else a.copy(); M = cv2.getRotationMatrix2D((189.5, 139.5), deg, s); M[:, 2] += S / 2 - .5 - np.array([189.5, 139.5])
    q = cv2.warpAffine(k(im), M, (S, S)); ql = cv2.warpAffine(k(lab), M, (S, S), flags=cv2.INTER_NEAREST); qe = cv2.warpAffine(k(elevation_map(h, w, u)), M, (S, S))
    d = [np.abs(z[0].permute(1, 2, 0).numpy() - q).max(), (y[0].numpy() != ql).mean(), np.abs(el[0].numpy() - qe).max()]; print("warp vs OpenCV: colour %.3f label %.4f elevation %.5f" % tuple(d)); assert d[0] < 3 and d[1] < .02 and d[2] < .002
print("SELFTEST_OK")
