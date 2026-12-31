"""Camera tilt from straight lines, and the ray-elevation map built from it.
Axes: x right, y down, z forward, so 'up' for a level camera is (0,-1,0)."""
import cv2
import numpy as np

LEVEL = np.array([0.0, -1.0, 0.0])
FOCAL = 0.8  # assumed focal length / longest side (about 64 degrees). ADE20K has no camera data.


def intrinsics(h, w):
    return FOCAL * max(h, w), w / 2.0, h / 2.0


def estimate_up(rgb, tol_deg=2.0, max_lines=80):
    """Return (unit up vector, number of supporting lines). Falls back to (LEVEL, 0).

    A 3D vertical edge and the camera centre span a plane with normal n = ray(a) x ray(b).
    'up' lies in that plane, so n.u = 0. Two edges give a candidate u = n1 x n2; we keep the
    candidate that the greatest length of edges agrees with, then refine by least squares."""
    h, w = rgb.shape[:2]
    s = 640.0 / max(h, w)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    h, w = g.shape
    f, cx, cy = intrinsics(h, w)
    seg = cv2.createLineSegmentDetector().detect(g)[0]
    if seg is None:
        return LEVEL.copy(), 0
    seg = seg.reshape(-1, 4).astype(np.float64)
    d = seg[:, 2:] - seg[:, :2]
    length = np.hypot(d[:, 0], d[:, 1])
    keep = (length > 25) & (np.abs(d[:, 0]) < np.tan(np.radians(35)) * np.abs(d[:, 1]))
    seg, length = seg[keep], length[keep]
    if len(seg) < 4:
        return LEVEL.copy(), 0
    o = np.argsort(-length)[:max_lines]
    seg, length = seg[o], length[o]
    a = np.c_[(seg[:, 0] - cx) / f, (seg[:, 1] - cy) / f, np.ones(len(seg))]
    b = np.c_[(seg[:, 2] - cx) / f, (seg[:, 3] - cy) / f, np.ones(len(seg))]
    n = np.cross(a, b)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    i, j = np.triu_indices(len(n), 1)
    c = np.cross(n[i], n[j])
    size = np.linalg.norm(c, axis=1)
    c = c[size > 1e-3] / size[size > 1e-3, None]
    c = np.vstack([c * np.where(c[:, 1:2] > 0, -1, 1), LEVEL])
    roll = np.degrees(np.arctan2(c[:, 0], -c[:, 1]))
    pitch = np.degrees(np.arcsin(np.clip(c[:, 2], -1, 1)))
    c = c[(np.abs(roll) < 25) & (np.abs(pitch) < 40)]
    tol = np.sin(np.radians(tol_deg))
    u = c[np.argmax((np.abs(c @ n.T) < tol) @ length)]
    for _ in range(3):  # refine; a weak pull to level keeps badly conditioned cases sane
        ok = np.abs(n @ u) < tol
        if ok.sum() < 4:
            return LEVEL.copy(), 0
        A = (n[ok] * length[ok, None]).T @ n[ok]
        mu = 0.003 * length[ok].sum()
        u = np.linalg.solve(A + mu * np.eye(3), mu * LEVEL)
        u /= np.linalg.norm(u)
    return u, int(ok.sum())


def calibrate(u, pitch=0.25):
    """Keep the roll, shrink the pitch. Chosen on validation photos (setup/pitch_test.py): roll is accurate
    (median error 0.8 deg on photos we rotated), but full pitch is so noisy that it is worse than none."""
    r, p = np.arctan2(u[0], -u[1]), pitch * np.arcsin(np.clip(u[2], -1, 1))
    return np.array([np.sin(r) * np.cos(p), -np.cos(r) * np.cos(p), np.sin(p)])


def elevation_map(h, w, u):
    """sin(theta) = r.u/|r| per pixel: positive above the horizon, negative below it."""
    f, cx, cy = intrinsics(h, w)
    x = (np.arange(w) + 0.5 - cx) / f
    y = (np.arange(h) + 0.5 - cy)[:, None] / f
    return ((x * u[0] + y * u[1] + u[2]) / np.sqrt(x * x + y * y + 1)).astype(np.float32)

