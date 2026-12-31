"""Inference engine: any photo in, wall and floor masks at the photo's own size out. Runs on a graphics card, or on a plain
processor through ONNX Runtime or PyTorch.
    e = Engine("best.pt" or "model.onnx");  r = e("room.HEIC");  r.wall, r.floor, r.overlay(), r.ms, r.notes
Command line: python engine.py MODEL PHOTO_OR_FOLDER... -o OUT [--mode fast|balanced|best]"""
import io, sys, time
from dataclasses import dataclass, field
from pathlib import Path
import cv2, numpy as np

MU, SD = np.array([.485, .456, .406], np.float32) * 255, np.array([.229, .224, .225], np.float32) * 255
TYPES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".avif", ".jfif"}
MODES = {"fast": ((384, False),), "balanced": ((512, False),), "best": ((512, True),)}  # (longest side, also mirrored)

def read(src):
    """Path, bytes, PIL picture or array -> H x W x 3 uint8 RGB. Handles phone rotation (EXIF), transparency, grey, CMYK, 16 bit, HEIC."""
    from PIL import Image, ImageOps
    if isinstance(src, np.ndarray):
        a = src
        if a.dtype != np.uint8: a = (a.astype(np.float32) * (255. / max(1e-6, float(np.iinfo(a.dtype).max if a.dtype.kind in "ui" else max(1., a.max()))))).clip(0, 255).astype(np.uint8)
        if a.ndim == 2: a = np.repeat(a[..., None], 3, 2)
        if a.ndim != 3 or a.shape[2] not in (1, 3, 4): raise ValueError(f"not a picture: shape {src.shape}")
        a = np.repeat(a, 3, 2) if a.shape[2] == 1 else a[..., :3]; return np.ascontiguousarray(a)
    if not isinstance(src, Image.Image):
        try:
            import pillow_heif; pillow_heif.register_heif_opener()
        except ImportError: pass
        try: src = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src); src.load()
        except FileNotFoundError: raise
        except Exception as e: raise ValueError(f"cannot read this picture ({e}). For iPhone HEIC files: pip install pillow-heif") from None
    src = ImageOps.exif_transpose(src)
    if src.mode.startswith("I") or src.mode == "F":
        a = np.asarray(src, np.float32); return read((a / max(a.max(), 1) * 255).astype(np.uint8))
    if src.mode in ("RGBA", "LA", "PA") or "transparency" in src.info:
        src = src.convert("RGBA"); b = Image.new("RGBA", src.size, "white"); b.alpha_composite(src); src = b
    return np.array(src.convert("RGB"))

def guided(p, grey, r, eps=1e-3):
    """Guided filter (He et al.): inside each window the mask is a straight-line function of brightness, q = a I + b, so its edges move
    onto the photo's edges. a = cov(I, p) / (var(I) + eps)."""
    B = lambda t: cv2.blur(t, (2 * r + 1, 2 * r + 1)); mI = B(grey); v = B(grey * grey) - mI * mI; out = []
    for c in range(p.shape[2]): m = B(p[..., c]); a = (B(grey * p[..., c]) - mI * m) / (v + eps); out.append(B(a) * grey + B(m - a * mI))
    return np.stack(out, 2)

def islands(c, share=.0004):
    """Tiny specks take the class around them."""
    for k in (0, 1, 2):
        n, l, s, _ = cv2.connectedComponentsWithStats((c == k).astype(np.uint8), connectivity=4); bad = s[:, 4] < share * c.size; bad[0] = False
        if bad.any():
            m = bad[l]; f = cv2.dilate(np.where(m, 0, c + 1).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
            for i in np.flatnonzero(bad)[:400]:
                x, y, w, h = s[i, :4]; y0, x0 = max(y - 1, 0), max(x - 1, 0); b = l[y0:y + h + 1, x0:x + w + 1] == i; ring = (cv2.dilate(b.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~b; v = c[y0:y + h + 1, x0:x + w + 1][ring]
                if len(v): c[y0:y + h + 1, x0:x + w + 1][b] = np.bincount(v, minlength=3).argmax()
    return c

@dataclass
class Result:
    rgb: np.ndarray; label: np.ndarray; confidence: float; ms: dict; notes: list = field(default_factory=list)
    @property
    def wall(s): return s.label == 1
    @property
    def floor(s): return s.label == 2
    def overlay(s, a=.5):
        o = s.rgb.copy()
        for k, c in ((1, (66, 135, 245)), (2, (245, 150, 40))): m = s.label == k; o[m] = ((1 - a) * o[m] + a * np.array(c)).astype(np.uint8)
        return o

def cores():
    """Physical processor cores. ONNX Runtime's own choice jumped between 220 and 365 ms from run to run here; this number is steady."""
    import os; n = os.cpu_count() or 2
    try: c = len({tuple(l.split(":")[1].strip() for l in b.splitlines() if l.startswith(("physical id", "core id"))) for b in open("/proc/cpuinfo").read().strip().split("\n\n")})
    except OSError: c = 0
    return max(c if c > 1 else n // 2, min(2, n))

def pick(P):
    """argmax over three score maps with OpenCV comparisons, several times faster than numpy's argmax. Ties go to the lower class, as in argmax."""
    m = cv2.max(P[0], P[1]); c = cv2.compare(P[1], P[0], cv2.CMP_GT) & 1; c[cv2.compare(P[2], m, cv2.CMP_GT) > 0] = 2; return c

class Engine:
    """model: .pt (PyTorch; graphics card or processor) or .onnx (ONNX Runtime, processor; the better choice without a graphics card)."""
    def __init__(s, model, device=None, mode="balanced", refine=False, threads=0):
        s.mode, s.refine, s.gpu = mode, refine, False
        if str(model).endswith(".onnx"):
            import onnxruntime as ort; o = ort.SessionOptions(); o.intra_op_num_threads = threads or cores(); s.o = ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"]); s.dev = "cpu/onnx"; n = s.o.get_inputs()[0].name; s.run = lambda x: s.o.run(None, {n: x})[0]
        else:
            import torch; from net import load
            s.dev = device or ("cuda" if torch.cuda.is_available() else "cpu"); s.gpu = str(s.dev).startswith("cuda"); net = load(model).to(s.dev).eval()
            if threads and not s.gpu: torch.set_num_threads(threads)
            if s.gpu: net = net.half().to(memory_format=torch.channels_last)
            def raw(x):
                with torch.inference_mode(): return net(torch.from_numpy(x).to(s.dev, torch.float16 if s.gpu else torch.float32, memory_format=torch.channels_last if s.gpu else torch.contiguous_format)).float()
            s.raw = raw; s.run = lambda x: raw(x).cpu().numpy()
        for _ in range(2): s.run(np.zeros((1, 3, 288, 384), np.float32))  # first calls are slow; do them now
    @staticmethod
    def batch(rgb, side, mirror):
        """Photo -> network input. The gap up to a multiple of 32 is filled by mirroring the edge. The mirrored copy joins the same batch."""
        H, W = rgb.shape[:2]; k = side / max(H, W); h, w = max(8, round(H * k)), max(8, round(W * k)); im = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        X = [cv2.copyMakeBorder(v, 0, -h % 32, 0, -w % 32, cv2.BORDER_REFLECT_101) for v in ([im, im[:, ::-1]] if mirror else [im])]
        return ((np.stack(X).astype(np.float32) - MU) / SD).transpose(0, 3, 1, 2).astype(np.float32), h, w
    def maps(s, rgb, passes):
        """For each picture size: class probabilities (3 x h x w), mirrored copy already averaged in."""
        for side, mirror in passes:
            x, h, w = s.batch(rgb, side, mirror); z = s.run(x)[..., :h, :w]; z = np.exp(z - z.max(1, keepdims=True)); z /= z.sum(1, keepdims=True)
            yield z[0] if not mirror else (z[0] + z[1][..., ::-1]) / 2
    def scores(s, rgb, passes):
        """Probabilities H x W x 3 (longest side at most 1024), for scoring and tuning."""
        H, W = rgb.shape[:2]; big = min(1., 1024 / max(H, W)); q = (max(1, round(W * big)), max(1, round(H * big)))
        return sum(cv2.resize(z.transpose(1, 2, 0), q, interpolation=cv2.INTER_LINEAR) for z in s.maps(rgb, passes)) / len(passes)
    def classify(s, rgb, passes):
        """Label for every pixel of the photo + mean confidence. The scores are enlarged, not the labels, so edges stay smooth."""
        H, W = rgb.shape[:2]
        if s.gpu and H * W <= 16e6:
            import torch, torch.nn.functional as F; P = 0
            with torch.inference_mode():
                for side, mirror in passes:
                    x, h, w = s.batch(rgb, side, mirror); z = s.raw(x)[..., :h, :w].softmax(1); z = (z[:1] + z[1:].flip(3)) / 2 if mirror else z
                    conf = z.amax(1).mean(); P = P + F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False)
                return P[0].argmax(0).to(torch.uint8).cpu().numpy(), float(conf)
        P = None
        for z in s.maps(rgb, passes):
            conf = float(z.max(0).mean()); u = [cv2.resize(np.ascontiguousarray(m), (W, H), interpolation=cv2.INTER_LINEAR) for m in z]; P = u if P is None else [a + b for a, b in zip(P, u)]
        return pick(P), conf
    def __call__(s, src, mode=None):
        t0 = time.perf_counter(); rgb = read(src); H, W = rgb.shape[:2]; notes = []
        if min(H, W) < 32: raise ValueError(f"picture too small: {W} x {H}")
        t1 = time.perf_counter(); passes = MODES[mode or s.mode]
        if s.refine:
            p = s.scores(rgb, passes); conf = float(p.max(2).mean()); g = cv2.cvtColor(cv2.resize(rgb, p.shape[1::-1], interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
            c = cv2.resize(guided(p, g, max(2, round(max(p.shape) / 100))), (W, H), interpolation=cv2.INTER_LINEAR).argmax(2).astype(np.uint8)
        else: c, conf = s.classify(rgb, passes)
        t2 = time.perf_counter(); c = islands(c); n = np.bincount(c[::2, ::2].ravel(), minlength=3); share = (n[1] + n[2]) / n.sum()
        if max(H, W) / min(H, W) > 3: notes.append("very wide or tall picture: less reliable")
        if rgb[::4, ::4].std() < 8: notes.append("almost no contrast: masks are a guess")
        if share < .03: notes.append("almost no wall or floor found: is this an interior photo?")
        if conf < .75: notes.append("the model is unsure about this photo")
        t3 = time.perf_counter(); return Result(rgb, c, conf, dict(read=1000 * (t1 - t0), network=1000 * (t2 - t1), finish=1000 * (t3 - t2), total=1000 * (t3 - t0)), notes)

def main():
    import argparse
    a = argparse.ArgumentParser(); a.add_argument("model"); a.add_argument("photos", nargs="+"); a.add_argument("-o", default="masks"); a.add_argument("--mode", default="balanced", choices=MODES); a.add_argument("--device"); a = a.parse_args()
    e = Engine(a.model, a.device, a.mode); out = Path(a.o); out.mkdir(parents=True, exist_ok=True); F = []; bad = 0
    for p in map(Path, a.photos): F += sorted(q for q in p.rglob("*") if q.suffix.lower() in TYPES) if p.is_dir() else [p]
    for p in F:
        try: r = e(p)
        except Exception as x: print(p.name, "SKIPPED:", x); bad += 1; continue
        for k in ("wall", "floor"): cv2.imwrite(str(out / f"{p.stem}_{k}.png"), getattr(r, k).astype(np.uint8) * 255)
        cv2.imwrite(str(out / f"{p.stem}_overlay.jpg"), r.overlay()[..., ::-1]); print(f"{p.name}: {r.rgb.shape[1]}x{r.rgb.shape[0]}, {r.ms['total']:.0f} ms (network {r.ms['network']:.0f}), sure {r.confidence:.2f}", *r.notes, sep="; ")
    print(len(F) - bad, "done,", bad, "skipped"); return bad > 0 and bad == len(F)
if __name__ == "__main__": sys.exit(main())
