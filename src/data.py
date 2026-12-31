"""Loading and augmentation. Extra channel 'geom': none, y (level camera assumed) or elev (estimated tilt).
Rooms reads whole photos for scoring. GpuBatches makes augmented training crops on the graphics card,
because Colab has only two CPU cores and they kept the card waiting."""
import json
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from geometry import FOCAL, LEVEL, calibrate, elevation_map, intrinsics

MEAN = np.array([.485, .456, .406], np.float32); STD = np.array([.229, .224, .225], np.float32)
SIDE = 384  # stored photos have this longest side


def to_input(rgb, extra):
    x = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)
    return torch.from_numpy(x if extra is None else np.concatenate([x, extra[None] * 2]).astype(np.float32))


def y_map(h, w):
    f, _, cy = intrinsics(h, w)
    return np.repeat(((cy - np.arange(h) - .5) / f)[:, None], w, 1).astype(np.float32)


class Rooms(torch.utils.data.Dataset):
    def __init__(self, root, split, geom="none"):
        self.root, self.split, self.geom = Path(root), split, geom
        self.rows = [r for r in json.load(open(self.root / "index.json")) if r["split"] == split]
        for r in self.rows: r["up"] = calibrate(r["up"])  # the index holds raw estimates

    def __len__(self): return len(self.rows)

    def read(self, i):
        p = self.root / self.split / self.rows[i]["name"]
        return cv2.imread(f"{p}.jpg")[..., ::-1], cv2.imread(f"{p}.png", cv2.IMREAD_GRAYSCALE)

    def __getitem__(self, i):
        rgb, lab = self.read(i); elev = elevation_map(*lab.shape, self.rows[i]["up"])
        extra = {"none": None, "y": y_map(*lab.shape), "elev": elev}[self.geom]
        return to_input(rgb, extra), torch.from_numpy(lab.astype(np.int64)), torch.from_numpy(elev)


def warp(im, lab, hw, up, flip, s, deg, c, S):
    """Cut an S x S crop from each photo: centre c (x, y), zoom s, rotation deg, optional mirror.
    For every OUTPUT pixel we work out which photo point it shows, then read colour, label and ray there.
    im B,3,384,384 float; lab B,1,384,384 float; hw B,2. Returns image, label, elevation, y channel."""
    v = lambda t: t.view(-1, 1, 1); g = torch.arange(S, device=im.device) + .5 - S / 2; dy, dx = torch.meshgrid(g, g, indexing="ij")
    a = torch.deg2rad(deg); co, si = v(torch.cos(a) / s), v(torch.sin(a) / s); h, w = v(hw[:, 0]), v(hw[:, 1])
    x = v(c[:, 0]) + co * dx - si * dy; y = v(c[:, 1]) + si * dx + co * dy
    x = torch.where(v(flip), w - x, x); inside = (x >= 0) & (x <= w) & (y >= 0) & (y <= h)
    mirror = lambda t, n: n - (t.remainder(2 * n) - n).abs()  # reflect points outside the photo back in
    grid = torch.stack([mirror(x, w).clamp(min=.5).minimum(w - .5), mirror(y, h).clamp(min=.5).minimum(h - .5)], -1) * 2 / SIDE - 1
    out = F.grid_sample(im, grid, mode="bilinear", align_corners=False)
    l = F.grid_sample(lab, grid, mode="nearest", align_corners=False)[:, 0].round().long(); l[~inside] = 255
    f = FOCAL * torch.maximum(h, w); rx, ry = (x - w / 2) / f, (y - h / 2) / f
    elev = (rx * v(up[:, 0]) + ry * v(up[:, 1]) + v(up[:, 2])) / torch.sqrt(rx ** 2 + ry ** 2 + 1)
    # The y channel knows crop and zoom but, by design, not the rotation
    return out, l, elev, (h / 2 - (v(c[:, 1]) + dy / v(s))) / f


class GpuBatches:
    def __init__(self, root, geom, bs, dev, size=288, seed=0):
        ds = Rooms(root, "train"); self.geom, self.bs, self.dev, self.S, self.n = geom, bs, dev, size, len(ds)
        f = Path(root) / "train_cache.npy"
        if not f.exists():  # decode every photo once: N x 4 x 384 x 384, the 4th plane is the label
            t = Path(root) / "train_cache.tmp.npy"; A = np.lib.format.open_memmap(t, "w+", np.uint8, (self.n, 4, SIDE, SIDE))
            for i in range(self.n):
                rgb, lab = ds.read(i); h, w = lab.shape; A[i, 3] = 255; A[i, :3, :h, :w] = rgb.transpose(2, 0, 1); A[i, 3, :h, :w] = lab
            A.flush(); del A; t.replace(f)
        self.A = np.load(f, mmap_mode="r"); self.g = torch.Generator(dev).manual_seed(seed); self.cpu = np.random.default_rng(seed)
        assert len(self.A) == self.n
        self.hw = torch.tensor([[round(k) for k in self.size(ds, i)] for i in range(self.n)], dtype=torch.float32, device=dev)
        self.up = torch.tensor(np.stack([r["up"] for r in ds.rows]), dtype=torch.float32, device=dev)
        self.mean, self.std = (torch.tensor(t * 255, device=dev).view(1, 3, 1, 1) for t in (MEAN, STD))

    def size(self, ds, i):
        from PIL import Image  # reads only the file header
        w, h = Image.open(self.A_path(ds, i)).size; return h, w

    @staticmethod
    def A_path(ds, i): return ds.root / "train" / f"{ds.rows[i]['name']}.png"

    def __len__(self): return self.n // self.bs

    def rand(self, a, b, *shape): return a + (b - a) * torch.rand(self.bs, *shape, device=self.dev, generator=self.g)

    def __iter__(self):
        from concurrent.futures import ThreadPoolExecutor
        o = self.cpu.permutation(self.n); B = [np.sort(o[k * self.bs:(k + 1) * self.bs]) for k in range(len(self))]
        with ThreadPoolExecutor(1) as ex:  # read the next batch while the card trains on this one
            nxt = ex.submit(lambda i: torch.from_numpy(self.A[i]), B[0])
            for k, i in enumerate(B):
                raw = nxt.result()
                if k + 1 < len(B): nxt = ex.submit(lambda i: torch.from_numpy(self.A[i]), B[k + 1])
                yield self.make(raw.to(self.dev).float(), torch.from_numpy(i).to(self.dev))

    @torch.no_grad()
    def make(self, raw, i):
        n, r = self.bs, self.rand; hw, up = self.hw[i], self.up[i]
        # The network must survive a wrong or missing tilt, so we feed it imperfect ones.
        up = up + np.radians(2.5) * torch.randn(n, 3, device=self.dev, generator=self.g); up = up / up.norm(dim=1, keepdim=True)
        up = torch.where(r(0, 1, 1) < .1, torch.tensor(LEVEL, dtype=torch.float32, device=self.dev), up)
        s = r(.75, 1.6); deg = torch.where(r(0, 1) < .5, r(-12, 12), torch.zeros(n, device=self.dev)); half = (self.S / (2 * s))[:, None]
        wh = hw.flip(1); lo = torch.minimum(half, wh / 2); c = lo + (wh - 2 * lo) * r(0, 1, 2)
        z, y, elev, yc = warp(raw[:, :3], raw[:, 3:], hw, up, r(0, 1) < .5, s, deg, c, self.S)
        z = z * r(.65, 1.35, 1, 1, 1) * r(.88, 1.12, 3, 1, 1)                                      # brightness, colour cast
        m = z.mean((1, 2, 3), keepdim=True); z = (z - m) * r(.7, 1.3, 1, 1, 1) + m                  # contrast
        g = z.mean(1, keepdim=True); z = g + (z - g) * r(.4, 1.4, 1, 1, 1)                          # saturation
        z = torch.where(r(0, 1, 1, 1, 1) < .2, F.avg_pool2d(z, 3, 1, 1, count_include_pad=False), z)  # slight blur
        x = (z.clamp(0, 255) - self.mean) / self.std
        extra = {"none": None, "y": yc, "elev": elev}[self.geom]
        return (x if extra is None else torch.cat([x, 2 * extra[:, None]], 1)), y, elev
