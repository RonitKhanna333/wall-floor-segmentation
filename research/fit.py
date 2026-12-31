"""Stage 2: learn from labelled photos. The main head says other/wall/floor; helper heads name all 150 ADE20K classes, so the
network must learn what beds, curtains and tables are instead of one shapeless "other". Outdoor photos join as extra practice.
python fit.py --out DIR [--init rooms.pt | --imagenet] --epochs E"""
import argparse, copy, json, math, time
from pathlib import Path
import cv2, numpy as np, torch, torch.nn.functional as F
from net import Net
from metrics import image_stats, summary
D = Path.home() / "nirwana-data"; d = "cuda"; W, FL = 0, 3  # ADE classes 1 (wall) and 4 (floor), counted from 0
MU, SD = (torch.tensor(v, device=d).view(1, 3, 1, 1) * 255 for v in ((.485, .456, .406), (.229, .224, .225)))

class Photos(torch.utils.data.Dataset):
    """Label codes: 0..149 ADE class, 255 ignore. Partly labelled photos: 200 wall, 201 floor, 202 neither."""
    def __init__(s, S, coco=0, indoor=2., n=None):
        R = json.load(open(D / "ade.json")); s.S = S; s.f = [str(D / "ade" / r["name"]) for r in R]; s.w = [indoor if r["indoor"] else 1. for r in R]; s.part = [False] * len(R)
        if coco: Q = json.load(open(D / "coco.json")); s.f += [str(D / "coco" / q) for q in Q]; s.w += [coco] * len(Q); s.part += [True] * len(Q)
    def __len__(s): return len(s.f)
    def __getitem__(s, i):
        r = np.random.default_rng(); S = s.S
        im, lb = cv2.imread(s.f[i] + ".jpg")[..., ::-1], cv2.imread(s.f[i] + ".png", 0); lb = lb if s.part[i] else lb - 1  # uint8: 0 (unlabelled) becomes 255
        h, w = lb.shape; z = S / 320 * math.exp(r.uniform(math.log(.5), math.log(1.6))) * 416 / max(h, w); ang = r.uniform(-12, 12) if r.random() < .4 else 0; ar = math.exp(r.uniform(-.15, .15))
        vis = S / z; cx = r.uniform(min(vis / 2, w / 2), max(w - vis / 2, w / 2)); cy = r.uniform(min(vis / 2, h / 2), max(h - vis / 2, h / 2)); fl = -1 if r.random() < .5 else 1
        a = math.radians(ang); M = np.array([[fl * z * ar * math.cos(a), -fl * z * ar * math.sin(a), 0], [z / ar * math.sin(a), z / ar * math.cos(a), 0]], np.float32); M[:, 2] = S / 2 - M[:, :2] @ [cx, cy]
        x = cv2.warpAffine(im, M, (S, S), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101); y = cv2.warpAffine(lb, M, (S, S), flags=cv2.INTER_NEAREST, borderValue=255)
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())

def batches(ds, bs, steps, workers=12, ahead=8):
    """Reader threads (OpenCV works outside Python's lock), so no extra processes and little memory."""
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1); p = np.array(ds.w) / np.sum(ds.w); o = np.random.default_rng().choice(len(ds), bs * steps, p=p, replace=bs * steps > len(ds) * .5)
    with ThreadPoolExecutor(workers) as ex:
        q = deque(); it = iter(range(steps)); add = lambda k: q.append([ex.submit(ds.__getitem__, int(i)) for i in o[k * bs:(k + 1) * bs]])
        for k in range(min(ahead, steps)): add(next(it))
        while q:
            b = [f.result() for f in q.popleft()]; k = next(it, None)
            if k is not None: add(k)
            yield torch.stack([v[0] for v in b]).pin_memory(), torch.stack([v[1] for v in b]).pin_memory()

def colour(x, g):
    n = len(x); r = lambda a, b, *s: a + (b - a) * torch.rand(n, *s, device=d, generator=g)
    x = x * r(.6, 1.4, 1, 1, 1) * r(.85, 1.15, 3, 1, 1); m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(.65, 1.35, 1, 1, 1) + m; q = x.mean(1, keepdim=True); x = q + (x - q) * r(.2, 1.5, 1, 1, 1)
    x = torch.where(r(0, 1, 1, 1, 1) < .15, F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), x); x = 255 * (x.clamp(1, 255) / 255) ** r(.75, 1.35, 1, 1, 1); return x.clamp(0, 255)

def loss_fn(z, a, b, y):
    """z: other/wall/floor at full size. a, b: helper scores for all 150 classes. Partly labelled photos only teach z."""
    part = (y >= 200) & (y < 255); y3 = torch.where(y == 255, 255, torch.where((y == W) | (y == 200), 1, torch.where((y == FL) | (y == 201), 2, 0))); full = torch.where(part, 255, y)
    z = z.float(); p = z.softmax(1); ok = (y3 != 255).float(); l = F.cross_entropy(z, y3, ignore_index=255)
    for c in (1, 2): t = (y3 == c).float(); q = p[:, c] * ok; l = l + .25 * (1 - (2 * (q * t).sum() + 1) / (q.sum() + t.sum() + 1))
    for u, v in ((a, .4), (b, .2)):
        k = y.shape[-1] // u.shape[-1]; t = full[:, k // 2::k, k // 2::k]; l = l + v * F.cross_entropy(u.float(), t, ignore_index=255, reduction="sum") / (t != 255).sum().clamp(min=1)
    return l

@torch.inference_mode()
def evaluate(net, split, side=384, flip=False, limit=None):
    net.eval(); R = [r["name"] for r in json.load(open(D / "index.json")) if r["split"] == split][:limit]; O = []
    for n in R:
        im = cv2.imread(str(D / split / f"{n}.jpg"))[..., ::-1]; y = cv2.imread(str(D / split / f"{n}.png"), 0); h, w = y.shape; k = side / max(h, w); q = (round(w * k), round(h * k))
        if k != 1: im = cv2.resize(im, q, interpolation=cv2.INTER_LINEAR if k > 1 else cv2.INTER_AREA)
        x = (torch.from_numpy(im.copy()).to(d).permute(2, 0, 1)[None].float() - MU) / SD; x = F.pad(x, (0, -q[0] % 32, 0, -q[1] % 32), mode="reflect")
        with torch.autocast(d): z = net(x)
        p = z.float().softmax(1)[..., :q[1], :q[0]]
        if flip:
            with torch.autocast(d): z = net(F.pad((x[..., :q[1], :q[0]]).flip(3), (0, -q[0] % 32, 0, -q[1] % 32), mode="reflect"))
            p = p + z.float().softmax(1)[..., :q[1], :q[0]].flip(3)
        if k != 1: p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        O.append(image_stats(p[0].argmax(0).cpu().numpy(), y))
    return np.stack(O)

if __name__ == "__main__":
    a = argparse.ArgumentParser(); A = a.add_argument; A("--out", required=True); A("--init", default=""); A("--imagenet", action="store_true"); A("--epochs", type=int, default=10); A("--per", type=int, default=1200, help="steps in one 'epoch'")
    A("--bs", type=int, default=16); A("--size", type=int, default=320); A("--lr", type=float, default=1e-3); A("--coco", type=float, default=0); A("--every", type=int, default=5); A("--arch", default="resnet34"); A("--workers", type=int, default=12); A("--seed", type=int, default=0); A("--cont", default="", help="go on from a finished model, helper heads included"); A("--side", type=int, default=384, help="validation size"); a = a.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = True; ds = Photos(a.size, a.coco); g = torch.Generator(d).manual_seed(a.seed)
    net = Net(3, a.imagenet, a.arch)
    if a.init: s = {k: v.float() if v.is_floating_point() else v for k, v in torch.load(a.init, map_location="cpu").items() if ".head." not in k and not k.startswith("help")}; print("not loaded:", net.load_state_dict(s, strict=False))
    if a.cont: net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(a.cont, map_location="cpu", weights_only=True)["net"].items()})
    net = net.to(d, memory_format=torch.channels_last); ema = copy.deepcopy(net).eval(); pre = bool(a.init or a.imagenet)
    dec = [p for p in net.parameters() if p.dim() > 1]; nod = [p for p in net.parameters() if p.dim() <= 1]; enc = {id(p) for p in net.enc.parameters()}; k = .3 if a.imagenet else 1
    G = [dict(params=[p for p in L if (id(p) in enc) == e], weight_decay=wd) for L, wd in ((dec, .04), (nod, 0)) for e in (True, False)]; lrs = [a.lr * k, a.lr, a.lr * k, a.lr]
    opt = torch.optim.AdamW(G, lr=a.lr); T = a.epochs * a.per; sch = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=T, pct_start=.05); sc = torch.amp.GradScaler(d); start, best, log = 0, -1, []
    if (out / "last.pt").exists():
        s = torch.load(out / "last.pt", map_location=d, weights_only=False)
        for o, n in ((net, "net"), (ema, "ema"), (opt, "opt"), (sch, "sch"), (sc, "sc")): o.load_state_dict(s[n])
        start, best, log = s["ep"], s["best"], s["log"]; torch.manual_seed(1000 + start); g.manual_seed(1000 + start); del s
    print(vars(a), "photos", len(ds), "params M", sum(p.numel() for p in net.parameters()) / 1e6, flush=True)
    for ep in range(start, a.epochs):
        net.train(); t0 = time.time(); tot = torch.zeros((), device=d)
        for k, (x, y) in enumerate(batches(ds, a.bs, a.per, a.workers)):
            x = colour(x.to(d, non_blocking=True).permute(0, 3, 1, 2).float(), g); y = y.to(d, non_blocking=True).long()
            with torch.autocast(d): o = net(((x - MU) / SD).contiguous(memory_format=torch.channels_last))
            l = loss_fn(*o, y)
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); sc.step(opt); sc.update(); sch.step(); tot += l.detach()
            with torch.no_grad():
                m = min(.999, (ep * a.per + k + 1) / (ep * a.per + k + 10)); E, N = list(ema.state_dict().values()), list(net.state_dict().values()); fl = [i for i, q in enumerate(E) if q.is_floating_point()]
                torch._foreach_lerp_([E[i] for i in fl], [N[i] for i in fl], 1 - m)
        r = dict(ep=ep + 1, loss=float(tot) / a.per, sec=time.time() - t0, MB=torch.cuda.max_memory_allocated() / 2**20)
        if (ep + 1) % a.every == 0 or ep + 1 == a.epochs:
            r |= {k: float(v) for k, v in summary(evaluate(ema, "val", a.side)).items()}
            if r["miou"] > best: best = r["miou"]; torch.save(dict(net={k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, args=vars(a), val=r), out / "best.pt")
        log.append(r); print({k: round(v, 4) for k, v in r.items()}, flush=True); json.dump(log, open(out / "log.json", "w"))
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), sc=sc.state_dict(), ep=ep + 1, best=best, log=log), out / "tmp.pt"); (out / "tmp.pt").replace(out / "last.pt")
    print("FIT_OK", best)
