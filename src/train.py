"""Train one model. Every run uses the same split, seed, schedule and augmentation; only the flags differ."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0, str(Path(__file__).parent))
from data import GpuBatches, Rooms
from metrics import image_stats, summary
from model import build


def loss_fn(z, y, elev, lam):
    ce = F.cross_entropy(z.float(), y, ignore_index=255)
    p = z.float().softmax(1); ok = (y != 255).float(); dice = 0.
    for c in range(1, z.shape[1]):
        t = (y == c).float(); q = p[:, c] * ok
        dice = dice + 1 - (2 * (q * t).sum() + 1) / (q.sum() + t.sum() + 1)
    # sin(3 deg) margin: do not punish floor right at an uncertain horizon
    hor = (p[:, 2] * ok * (elev > .052)).mean() if lam else 0.
    return ce + .5 * dice / (z.shape[1] - 1) + lam * hor


def soft_loss(z, q, T=2):
    """Distillation: also learn how unsure the larger model is. A 3-class teacher calls ceiling 'other', so merge the two."""
    s = z.float()
    if s.shape[1] > q.shape[1]: s = torch.cat([torch.logsumexp(s[:, [0, 3]], 1, keepdim=True), s[:, 1:3]], 1)
    return T * T * F.kl_div((s / T).log_softmax(1), (q.float() / T).softmax(1), reduction="none").sum(1).mean()


@torch.no_grad()
def predict(net, x, dev):
    x = x[None].to(dev); h, w = x.shape[2:]
    x = F.pad(x, (0, -w % 32, 0, -h % 32), mode="replicate")
    with torch.autocast(dev, enabled=dev == "cuda"): z = net(x)
    return z[0, :, :h, :w].float()


def evaluate(net, ds, dev, limit=None):
    net.eval(); n = min(len(ds), limit or len(ds)); S = []
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=None, num_workers=2)
    for x, y, _ in dl: S.append(image_stats(predict(net, x, dev).argmax(0).cpu().numpy(), y.numpy()))
    return np.stack(S)


def main():
    a = argparse.ArgumentParser(); A = a.add_argument
    A("--data", required=True); A("--out", required=True); A("--arch", default="unet"); A("--geom", default="none")
    A("--hloss", type=float, default=0); A("--epochs", type=int, default=40); A("--bs", type=int, default=16)
    A("--lr", type=float, default=1e-3); A("--seed", type=int, default=0)
    A("--steps", type=int, default=0, help="stop each epoch early (smoke test)"); A("--val-limit", type=int, default=300)
    A("--classes", type=int, default=3, help="4 = ceiling is its own class (data made with prep.py ... ceiling)"); A("--teacher", default="", help="best.pt of OUR larger model, for distillation")
    a = a.parse_args(); torch.manual_seed(a.seed); dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.backends.cudnn.benchmark = True
    dl = GpuBatches(a.data, a.geom, a.bs, dev, seed=a.seed); va = Rooms(a.data, "val", a.geom)
    net = build(a.arch, a.geom, classes=a.classes).to(dev).to(memory_format=torch.channels_last); ema = copy.deepcopy(net).eval()
    teach = None
    if a.teacher:
        from predict import load_model
        teach = load_model(a.teacher, dev); assert teach.geom == a.geom
    enc, rest = list(net.enc.parameters()), list(net.dec.parameters())
    lrs = [a.lr * (.2 if a.arch == "r18" else 1), a.lr]
    opt = torch.optim.AdamW([dict(params=enc), dict(params=rest)], lr=a.lr, weight_decay=.02)
    per = min(len(dl), a.steps or len(dl)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, lrs, total_steps=per * a.epochs, pct_start=.1)
    sc = torch.amp.GradScaler(dev, enabled=dev == "cuda"); start, best, log = 0, -1, []
    if (out / "last.pt").exists():
        s = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(s["net"]); ema.load_state_dict(s["ema"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"]); sc.load_state_dict(s["sc"]); start, best, log = s["ep"], s["best"], s["log"]; del s
        dl.cpu = np.random.default_rng([a.seed, start]); dl.g.manual_seed(a.seed + 1000 * start)  # new crops after a restart
    print(vars(a), dev, "train", dl.n, "val", len(va), "params(M)", round(sum(p.numel() for p in net.parameters()) / 1e6, 2), flush=True)
    for ep in range(start, a.epochs):
        net.train(); t0, tot = time.time(), 0.
        for k, (x, y, e) in enumerate(dl):
            if k == per: break
            x = x.contiguous(memory_format=torch.channels_last)
            if teach is not None:  # before the student and in small pieces: same numbers, lower memory peak
                with torch.no_grad(), torch.autocast(dev, enabled=dev == "cuda"): q = torch.cat([teach(v) for v in x.split(4)])
            with torch.autocast(dev, enabled=dev == "cuda"): z = net(x)
            l = checkpoint(loss_fn, z, y, e, a.hloss, use_reentrant=False)  # recomputed in the backward pass: same numbers, less memory
            if teach is not None: l = l + checkpoint(soft_loss, z, q, use_reentrant=False)
            opt.zero_grad(set_to_none=True); sc.scale(l).backward()
            sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); sc.step(opt); sc.update(); sch.step(); tot += float(l.detach())
            with torch.no_grad():  # EMA: a running average of the weights, steadier than the last step
                m = min(.998, (ep * per + k + 1) / (ep * per + k + 10))
                for q, p in zip(ema.state_dict().values(), net.state_dict().values()):
                    q.lerp_(p, 1 - m) if q.is_floating_point() else q.copy_(p)
        r = dict(ep=ep + 1, loss=tot / per, sec=time.time() - t0)
        if (ep + 1) % 4 == 0 or ep + 1 == a.epochs:
            r |= {k: float(v) for k, v in summary(evaluate(ema, va, dev, a.val_limit)).items()}
            if dev == "cuda": torch.cuda.empty_cache()  # scoring uses other image shapes; give that memory back
            if r["miou"] > best:
                best = r["miou"]; torch.save(dict(net={k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, arch=a.arch, geom=a.geom, val=r), out / "best.pt")
        log.append(r); print({k: round(v, 4) for k, v in r.items()}, flush=True); json.dump(log, open(out / "log.json", "w"))
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), sc=sc.state_dict(), ep=ep + 1, best=best, log=log), out / "tmp.pt"); (out / "tmp.pt").replace(out / "last.pt")
    print("TRAIN_OK", round(best, 4))


if __name__ == "__main__":
    main()
