"""Teach the small model from our own big one. It sees true labels and the teacher's full probabilities (temperature 2).
python distill.py --teacher main/best.pt --out DIR --epochs E"""
import argparse, copy, json, time
from pathlib import Path
import torch, torch.nn.functional as F
import fit
from fit import MU, SD, Photos, batches, colour, d, evaluate, summary
from net import Small, load
a = argparse.ArgumentParser(); A = a.add_argument; A("--teacher", required=True); A("--out", required=True); A("--epochs", type=int, default=30); A("--per", type=int, default=1200); A("--bs", type=int, default=24); A("--every", type=int, default=5); a = a.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.manual_seed(0); torch.backends.cudnn.benchmark = True; g = torch.Generator(d).manual_seed(0); ds = Photos(320, 1)
T = load(a.teacher).to(d, memory_format=torch.channels_last); net = Small().to(d, memory_format=torch.channels_last); ema = copy.deepcopy(net).eval(); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=.02)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.epochs * a.per, pct_start=.05); sc = torch.amp.GradScaler(d); start, best, log = 0, -1, []
if (out / "last.pt").exists():
    s = torch.load(out / "last.pt", map_location=d, weights_only=False)
    for o, n in ((net, "net"), (ema, "ema"), (opt, "opt"), (sch, "sch"), (sc, "sc")): o.load_state_dict(s[n])
    start, best, log = s["ep"], s["best"], s["log"]; g.manual_seed(1000 + start)
for ep in range(start, a.epochs):
    net.train(); t0 = time.time(); tot = 0.
    for k, (x, y) in enumerate(batches(ds, a.bs, a.per)):
        x = ((colour(x.to(d, non_blocking=True).permute(0, 3, 1, 2).float(), g) - MU) / SD).contiguous(memory_format=torch.channels_last); y = y.to(d).long(); y = torch.where(y == 255, 255, torch.where((y == 0) | (y == 200), 1, torch.where((y == 3) | (y == 201), 2, 0)))
        with torch.autocast(d):
            z = net(x)
            with torch.no_grad(): q = T(x)
        z = z.float(); l = .3 * F.cross_entropy(z, y, ignore_index=255) + 4 * F.kl_div((z / 2).log_softmax(1), (q.float() / 2).softmax(1), reduction="none").sum(1).mean()
        opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); sc.step(opt); sc.update(); sch.step(); tot += l.detach()
        with torch.no_grad():
            m = min(.999, (ep * a.per + k + 1) / (ep * a.per + k + 10))
            for u, v in zip(ema.state_dict().values(), net.state_dict().values()): u.lerp_(v, 1 - m) if u.is_floating_point() else u.copy_(v)
    r = dict(ep=ep + 1, loss=float(tot) / a.per, sec=time.time() - t0)
    if (ep + 1) % a.every == 0 or ep + 1 == a.epochs:
        r |= {k: float(v) for k, v in summary(evaluate(ema, "val")).items()}
        if r["miou"] > best: best = r["miou"]; torch.save(dict(net={k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, args=dict(arch="small", teacher=a.teacher), val=r), out / "best.pt")
    log.append(r); print({k: round(v, 4) for k, v in r.items()}, flush=True); json.dump(log, open(out / "log.json", "w"))
    torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), sc=sc.state_dict(), ep=ep + 1, best=best, log=log), out / "tmp.pt"); (out / "tmp.pt").replace(out / "last.pt")
print("DISTILL_OK", best)
