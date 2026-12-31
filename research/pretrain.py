"""Stage 1: random weights -> learn rooms from equations only (classes, surface normals, inverse depth). python pretrain.py OUT.pt IMAGES"""
import sys, time, copy, torch, torch.nn.functional as F
from net import Net
from rooms import make
out, N = sys.argv[1], int(sys.argv[2]); B, S, d = 16, 256, "cuda"; torch.manual_seed(0); g = torch.Generator(d).manual_seed(0); torch.backends.cudnn.benchmark = True
net = Net(7 + 3 + 1, helpers=0).to(d, memory_format=torch.channels_last); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.03); T = N // B
sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1.5e-3, total_steps=T, pct_start=.05); sc = torch.amp.GradScaler(d); w = torch.tensor([1., 1, 1.5, 1, 1, 1.5, 1], device=d); mu, sd = (torch.tensor(v, device=d).view(1, 3, 1, 1) * 255 for v in ((.485, .456, .406), (.229, .224, .225)))
t0 = time.time(); A = []
for i in range(T):
    x, c, n, z = make(B, S, g)
    if torch.rand(1).item() < .3: k = int(torch.randint(2, 4, (1,))); x = F.interpolate(F.avg_pool2d(x, k), size=(S, S), mode="bilinear")
    with torch.autocast(d): y = net(((x - mu) / sd).contiguous(memory_format=torch.channels_last))
    y = y.float(); ce = F.cross_entropy(y[:, :7], c, weight=w); ln = 1 - F.cosine_similarity(y[:, 7:10], n, dim=1).mean(); lz = F.smooth_l1_loss(y[:, 10], z.log())
    l = ce + .5 * ln + .5 * lz; opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 5.); sc.step(opt); sc.update(); sch.step()
    A.append(torch.stack([ce.detach(), ln.detach(), lz.detach(), (y[:, :7].argmax(1) == c).float().mean()]))
    if (i + 1) % 250 == 0: print(i + 1, T, "ce %.3f normal %.3f depth %.3f acc %.3f" % tuple(torch.stack(A).mean(0).tolist()), "s %.0f" % (time.time() - t0), flush=True); A = []
    if (i + 1) % 1000 == 0 or i + 1 == T: torch.save({k: v.half() if v.is_floating_point() else v for k, v in net.state_dict().items()}, out)
print("PRETRAIN_OK")
