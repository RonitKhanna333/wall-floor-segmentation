"""Score the equations-only network on real photos, before it has seen a single one. python zero.py rooms.pt val"""
import sys, torch, numpy as np, fit
from net import Net
n = Net(11, helpers=0); n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load(sys.argv[1], map_location="cpu").items()}); n = n.cuda().eval()
class Q(torch.nn.Module):
    def __init__(s): super().__init__(); s.n = n
    def forward(s, x): z = s.n(x)[:, :7].float().softmax(1); return torch.stack([z[:, [0, 3, 4, 5, 6]].sum(1), z[:, 1], z[:, 2]], 1).clamp(min=1e-6).log()
for side in (256, 384): print(sys.argv[2], side, {k: round(float(v), 4) for k, v in fit.summary(fit.evaluate(Q(), sys.argv[2], side)).items()}, flush=True)
