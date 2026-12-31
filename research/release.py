"""Copy the trained weights to ../weights/release, export ONNX, and prove that ONNX gives the same masks.
python release.py MAIN.pt SMALL.pt ROOMS.pt [OUT]"""
import shutil, sys, types
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from engine import Engine, read
from net import load
P = Path(__file__).resolve().parent.parent; out = Path(sys.argv[4]) if len(sys.argv) > 4 else P / "weights/release"; out.mkdir(parents=True, exist_ok=True)
for a, n in zip(sys.argv[1:4], ("main", "small", "rooms")):
    if Path(a).resolve() != (out / f"{n}.pt").resolve(): shutil.copy(a, out / f"{n}.pt")
class Pool(torch.nn.Module):
    """AdaptiveAvgPool2d(k) from running sums. The same numbers, but ONNX then accepts any picture size."""
    def __init__(s, k): super().__init__(); s.k = k
    def ax(s, x, d):
        n = torch._shape_as_tensor(x)[d]; i = torch.arange(s.k); a = torch.div(i * n, s.k, rounding_mode="floor"); b = torch.div((i + 1) * n + s.k - 1, s.k, rounding_mode="floor")
        c = torch.cumsum(x, d); c = torch.cat([torch.zeros_like(c.narrow(d, 0, 1)), c], d); v = [1] * 4; v[d] = s.k; return (c.index_select(d, b) - c.index_select(d, a)) / (b - a).to(x.dtype).view(v)
    def forward(s, x): return s.ax(s.ax(x, 2), 3)
def ctx_forward(s, x):
    P = [F.interpolate(m(Pool(k)(x)), size=x.shape[2:], mode="bilinear", align_corners=False) for m, k in zip(s.p, (1, 2, 3, 6))]; return s.out(torch.cat([m(x) for m in s.d] + P, 1))
def halve(f):
    """Store weights as 16 bit with a cast to 32 bit in front. ONNX Runtime undoes this while loading: half the file, same speed."""
    import onnx; from onnx import helper, numpy_helper as nh, TensorProto as T; m = onnx.load(f); g = m.graph; new = []
    for t in list(g.initializer):
        a = nh.to_array(t)
        if a.dtype != np.float32 or a.size < 256: continue
        n = t.name; g.initializer.remove(t); g.initializer.append(nh.from_array(a.astype(np.float16), n + "_16")); new.append(helper.make_node("Cast", [n + "_16"], [n], to=T.FLOAT))
    old = list(g.node); del g.node[:]; g.node.extend(new + old); onnx.checker.check_model(m); onnx.save(m, f)
photos = sorted((P / "samples").glob("*.jpg"))
for n in ("main", "small"):
    net = load(out / f"{n}.pt"); x = torch.randn(1, 3, 288, 384)
    if n == "main":
        for k in (1, 2, 3, 6): v = torch.randn(1, 8, 13, 17); assert torch.allclose(Pool(k)(v), F.adaptive_avg_pool2d(v, k), atol=1e-5)
        net.dec.ctx.forward = types.MethodType(ctx_forward, net.dec.ctx)
    ax = {0: "n", 2: "h", 3: "w"}; torch.onnx.export(net, (x,), str(out / f"{n}.onnx"), input_names=["photo"], output_names=["scores"], dynamic_axes={"photo": ax, "scores": ax}, opset_version=17, dynamo=False); halve(str(out / f"{n}.onnx"))
    a, b = Engine(out / f"{n}.pt", device="cpu"), Engine(out / f"{n}.onnx"); W = []
    for p in photos: im = read(p); W += [np.mean(a(im, m).label == b(im, m).label) for m in ("fast", "best")]
    print(n, "onnx agrees with pytorch on", f"{100 * min(W):.3f}% of pixels in the worst of {len(photos)} photos, two modes"); assert min(W) > .999
for f in sorted(out.iterdir()): print(f.name, round(f.stat().st_size / 1e6, 1), "MB")
print("RELEASE_OK")
