"""Bonus: speed, memory and size against quality, on the same test photos.
python src/optimize.py DATA BIG.pt SLIM.pt OUT
Every variant is scored at the full 384 px label size, so a low-resolution model gets no easier target."""
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from data import Rooms
from metrics import image_stats, summary
from predict import load_model

SIDE = 384


def shrink(x, side):
    """Shrink so the long side is `side`, then pad to a multiple of 32, exactly as predict.py does.
    (A first version padded to a full square. The network never saw such borders and lost 0.06 to 0.09 mIoU.)"""
    h, w = x.shape[1:]; s = side / max(h, w); q = (round(h * s), round(w * s))
    y = F.interpolate(x[None], size=q, mode="bilinear", align_corners=False, antialias=True) if s != 1 else x[None]
    return F.pad(y, (0, -q[1] % 32, 0, -q[0] % 32), mode="replicate"), q


def score(run, ds, side):
    S, t = [], []
    for i in range(len(ds)):
        x, y, _ = ds[i]; z, q = shrink(x, side); a = time.perf_counter(); p = run(z); t.append(1000 * (time.perf_counter() - a))
        p = F.interpolate(p[..., :q[0], :q[1]].float(), size=y.shape, mode="bilinear", align_corners=False)
        S.append(image_stats(p[0].argmax(0).numpy(), y.numpy()))
    m = summary(np.stack(S)); return dict(miou=float(m["miou"]), wall=float(m["wall_iou"]), floor=float(m["floor_iou"]), ms=float(np.median(t[5:])))


def main(data, big, slim, out):
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process
    out = Path(out); tmp = out / "onnx"; tmp.mkdir(parents=True, exist_ok=True); rows = []; cv2.setNumThreads(2); torch.set_num_threads(4)
    for name, path in (("big", big), ("slim", slim)):
        net = load_model(path, "cpu"); te, tr = Rooms(data, "test", net.geom), Rooms(data, "val", net.geom)
        te.rows = te.rows[::max(1, len(te) // 200)]  # about 200 photos: INT8 and CPU runs are slow
        mb = sum(p.numel() for p in net.parameters()) * 4 / 2**20
        def add(kind, side, size, r): rows.append(dict(model=name, kind=kind, side=side, size_MB=size, **r)); print(rows[-1], flush=True)
        if torch.cuda.is_available():
            net.cuda()
            for side in (384, 320, 256):
                for fp16 in (False, True):
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    def run(z):
                        with torch.inference_mode(), torch.autocast("cuda", enabled=fp16): return net(z.cuda()).cpu()
                    r = score(run, te, side); add("GPU FP16" if fp16 else "GPU FP32", side, mb, r | dict(peak_MB=torch.cuda.max_memory_allocated() / 2**20))
            net.cpu()
        for side in (384, 256):
            f = tmp / f"{name}_{side}.onnx"; ch = 3 if net.geom == "none" else 4
            torch.onnx.export(net, (torch.randn(1, ch, side, side),), str(f), input_names=["x"], output_names=["z"], dynamic_axes={"x": {2: "h", 3: "w"}, "z": {2: "h", 3: "w"}}, dynamo=False, opset_version=17)
            quant_pre_process(str(f), str(f) + ".pre", skip_symbolic_shape=True)
            class Cal(CalibrationDataReader):  # calibrated on validation photos, never on test
                it = iter([{"x": shrink(tr[i][0], side)[0].numpy()} for i in range(0, len(tr), max(1, len(tr) // 64))])
                def get_next(self): return next(self.it, None)
            g = tmp / f"{name}_{side}_int8.onnx"; quantize_static(str(f) + ".pre", str(g), Cal(), quant_format=QuantFormat.QDQ, per_channel=True)
            for kind, m in (("CPU ONNX FP32", f), ("CPU ONNX INT8", g)):
                o = ort.SessionOptions(); o.intra_op_num_threads = 4; se = ort.InferenceSession(str(m), o, providers=["CPUExecutionProvider"])
                add(kind, side, m.stat().st_size / 2**20, score(lambda z: torch.from_numpy(se.run(None, {"x": z.numpy()})[0]), te, side))
    json.dump(rows, open(out / "optimize.json", "w"), indent=1); print("OPT_OK")


if __name__ == "__main__":
    main(*sys.argv[1:5])
