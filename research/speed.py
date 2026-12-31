"""Whole-path speed and peak memory, one fresh process per line. python speed.py  -> ../results/final/speed.json"""
import json, os, subprocess, sys
from pathlib import Path
P = Path(__file__).resolve().parent.parent; W = P / "weights/release"
if len(sys.argv) > 1:
    f, dev, mode = sys.argv[1:4]; import resource, cv2, numpy as np; from engine import Engine, read
    im = cv2.resize(read(P / "samples/bedroom_2.jpg"), (640, 480), interpolation=cv2.INTER_AREA); e = Engine(W / f, dev); [e(im, mode) for _ in range(5)]
    T = [e(im, mode).ms for _ in range(30)]; m = {k: float(np.median([t[k] for t in T])) for k in ("total", "network")}
    if dev == "cuda": import torch; pk = f"{torch.cuda.max_memory_allocated() / 1e6:.0f} MB graphics memory"
    else: pk = f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB RAM (whole process)"
    print(json.dumps(m | dict(peak=pk, MB=(W / f).stat().st_size / 1e6)))
else:
    import torch; R = []; cpu = next(l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l)
    for f, n in (("main.pt", "Main"), ("small.pt", "Small"), ("main.onnx", "Main, ONNX"), ("small.onnx", "Small, ONNX")):
        for dev in ("cuda", "cpu"):
            if dev == "cuda" and (f.endswith("onnx") or not torch.cuda.is_available()): continue
            for mode in ("fast", "balanced", "best"):
                r = json.loads(subprocess.run([sys.executable, __file__, f, dev, mode], capture_output=True, text=True, check=True).stdout.splitlines()[-1]); R.append(dict(model=n, device=torch.cuda.get_device_name(0) if dev == "cuda" else cpu, mode=mode, **r)); print(R[-1], flush=True)
    (P / "results/final").mkdir(parents=True, exist_ok=True); json.dump(R, open(P / "results/final/speed.json", "w"), indent=1); print("SPEED_OK")
