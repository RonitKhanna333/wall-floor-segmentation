"""One photo in, wall and floor masks out at the photo's own size."""
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).parent))
from data import to_input, y_map
from geometry import calibrate, elevation_map, estimate_up
from model import build


def load_model(path, dev=None):
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    s = torch.load(path, map_location="cpu", weights_only=True)
    net = build(s["arch"], s["geom"], pretrained=False, classes=s["net"]["dec.head.weight"].shape[0])
    net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in s["net"].items()})
    net.geom = s["geom"]; return net.to(dev).eval()


def drop_high_floor(c, alt, elev, margin=.052):
    """Horizon rule on the finished mask: a connected floor region lying mostly above the horizon cannot be a level
    floor, so it takes its next best class. Whole regions only, so real floor is not trimmed. Rule and margin
    (sin 3 deg) were chosen on validation photos (setup/horizon_fix.py)."""
    n, l = cv2.connectedComponents((c == 2).astype(np.uint8)); a = np.bincount(l.ravel(), minlength=n)
    bad = np.bincount(l[elev > margin], minlength=n) > .5 * a; bad[0] = False
    return np.where(bad[l], alt, c)


@torch.inference_mode()
def segment(net, rgb, long=384, fp16=True):
    """rgb: H x W x 3 uint8. Returns dict(wall, floor: bool masks, prob: classes x H x W, up, lines)."""
    dev = next(net.parameters()).device.type; H, W = rgb.shape[:2]; s = long / max(H, W); h, w = round(H * s), round(W * s)
    im = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    up, n = estimate_up(rgb); up = calibrate(up)
    extra = {"none": None, "y": y_map(h, w), "elev": elevation_map(h, w, up)}[net.geom]
    x = F.pad(to_input(im, extra)[None].to(dev), (0, -w % 32, 0, -h % 32), mode="replicate")
    with torch.autocast(dev, enabled=dev == "cuda" and fp16): z = net(x)
    # Enlarge the scores, not the labels: edges stay smooth at full size.
    p = F.interpolate(z[..., :h, :w].float(), size=(H, W), mode="bilinear", align_corners=False)[0].softmax(0).cpu().numpy()
    c = drop_high_floor(p.argmax(0), np.where((np.arange(len(p)) == 2)[:, None, None], -1, p).argmax(0), elevation_map(H, W, up)); return dict(wall=c == 1, floor=c == 2, prob=p, up=up, lines=n)


def overlay(rgb, wall, floor, a=.55):
    o = rgb.astype(np.float32)
    for m, c in ((wall, (66, 135, 245)), (floor, (245, 150, 40))): o[m] = (1 - a) * o[m] + a * np.array(c)
    return o.astype(np.uint8)


if __name__ == "__main__":  # python src/predict.py weights.pt photo.jpg out_folder
    net = load_model(sys.argv[1]); p = Path(sys.argv[2]); o = Path(sys.argv[3]); o.mkdir(parents=True, exist_ok=True)
    im = cv2.imread(str(p))[..., ::-1].copy(); r = segment(net, im)
    for k in ("wall", "floor"): cv2.imwrite(str(o / f"{p.stem}_{k}.png"), r[k].astype(np.uint8) * 255)
    cv2.imwrite(str(o / f"{p.stem}_overlay.jpg"), overlay(im, r["wall"], r["floor"])[..., ::-1])
