"""One network for every experiment: ResNet-34 layout + U-Net decoder, ALWAYS created with random weights.
Only `imagenet=True` (used for the comparison, never for the submission) loads outside weights."""
import sys
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model import Decoder, cbr

class Ctx(nn.Module):
    """Pyramid pooling (averages over 1, 2, 3 and 6 parts of the picture) + dilated convolutions: a blank patch is named from its room."""
    def __init__(s, c, o):
        super().__init__(); q = o // 4
        s.p = nn.ModuleList([nn.Sequential(nn.Conv2d(c, q, 1), nn.ReLU(True)) for _ in range(4)]); s.d = nn.ModuleList([cbr(c, q, 1), cbr(c, q, 3, 1, 2), cbr(c, q, 3, 1, 4)]); s.out = nn.Sequential(cbr(7 * q, o, 1), nn.Dropout2d(.1))
    def forward(s, x):
        h = x.shape[2:]; P = [F.interpolate(m(F.adaptive_avg_pool2d(x, k)), size=h, mode="bilinear", align_corners=False) for m, k in zip(s.p, (1, 2, 3, 6))]
        return s.out(torch.cat([m(x) for m in s.d] + P, 1))

class Net(nn.Module):
    """Main output: `classes` scores at full size. While training, two helper heads name all 150 ADE20K classes
    (quarter size in the decoder, sixteenth size in the encoder); they are dropped afterwards and cost nothing at run time."""
    def __init__(s, classes=3, imagenet=False, arch="resnet34", helpers=150):
        super().__init__(); import torchvision.models as M
        r = getattr(M, arch)(weights="IMAGENET1K_V1" if imagenet else None)
        s.enc = nn.ModuleList([nn.Sequential(r.conv1, r.bn1, r.relu), nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        s.dec = Decoder((64, 64, 128, 256, 512), dec=(256, 128, 96, 64), mid=384, classes=classes); s.dec.ctx = Ctx(512, 384)
        s.help = nn.ModuleList([nn.Conv2d(96, helpers, 1), nn.Conv2d(256, helpers, 1)]) if helpers else None
    def forward(s, x):
        f, z = [], x
        for m in s.enc: z = m(z); f.append(z)
        y = s.dec.ctx(f[-1])
        for i, (m, e) in enumerate(zip(s.dec.up, f[-2::-1])):
            y = m(torch.cat([F.interpolate(y, size=e.shape[2:], mode="bilinear", align_corners=False), e], 1))
            if i == 2: q = y
        y = F.interpolate(s.dec.head(y), size=x.shape[2:], mode="bilinear", align_corners=False)
        return (y, s.help[0](q), s.help[1](f[3])) if s.training and s.help is not None else y

class Small(nn.Module):
    """The fast model: the slim U-Net of section 2 (2.6M parameters), photo only, no tilt channel."""
    def __init__(s, classes=3):
        super().__init__(); from model import UNet
        s.n = UNet(3, (16, 32, 64, 128, 192), dec=(96, 64, 40, 24), mid=128, classes=classes)
    def forward(s, x): return s.n(x)

def load(path):
    """Our weights file -> network for prediction (helper heads dropped)."""
    s = torch.load(path, map_location="cpu", weights_only=True); a = s.get("args", {}).get("arch", "resnet34"); n = Small() if a == "small" else Net(3, arch=a, helpers=0)
    n.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in s["net"].items() if not k.startswith("help")}); return n.eval()
