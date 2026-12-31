"""Our U-Net (random initial weights), and the same decoder on an ImageNet CLASSIFICATION encoder."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def cbr(i, o, k=3, s=1, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, d * (k // 2), dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))


class Res(nn.Module):
    """Two 3x3 convolutions plus a shortcut, so gradients reach early layers directly."""
    def __init__(self, i, o, s=1):
        super().__init__()
        self.a = cbr(i, o, 3, s); self.b = nn.Sequential(nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
        self.skip = nn.Identity() if i == o and s == 1 else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x): return F.relu(self.b(self.a(x)) + self.skip(x))


class Context(nn.Module):
    """Dilated convolutions and a global average: a blank wall patch can only be named from the room around it."""
    def __init__(self, c, o):
        super().__init__()
        self.b = nn.ModuleList([cbr(c, o // 4, 1), cbr(c, o // 4, 3, 1, 2), cbr(c, o // 4, 3, 1, 4)])
        self.g = nn.Sequential(nn.Conv2d(c, o // 4, 1), nn.ReLU(True)); self.out = nn.Sequential(cbr(o // 4 * 4, o, 1), nn.Dropout2d(.1))

    def forward(self, x):
        g = self.g(x.mean((2, 3), keepdim=True)).expand(-1, -1, *x.shape[2:])
        return self.out(torch.cat([m(x) for m in self.b] + [g], 1))


class Decoder(nn.Module):
    def __init__(self, enc, dec=(192, 128, 80, 48), mid=256, classes=3):
        super().__init__()
        self.ctx = Context(enc[-1], mid); self.up = nn.ModuleList(); c = mid
        for e, d in zip(enc[-2::-1], dec): self.up.append(nn.Sequential(cbr(c + e, d), cbr(d, d))); c = d
        self.head = nn.Conv2d(c, classes, 1)

    def forward(self, fs, size):
        x = self.ctx(fs[-1])
        for m, f in zip(self.up, fs[-2::-1]):
            x = m(torch.cat([F.interpolate(x, size=f.shape[2:], mode="bilinear", align_corners=False), f], 1))
        return F.interpolate(self.head(x), size=size, mode="bilinear", align_corners=False)


class UNet(nn.Module):
    def __init__(self, ch=3, w=(32, 64, 128, 256, 384), **dec):
        super().__init__()
        self.enc = nn.ModuleList([nn.Sequential(cbr(ch, w[0], 3, 2), Res(w[0], w[0]))] +
                                 [nn.Sequential(Res(a, b, 2), Res(b, b)) for a, b in zip(w, w[1:])])
        self.dec = Decoder(w, **dec)

    def forward(self, x):
        fs, z = [], x
        for m in self.enc: z = m(z); fs.append(z)
        return self.dec(fs, x.shape[2:])


class ResNetUNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights
        r = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.enc = nn.ModuleList([nn.Sequential(r.conv1, r.bn1, r.relu), nn.Sequential(r.maxpool, r.layer1), r.layer2, r.layer3, r.layer4])
        self.dec = Decoder((64, 64, 128, 256, 512))

    forward = UNet.forward


def build(arch, geom, pretrained=True, classes=3):
    if arch == "r18":
        assert geom == "none" and classes == 3; return ResNetUNet(pretrained)
    ch = 3 if geom == "none" else 4
    if arch == "slim": return UNet(ch, (16, 32, 64, 128, 192), dec=(96, 64, 40, 24), mid=128, classes=classes)
    return UNet(ch, classes=classes)
