import cv2
import numpy as np

K3 = np.ones((3, 3), np.uint8)


def image_stats(pred, lab, tol=3):
    """Per class (wall, floor): intersection, union, then boundary matches and lengths. Unlabelled pixels are ignored."""
    ok = lab != 255; out = []
    near_void = cv2.dilate((~ok).astype(np.uint8), K3) > 0
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1,) * 2)
    for c in (1, 2):
        p, g = (pred == c) & ok, (lab == c) & ok
        eb = [(m.astype(np.uint8) - cv2.erode(m.astype(np.uint8), K3, borderValue=1, borderType=cv2.BORDER_CONSTANT) > 0) & ~near_void for m in (p, g)]
        db = [cv2.dilate(e.astype(np.uint8), disk) > 0 for e in eb]
        out.append([(p & g).sum(), (p | g).sum(), (eb[0] & db[1]).sum(), eb[0].sum(), (eb[1] & db[0]).sum(), eb[1].sum()])
    return np.array(out, np.float64)


def summary(S):
    """S: images x 2 x 6. Counts are pooled over the dataset before dividing."""
    t = S.sum(0); iou = t[:, 0] / np.maximum(t[:, 1], 1)
    pr, rc = t[:, 2] / np.maximum(t[:, 3], 1), t[:, 4] / np.maximum(t[:, 5], 1); bf = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return dict(wall_iou=iou[0], floor_iou=iou[1], miou=iou.mean(), wall_bf1=bf[0], floor_bf1=bf[1])


def paired_ci(A, B, n=2000, seed=0):
    """95% interval of mIoU(B) - mIoU(A), resampling the same images for both models."""
    rng = np.random.default_rng(seed); d = []
    for _ in range(n):
        i = rng.integers(0, len(A), len(A)); a, b = A[i, :, :2].sum(0), B[i, :, :2].sum(0)
        d.append((b[:, 0] / b[:, 1]).mean() - (a[:, 0] / a[:, 1]).mean())
    return np.percentile(d, [2.5, 97.5])
