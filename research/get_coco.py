"""More labelled rooms: indoor photos of COCO 2017 (train), labels from COCO-Stuff turned into wall / floor / neither.
A photo counts as indoor if wall + floor + ceiling cover over 25%, both wall and floor or a ceiling are visible, and outdoor stuff covers under 1%.
python get_coco.py maps.zip OUT HOW_MANY"""
import io, json, sys, time, urllib.request, zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
names = {int(a): b.strip() for a, b in (l.split(":") for l in open(Path(__file__).parent / "coco_labels.txt").read().splitlines() if ":" in l)} if __name__ == "__main__" else {}
LW, LF, LC = list(range(170, 177)), [100] + list(range(113, 118)), [101, 102]; Z = None
OUTN = ("sky-other", "clouds", "grass", "tree", "road", "building-other", "bush", "sea", "sand", "snow", "dirt", "pavement", "playingfield", "mountain", "hill", "river", "house", "skyscraper", "gravel", "railroad", "ground-other", "fog", "bridge", "platform")
def share(a):
    global Z
    p, n, bad = a; Z = Z or zipfile.ZipFile(p); m = cv2.imdecode(np.frombuffer(Z.read(n), np.uint8), 0); c = np.bincount(m.ravel(), minlength=256) / m.size; return c[LW].sum(), c[LF].sum(), c[LC].sum(), c[bad].sum(), c[255]
if __name__ == "__main__":
    p, out, N = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]); (out / "coco").mkdir(parents=True, exist_ok=True); bad = [k - 1 for k, v in names.items() if v in OUTN]; print("outdoor ids", len(bad)); assert names[171] == "wall-brick" and names[115] == "floor-other"
    n = sorted(i for i in zipfile.ZipFile(p).namelist() if i.startswith("train2017/") and i.endswith(".png"))
    with ProcessPoolExecutor(5) as ex: S = np.array(list(ex.map(share, [(p, i, bad) for i in n], chunksize=200)))
    w, f, c, o, u = S.T; keep = np.where((w + f + c > .25) & (o < .01) & (u < .25) & (w > .03) & ((f > .02) | (c > .02)))[0]; print("indoor photos", len(keep), "of", len(n), flush=True)
    r = np.random.default_rng(0); keep = sorted(keep, key=lambda i: -(min(f[i], .25) + min(w[i], .3) + min(c[i], .1) + r.uniform(0, .15)))[:N]; L = np.full(256, 202, np.uint8); L[LW] = 200; L[LF] = 201; L[255] = 255; Zp = zipfile.ZipFile(p); import threading; lk = threading.Lock()
    def get(i):
        q = Path(n[i]).stem; t = out / "coco" / q
        if t.with_suffix(".png").exists(): return q
        for k in range(4):
            try:
                b = urllib.request.urlopen(f"http://images.cocodataset.org/train2017/{q}.jpg", timeout=30).read(); im = cv2.imdecode(np.frombuffer(b, np.uint8), 1)
                with lk: m = Zp.read(n[i])
                m = cv2.imdecode(np.frombuffer(m, np.uint8), 0); h, w_ = m.shape; assert im.shape[:2] == m.shape; s = 448 / max(h, w_); z = (round(w_ * s), round(h * s))
                cv2.imwrite(f"{t}.jpg", cv2.resize(im, z, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 87]); cv2.imwrite(f"{t}.png", cv2.resize(L[m], z, interpolation=cv2.INTER_NEAREST)); return q
            except Exception as e: time.sleep(2 * k + 1)
        return None
    t0 = time.time(); R = []
    with ThreadPoolExecutor(24) as ex:
        for k, q in enumerate(ex.map(get, keep)):
            if q: R.append(q)
            if (k + 1) % 2000 == 0: print(k + 1, len(R), round(time.time() - t0), "s", flush=True)
    json.dump(R, open(out / "coco.json", "w")); print("COCO_OK", len(R))
