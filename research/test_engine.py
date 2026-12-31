"""python test_engine.py MODEL : awkward pictures the engine must survive."""
import io, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from engine import Engine, read, islands
e = Engine(sys.argv[1], device="cpu"); r = np.random.default_rng(0); ok = 0
base = (np.linspace(0, 255, 300)[:, None, None] * np.ones((1, 400, 3)) * .8 + r.uniform(0, 50, (300, 400, 3))).astype(np.uint8); im = Image.fromarray(base)
def chk(n, src, shape):
    global ok; q = e(src); assert q.wall.shape == shape == q.floor.shape, (n, q.wall.shape); assert not (q.wall & q.floor).any(); q.overlay(); ok += 1; print("ok", n, round(q.ms["total"]), "ms", *q.notes)
def enc(i, f, **k): b = io.BytesIO(); i.save(b, f, **k); return b.getvalue()
chk("array", base, (300, 400)); chk("jpeg", enc(im, "JPEG"), (300, 400)); chk("grey", enc(im.convert("L"), "PNG"), (300, 400)); chk("cmyk", enc(im.convert("CMYK"), "JPEG"), (300, 400)); chk("webp", enc(im, "WEBP"), (300, 400))
chk("transparent", enc(im.convert("RGBA"), "PNG"), (300, 400)); chk("palette", enc(im.convert("P"), "PNG"), (300, 400)); chk("16 bit", enc(Image.fromarray((base[..., 0].astype(np.uint16) * 256)), "PNG"), (300, 400))
x = Image.Exif(); x[274] = 6; chk("phone rotated", enc(im, "JPEG", exif=x), (400, 300)); chk("12 megapixels", np.tile(base, (10, 10, 1)), (3000, 4000)); chk("panorama", np.tile(base, (1, 8, 1)), (300, 3200)); chk("tiny", base[:40, :50], (40, 50)); chk("black", base * 0, (300, 400)); chk("float 0..1", base / 255., (300, 400))
for n, b in (("not a picture", b"hello"), ("empty", b""), ("3 pixels", base[:3, :3])):
    try: e(b); raise SystemExit(f"accepted {n}")
    except ValueError as v: ok += 1; print("ok refused", n, "-", str(v)[:60])
c = np.ones((100, 100), np.uint8); c[50, 50] = 2; assert (islands(c, .001) == 1).all(); print("ENGINE_OK", ok)
