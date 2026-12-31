"""Builds ../notebook.ipynb and ../RESULTS.md. Code cells are copied from the tested files; numbers are read from result files.
python build.py RAW_BASE_URL"""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; P = H.parent; BASE = sys.argv[1] if len(sys.argv) > 1 else ""; cells = []
J = lambda p, d=None: json.loads((P / p).read_text()) if (P / p).exists() else d
F, SP, Z, SH = J("results/final/final.json", {}), J("results/final/speed.json", []), J("results/final/zero.json", {}), J("results/final/short.json", {})
f3 = lambda v: "-" if v is None else f"{v:.3f}"
def cell(kind, s): cells.append(dict(cell_type=kind, id=f"c{len(cells)}", metadata={}, source=s.strip("\n").splitlines(True)) | (dict(execution_count=None, outputs=[]) if kind == "code" else {}))
md = lambda s: cell("markdown", s); code = lambda s: cell("code", s)
def row(lab, k, bold=False):
    r = F.get(k)
    if not r: return ""
    t, l = r["test"], r["tilt"]; v = [t["wall_iou"], t["floor_iou"], t["miou"], t["wall_bf1"], t["floor_bf1"], (t.get("ordinary_rooms") or {}).get("miou"), l["miou"]]; b = "**" if bold else ""
    return f"| {b}{lab}{b} | " + " | ".join(f"{b}{f3(x)}{b}" for x in v) + " |\n"
def ci(b, a, s="test"):
    v = F.get("ci95", {}).get(f"{b} - {a} ({s})"); return "not measured" if not v else f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
n_ord = (F.get("main", {}).get("test", {}).get("ordinary_rooms") or {}).get("photos", "?")
RES = f"""### Test set: 931 ADE20K photos, scored once, after all choices were made on validation photos
| Model | Wall IoU | Floor IoU | mIoU | Wall BF1 | Floor BF1 | mIoU, {n_ord} ordinary rooms | mIoU, tilted photos |
|---|---|---|---|---|---|---|---|
{row("Superpixels + random forest", "classical")}{row("Equations only, no photo ever seen", "rooms")}{row("First U-Net, 12 epochs", "old_unet")}{row("First slim model, distilled", "old_slim")}{row("Main model, one pass at 512 px", "main", True)}{row("Main model, best mode (512 px + mirror image)", "main_best", True)}{row("Small model, one pass at 384 px", "small", True)}{row("Small model, best mode", "small_best")}{row("Comparison only: ImageNet encoder, 12 epochs", "old_imagenet")}
Differences in test mIoU with 95% intervals (2,000 resamplings of the same photos):
- Main model against our first slim model: {ci("main", "old_slim")}
- Main model against the ImageNet-encoder comparison: {ci("main", "old_imagenet")}
- Main model, best mode, against the ImageNet-encoder comparison: {ci("main_best", "old_imagenet")}
- Small model against our first slim model (same size): {ci("small", "old_slim")}

The ImageNet comparison trained on fewer photos and for less time than the main model, so those lines compare whole recipes, not only the starting weights. The next table is the controlled comparison.
"""
if SH:  # {label: [one result per random seed]}
    n = max(map(len, SH.values())); avg = lambda v, k: sum(q[k] for q in v) / len(v)
    RES += f"\n### Only the starting weights differ (same network, photos and 76,800 training crops; validation; {n} random seed{'s' if n > 1 else ''})\n| Start | Wall IoU | Floor IoU | mIoU | mIoU of each seed |\n|---|---|---|---|---|\n" + "".join(f"| {k} | {f3(avg(v, 'wall_iou'))} | {f3(avg(v, 'floor_iou'))} | **{f3(avg(v, 'miou'))}** | {', '.join(f3(q['miou']) for q in v)} |\n" for k, v in SH.items())
    RES += "\nImageNet weights are still the best start on a short schedule. The equations recover part of that gap without a single outside photo, and long training does the rest.\n"
if SP: RES += "\n### Speed and memory (whole path: resize, network, enlarge, clean up; 640 x 480 photo; median of 30)\n| Model | Runs on | Mode | Whole photo | Network, enlarging, class choice | File | Peak memory |\n|---|---|---|---|---|---|---|\n" + "".join(f"| {s['model']} | {s['device']} | {s['mode']} | {s['total']:.0f} ms | {s['network']:.0f} ms | {s['MB']:.1f} MB | {s['peak']} |\n" for s in SP)
OLD, SM = J("results/final/speed_before.json", []), J("results/final/same_masks.json", {})
if SP and OLD and SM:
    t = lambda L, m, d, o: next(s["total"] for s in L if s["model"] == m and d in s["device"] and s["mode"] == o); gp = "RTX"; cp = "Ryzen"
    row2 = lambda lab, a, b: f"| {lab} | {a:.0f} ms | **{b:.0f} ms** | {a / b:.1f}x |\n"
    RES += "\n### Engine optimisation: same weights, before and after\n| Whole photo, 640 x 480 | Before | After | Faster |\n|---|---|---|---|\n" + row2("Main, best mode, graphics card", t(OLD, "Main", gp, "best"), t(SP, "Main", gp, "best")) + row2("Main, balanced mode, graphics card", t(OLD, "Main", gp, "balanced"), t(SP, "Main", gp, "balanced")) + row2("Main, best mode, processor (now ONNX)", t(OLD, "Main", cp, "best"), t(SP, "Main, ONNX", cp, "best")) + row2("Small, fast mode, processor (ONNX)", t(OLD, "Small, ONNX", cp, "fast"), t(SP, "Small, ONNX", cp, "fast"))
    RES += f"""
What changed:
1. **Measured first.** On the graphics card up to half the time of a single pass went into simple steps *after* the network: picking the best class, the confidence and the contrast check.
2. Enlarging the scores and picking the class now happen on the graphics card, so only the finished label map travels back.
3. Photo and mirror image run as one batch. The network runs in 16-bit floats.
4. On a processor, OpenCV comparisons replace numpy's argmax, and the main model runs in ONNX Runtime. ONNX needs fixed-size pooling, so the pyramid pooling is written as running sums: the mean of a block is a difference of two sums, for any picture size.
5. ONNX files store 16-bit weights, half the size.
6. ONNX Runtime gets one thread per physical core. With its automatic setting the main model jumped between about 220 and 365 ms from one start to the next; now it stays at about 220 ms.

**Same masks?** On 931 validation photos the new engine agrees with the old one on {100 * SM["new main.pt"]["same_pixels"]:.3f}% of pixels (PyTorch) and {100 * SM["new main.onnx"]["same_pixels"]:.3f}% (ONNX); mIoU is {SM["old main.pt"]["miou"]:.3f} before and {SM["new main.pt"]["miou"]:.3f} after. The test set was not scored again.
"""
RES += (H / "lessons.md").read_text() if (H / "lessons.md").exists() else ""
(P / "RESULTS.md").write_text("# Results\n" + RES)

md("""# Wall and floor segmentation, trained from scratch
**One interior photo in, a wall mask and a floor mask out.** Every segmentation weight starts from random numbers. No pretrained model of any kind is part of the submission.

**The idea: let geometry be the teacher.** Before the network sees a single photo, it learns from rooms drawn by equations. The formula that draws a pixel also knows its label, so the labels are exact and free. Then it learns from labelled photos.

**Runtime > Run all** works on a free CPU runtime. To try your own photos, use the upload cell in part 4.""")
code(f"""BASE = "{BASE}"   # our public files: trained weights and sample photos
TRAIN = False       # True repeats the whole training (needs a graphics card and about 9 hours)
!pip -q install pillow-heif onnxruntime
import os, sys, json, glob, time, urllib.request
os.makedirs("src", exist_ok=True); os.makedirs("samples", exist_ok=True); sys.path.insert(0, "src")
def get(name, to=None):
    to = to or name
    if not os.path.exists(to): urllib.request.urlretrieve(f"{{BASE}}/{{name}}", to)
    return to
for f in ("main.pt", "main.onnx", "small.pt", "small.onnx", "rooms.pt"): get("weights/release/" + f, f)
for c in json.load(open(get("samples/credits.json", "samples/credits.json"))): get("samples/" + c["file"], "samples/" + c["file"])
print("ready")""")
md(r"""## 1. The problem and the maths
**Formulation.** Each visible pixel is *wall*, *floor* or *other*, never two at once, so this is a 3-class softmax. Windows, doors, pictures, furniture and rugs are *other*. Unlabelled pixels are ignored.

**A room as an equation.** With camera matrix $K$ and rotation $R$, pixel $p$ looks along $r = RK^{-1}p$. Inside a box-shaped room the surface you see is where the ray *leaves* the box:
$$t^* = \min_{n\cdot r>0}\frac{d_n-n\cdot o}{n\cdot r},\qquad X=o+t^*r .$$
The winning face says wall, floor or ceiling. Furniture is a turned box (slab test) or an ellipsoid (a quadratic in $t$); it covers the room where its $t$ is smaller. The same formula gives the surface normal $n$ and depth $t^*$, and the network learns those too.
Brightness follows Lambert, $\sum_l I_l\max(0,n\cdot\ell)/(1+c\,d^2)$, and patterns are planks, tiles, stripes and $1/f$ noise. **Any surface may get any pattern**, so texture alone cannot give the answer; the shape of the room must.

**Loss on photos.** $L = CE_3 + \tfrac14\sum_{c}(1-D_c) + 0.4\,CE_{150} + 0.2\,CE'_{150}$, with $D=\frac{2|A\cap B|}{|A|+|B|}$ and $IoU=\frac{D}{2-D}$. The gradient of cross-entropy is $p_c-[c=y]$: steady for every pixel. Dice looks at the overlap of a whole region, so small regions count too. The two 150-class terms are helper heads: naming beds, curtains and tables teaches the network what "other" is made of. They are removed after training and cost nothing.

**Small model.** Distillation: $4\,KL\big(\sigma(z_T/2)\,\|\,\sigma(z_S/2)\big)$ against our own main model, plus the true labels.

**Why IoU and boundary F1.** Pixel accuracy flatters large classes. IoU punishes both missed and invented area. Boundary F1 (3 px) shows ragged edges, which IoU hardly notices.""")
md("## 2. The code\nThese cells are the tested files, unchanged. First the room equations.")
def wf(name, src): code(f"%%writefile src/{name}.py\n" + Path(src).read_text())
wf("rooms", H / "rooms.py")
code("""import torch, numpy as np, matplotlib.pyplot as plt
from rooms import make
g = torch.Generator().manual_seed(5); im, lab, nor, inv = make(4, 256, g)
pal = np.array([[70, 70, 70], [66, 135, 245], [245, 150, 40], [200, 240, 200], [200, 60, 200], [240, 230, 60], [120, 20, 20]], np.uint8)
fig, ax = plt.subplots(3, 4, figsize=(14, 10.5))
for i in range(4):
    for a, v, t in zip(ax[:, i], (im[i].byte().permute(1, 2, 0).numpy(), pal[lab[i].numpy()], (nor[i].permute(1, 2, 0).numpy() + 1) / 2), ("drawn by equations", "exact label", "exact surface direction")): a.imshow(v); a.set_title(t); a.axis("off")
plt.show()""")
wf("model", P / "src/model.py"); wf("metrics", P / "src/metrics.py"); wf("net", H / "net.py")
md("**The engine** reads any photo (JPEG, PNG, HEIC, WebP; phone rotation, transparency, 16 bit), keeps its shape, enlarges the scores instead of the labels so edges stay smooth, and says when it is unsure.")
wf("engine", H / "engine.py")
md("**Training code**: first equations, then photos, then the small model.")
wf("pretrain", H / "pretrain.py"); wf("fit", H / "fit.py"); wf("distill", H / "distill.py")
md("## 3. Before the first photo\nThis network has seen **only equations**: no photo, no human label. Below it meets real rooms for the first time.")
code("""import cv2
from net import Net
from engine import Engine, read, MU, SD
blind = Net(11, helpers=0); blind.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in torch.load("rooms.pt", map_location="cpu").items()}); blind.eval()
def blind_masks(rgb):
    h, w = rgb.shape[:2]; s = 256 / max(h, w); x = cv2.resize(rgb, (round(w * s) // 32 * 32, round(h * s) // 32 * 32), interpolation=cv2.INTER_AREA)
    with torch.inference_mode(): c = blind(torch.from_numpy(((x - MU) / SD).transpose(2, 0, 1)[None].astype(np.float32)))[0, :7].argmax(0).numpy()
    return cv2.resize(c.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
def tint(rgb, c):
    o = rgb.copy()
    for k, q in ((1, (66, 135, 245)), (2, (245, 150, 40))): o[c == k] = (.5 * o[c == k] + .5 * np.array(q)).astype(np.uint8)
    return o
P4 = sorted(glob.glob("samples/*.jpg"))[4:8]; fig, ax = plt.subplots(1, 4, figsize=(20, 5))
for a, p in zip(ax, P4): r = read(p); a.imshow(tint(r, blind_masks(r))); a.axis("off")
plt.suptitle("equations only: blue = wall, orange = floor"); plt.show()""")
md("## 4. Wall and floor masks\n**Photos the model has never seen.** Six rooms picked from our 15 sample photos to show the model at its best. None of them was used for training or for choosing a model. They come from Wikimedia Commons (credits at the end). Failure cases are in part 6.")
code("""engine = Engine("main.pt" if torch.cuda.is_available() else "main.onnx")   # same masks; without a graphics card ONNX is quicker and needs less memory
def show(src, name="", mode=None):
    r = engine(src, mode); fig, ax = plt.subplots(1, 4, figsize=(20, 5))
    for a, v, t in zip(ax, (r.rgb, r.wall, r.floor, r.overlay()), ("photo", "wall mask", "floor mask", "overlay")): a.imshow(v, cmap="gray"); a.set_title(t); a.axis("off")
    plt.suptitle(f"{name}: {r.ms['total']:.0f} ms, confidence {r.confidence:.2f} " + "; ".join(r.notes)); plt.show(); return r
os.makedirs("masks", exist_ok=True)
for n in ("livingb_3", "living_3", "hotelb_1", "classroom_4", "living_2", "corridor_1"):
    r = show(f"samples/{n}.jpg", n, "best")
    for k in ("wall", "floor"): cv2.imwrite(f"masks/{n}_{k}.png", getattr(r, k).astype(np.uint8) * 255)""")
md("### Try your own photo\nAny size and type. `mode` can be `fast`, `balanced` or `best`. Without an upload the cell does nothing.")
code("""UPLOAD = False   #@param {type:"boolean"}
MODE = "best"    #@param ["fast", "balanced", "best"]
if UPLOAD:
    from google.colab import files
    for name, data in files.upload().items():
        try: show(data, name, MODE)
        except ValueError as e: print(name, "-", e)""")
md("## 5. Speed and memory on this machine")
code("""import resource
r = read(sorted(glob.glob("samples/*.jpg"))[0]); r = cv2.resize(r, (640, 480)); print("graphics card:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
for f in ("main.pt", "main.onnx", "small.pt", "small.onnx"):
    e = Engine(f)
    for m in ("fast", "balanced", "best"):
        t = [e(r, m).ms for _ in range(8)][2:]; print(f"{f:11s} {m:9s} whole photo {np.median([q['total'] for q in t]):7.1f} ms   network {np.median([q['network'] for q in t]):7.1f} ms   file {os.path.getsize(f)/1e6:5.1f} MB")
print("peak memory of this whole session: %.0f MB" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))""")
md("## 6. Results, lessons and failure cases\n" + RES)
if BASE: md(f"### Worst cases\nPhoto, human label, our mask. These are the lowest-scoring test photos that contain both wall and floor.\n\n![worst cases]({BASE}/results/final/worst.jpg)\n\n### Worst cases among ordinary rooms\nBedrooms, living rooms, kitchens, offices and similar.\n\n![worst ordinary rooms]({BASE}/results/final/worst_rooms.jpg)")
md("## 7. Repeat the training\nOff by default. `setup/get_data.sh`, `research/prep_all.py` and `research/get_coco.py` in the repository download and prepare ADE20K and the indoor part of COCO first.")
code("""if TRAIN:
    !python src/pretrain.py rooms.pt 64000
    !python src/fit.py --out runs/main --init rooms.pt --coco 1 --epochs 100
    !python src/fit.py --out runs/large --cont runs/main/best.pt --coco 1 --epochs 16 --size 448 --bs 12 --lr 2.5e-4 --side 512 --every 4
    !python src/distill.py --teacher runs/main/best.pt --out runs/small""")
cr = J("samples/credits.json", []); md("## 8. Disclosure\n" + ((H / "disclosure.md").read_text() if (H / "disclosure.md").exists() else "") + "\n**Sample photos (Wikimedia Commons)**\n" + "".join(f"- `{c['file']}`: [{c['title'][5:]}]({c['page']}), {c['author']}, {c['licence']}\n" for c in cr))
json.dump(dict(nbformat=4, nbformat_minor=5, metadata=dict(colab=dict(provenance=[]), kernelspec=dict(name="python3", display_name="Python 3")), cells=cells), open(P / "notebook.ipynb", "w"), indent=1); print("cells", len(cells))
