# Wall and floor segmentation, trained from scratch
One interior photo in, a wall mask and a floor mask out. **No pretrained weights of any kind are in the submitted models.**

**[Open the live demo](https://wall-floor.vercel.app)**: choose a photo or use the camera. Both models run inside the browser, so nothing is uploaded and no server is needed. The code is in [demo/](demo), and `demo/parity.py` checks it against the Python engine: at least 99.95% of pixels are the same on all 15 sample photos.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RonitKhanna333/wall-floor-segmentation/blob/main/notebook.ipynb)

![masks on photos the models never saw](results/final/samples.jpg)

## The idea: geometry as the teacher
A room is a set of planes, so rays and planes are enough to draw one, and the formula that draws a pixel also knows its label. The network first learns from 64,000 rooms drawn by equations (no 3D models, no stored pictures, 17 minutes), and only then from labelled photos.

## Result on 931 unseen ADE20K photos
| Model | Wall IoU | Floor IoU | mIoU |
|---|---|---|---|
| Superpixels + random forest | 0.401 | 0.378 | 0.390 |
| Equations only, no photo ever seen | 0.380 | 0.375 | 0.377 |
| First U-Net from scratch | 0.624 | 0.674 | 0.649 |
| **Small model, 2.6M parameters** | 0.678 | 0.724 | **0.701** |
| **Main model, best mode** | 0.757 | 0.801 | **0.779** |
| Comparison only: ImageNet encoder (ResNet-18, 12 epochs) | 0.721 | 0.770 | 0.745 |

On the 507 ordinary rooms (bedrooms, kitchens, offices and so on) the main model reaches 0.818. The ImageNet comparison was trained for less time on fewer photos, so that line compares whole recipes. With everything else equal and a short schedule, ImageNet weights are still the better start; see [RESULTS.md](RESULTS.md) for that test, speed, memory, limits and failure cases.

## Use it
```
pip install torch torchvision opencv-python-headless pillow pillow-heif onnxruntime
python research/engine.py weights/release/main.pt my_photos/ -o masks --mode best
```
JPEG, PNG, WebP and HEIC work, at any size and phone rotation. `main.onnx` and `small.onnx` run without PyTorch.

| 640 x 480 photo, everything included | RTX 4050 laptop | Ryzen 7 processor (ONNX) |
|---|---|---|
| Main model, best mode | 19 ms | 218 ms |
| Small model, fast mode | 12 ms | 20 ms |

## Files
- `notebook.ipynb`: the whole submission, runs from a fresh Colab runtime
- `research/`: room equations (`rooms.py`), network, training, engine, scoring; `src/`: the first round of models and the metrics
- `weights/release/`: trained weights; `samples/`: photos from Wikimedia Commons with credits
- To retrain: `setup/get_data.sh`, `research/prep_all.py`, `research/get_coco.py`, then the commands in the last part of the notebook

Datasets, libraries, papers and AI tools used are listed in [research/disclosure.md](research/disclosure.md).
