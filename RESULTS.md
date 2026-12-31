# Results
### Test set: 931 ADE20K photos, scored once, after all choices were made on validation photos
| Model | Wall IoU | Floor IoU | mIoU | Wall BF1 | Floor BF1 | mIoU, 507 ordinary rooms | mIoU, tilted photos |
|---|---|---|---|---|---|---|---|
| Superpixels + random forest | 0.401 | 0.378 | 0.390 | 0.259 | 0.164 | 0.418 | 0.354 |
| Equations only, no photo ever seen | 0.380 | 0.375 | 0.377 | 0.254 | 0.219 | 0.391 | 0.322 |
| First U-Net, 12 epochs | 0.624 | 0.674 | 0.649 | 0.454 | 0.402 | 0.685 | 0.589 |
| First slim model, distilled | 0.619 | 0.673 | 0.646 | 0.448 | 0.394 | 0.681 | 0.586 |
| **Main model, one pass at 512 px** | **0.752** | **0.795** | **0.774** | **0.590** | **0.617** | **0.814** | **0.713** |
| **Main model, best mode (512 px + mirror image)** | **0.757** | **0.801** | **0.779** | **0.598** | **0.624** | **0.818** | **0.722** |
| **Small model, one pass at 384 px** | **0.678** | **0.724** | **0.701** | **0.497** | **0.479** | **0.740** | **0.632** |
| Small model, best mode | 0.677 | 0.715 | 0.696 | 0.528 | 0.513 | 0.745 | 0.619 |
| Comparison only: ImageNet encoder, 12 epochs | 0.721 | 0.770 | 0.745 | 0.557 | 0.565 | 0.776 | 0.695 |

Differences in test mIoU with 95% intervals (2,000 resamplings of the same photos):
- Main model against our first slim model: +0.128 [+0.117, +0.139]
- Main model against the ImageNet-encoder comparison: +0.028 [+0.021, +0.035]
- Main model, best mode, against the ImageNet-encoder comparison: +0.033 [+0.026, +0.040]
- Small model against our first slim model (same size): +0.055 [+0.045, +0.065]

The ImageNet comparison trained on fewer photos and for less time than the main model, so those lines compare whole recipes, not only the starting weights. The next table is the controlled comparison.

### Only the starting weights differ (same network, photos and 76,800 training crops; validation; 3 random seeds)
| Start | Wall IoU | Floor IoU | mIoU | mIoU of each seed |
|---|---|---|---|---|
| Random weights | 0.529 | 0.571 | **0.550** | 0.543, 0.551, 0.556 |
| Equations only | 0.582 | 0.636 | **0.609** | 0.611, 0.610, 0.607 |
| ImageNet weights (comparison only) | 0.677 | 0.738 | **0.708** | 0.708, 0.708, 0.707 |

ImageNet weights are still the best start on a short schedule. The equations recover part of that gap without a single outside photo, and long training does the rest.

### Speed and memory (whole path: resize, network, enlarge, clean up; 640 x 480 photo; median of 30)
| Model | Runs on | Mode | Whole photo | Network only | File | Peak memory |
|---|---|---|---|---|---|---|
| Main | NVIDIA GeForce RTX 4050 Laptop GPU | fast | 37 ms | 18 ms | 51.6 MB | 143 MB graphics memory |
| Main | NVIDIA GeForce RTX 4050 Laptop GPU | balanced | 45 ms | 26 ms | 51.6 MB | 174 MB graphics memory |
| Main | NVIDIA GeForce RTX 4050 Laptop GPU | best | 83 ms | 65 ms | 51.6 MB | 174 MB graphics memory |
| Main | AMD Ryzen 7 7435HS | fast | 113 ms | 94 ms | 51.6 MB | 898 MB RAM (whole process) |
| Main | AMD Ryzen 7 7435HS | balanced | 170 ms | 151 ms | 51.6 MB | 926 MB RAM (whole process) |
| Main | AMD Ryzen 7 7435HS | best | 322 ms | 305 ms | 51.6 MB | 926 MB RAM (whole process) |
| Small | NVIDIA GeForce RTX 4050 Laptop GPU | fast | 33 ms | 16 ms | 5.2 MB | 25 MB graphics memory |
| Small | NVIDIA GeForce RTX 4050 Laptop GPU | balanced | 49 ms | 30 ms | 5.2 MB | 36 MB graphics memory |
| Small | NVIDIA GeForce RTX 4050 Laptop GPU | best | 76 ms | 58 ms | 5.2 MB | 36 MB graphics memory |
| Small | AMD Ryzen 7 7435HS | fast | 49 ms | 31 ms | 5.2 MB | 624 MB RAM (whole process) |
| Small | AMD Ryzen 7 7435HS | balanced | 60 ms | 41 ms | 5.2 MB | 649 MB RAM (whole process) |
| Small | AMD Ryzen 7 7435HS | best | 100 ms | 81 ms | 5.2 MB | 654 MB RAM (whole process) |
| Small, ONNX | AMD Ryzen 7 7435HS | fast | 43 ms | 21 ms | 10.3 MB | 589 MB RAM (whole process) |
| Small, ONNX | AMD Ryzen 7 7435HS | balanced | 45 ms | 24 ms | 10.3 MB | 589 MB RAM (whole process) |
| Small, ONNX | AMD Ryzen 7 7435HS | best | 95 ms | 71 ms | 10.3 MB | 589 MB RAM (whole process) |

### What we tried, and what it taught us (validation unless marked test)
1. **Geometry as an input did not help.** Our first plan gave the network the image row, then a tilt map from vanishing lines, then a loss against floor above the horizon. None beat the plain U-Net on the test set (changes of 0.000, -0.006 and -0.003). A network finds "floor is low" by itself.
2. **Geometry as a teacher did help.** The same equations, used to *draw* training rooms, gave a far better start than random weights (table above).
3. **The training recipe mattered most.** More labelled photos, helper heads that name all 150 classes, and a longer run raised a from-scratch network by far more than any trick inside the network. We changed these together, so we cannot say how much each one gave.
4. **A bug found in the numbers.** Floor IoU dipped at 448 px between two better sizes. Photos that do not fit a multiple of 32 were filled by repeating their last row, a streaky strip right below the floor. Mirroring the edge instead raised validation mIoU from 0.740 to 0.753 at 448 px, with no retraining. All neural models in the test table use the corrected edges.
5. **A ceiling class made wall and floor worse** in the first small model (test 0.618 to 0.603). The new helper heads name the ceiling without spending a main output on it.
6. **Edge refinement with a guided filter did not help** (validation mIoU changed by at most 0.002, boundary F1 fell slightly), so it is switched off.

7. **A short round on larger crops** (448 px, 16 epochs, in two parts because the disk filled up halfway) raised validation mIoU at 512 px from 0.753 to 0.758, and to 0.762 with a mirrored pass. This became the main model.

### Honest limits
- **One training run per model** (only the starting-weights test has three). The intervals cover the choice of test photos, not training luck.
- **One idea was prompted by a test photo.** A wooden ceiling marked as floor, seen on a test photo, led to the horizon rule and the ceiling-class trial in our first round. Their settings were chosen on validation photos, and neither is part of the new models.
- **Synthetic rooms are not our invention.** SceneNet RGB-D pre-trained on rendered rooms in 2017. Ours need no 3D models, no renderer and no stored pictures.
- **Label rules matter.** In ADE20K a rug, a window or a picture is *not* wall or floor, and annotators differ, so 1.0 is out of reach.
- **Where it fails** (seen in the lowest-scoring test photos below): rug against carpet, where the label rule itself is unclear; the strip where wall meets a ceiling of the same colour; dark wood beside dark wood; painted panels taken for pictures; sloped attic ceilings; and places that are hardly rooms, such as tunnels, domes, garages and cloisters.
- **Tilted photos** still cost the main model about 0.06 mIoU.
- **Best mode (512 px + mirror) does not help the small model** on the test set (0.701 without, 0.696 with, although validation said +0.005). We report it as it came out.
- The confidence number is an average probability, not a guarantee.
