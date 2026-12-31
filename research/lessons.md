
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
