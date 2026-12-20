# Learning visible room surfaces from real photographs

A single RGB photograph goes into the model. The GLB contains separate textured surface patches that can be hidden or inspected from the side. Each patch uses the input photograph for color, so a matching front view tells us very little about reconstruction quality. Orbit the mesh to inspect holes and distortion. These are open surfaces with no verified backs, supports or collision shapes. Keep them separate from the [synthetic RoboPhysics experiment](segmented-physics.md).

## Results on eight validation visits

The [full report](real-rooms.json) includes every visit. The model had lower depth error than the scale-calibrated control on seven of eight visits. On scan 47333452, the error increased from 16.0% to 18.2%. The 504 validation photos are correlated frames from eight scans. They are not 504 independent rooms.

| Metric | Frozen RGB model | Frozen with one fitted scale | Trained decoder |
| --- | ---: | ---: | ---: |
| Mean absolute relative depth error, lower is better | 50.5% | 19.3% | 15.3% |
| Second view within 10 cm | 3.3% | 24.1% | 29.7% |
| Second view within 10 cm and color tolerance | 2.5% | 17.6% | 22.7% |

Depth errors pool valid samples on a 64 × 48 grid. The control multiplies all frozen depths by the median training ratio of measured to predicted depth, 0.683. The comparison uses identical RGB preprocessing for all three estimates. The validation split applies to the new decoder. We have not independently verified the pretraining corpus of the frozen model.

For a second camera 12 frames later, use measured intrinsics and relative camera motion only during scoring. Project each depth estimate onto the second grid and keep the closest sample in each cell. Count a missing prediction as a miss. The denominator includes only cells where the two measured views agree within 10 cm. The color test also requires mean absolute channel error below 25 on a 0–255 scale. Of 504 pairs, 85 had fewer than 100 comparable depth samples before the agreement check and 12 more had median disagreement over 10 cm. The remaining 407 pairs contribute to the second-view scores. These scores assess surfaces visible from both cameras.

**Separating objects is still unreliable.** The foreground union IoU was 60.0%. Of 1,123 predictions, 328 matched one of 1,304 projected instance targets above 0.5 IoU. Precision was 29.2% and recall 25.2%. There were 132 images without any predicted segment. A target is a measured surface point inside an annotated oriented box, with a 2.5 cm margin and priority for smaller boxes. Points in a box can belong to another object. Unannotated items can be missed. Retain the 12 largest regions with at least 24 grid cells and ignore invalid depth. These targets are weak labels.

**Hidden depth remains unresolved.** Other cameras at offsets of 18 and 40 frames on either side supply a sparse depth target where a surface is more than 20 cm behind the visible measurement. Use the nearest such sample per grid cell. Occlusion edges and registration errors can create false second surfaces. Across 109,668 labeled cells the learned second depth had 43.9 cm mean absolute error. Adding the median training gap of 41.3 cm to the learned front had 44.1 cm error. We store this uncertain estimate separately and leave it out of the mesh.

## Training and evaluation

Use Python 3.12, a local CUDA GPU and the Studio dependencies for the viewer. The experiment used an RTX A6000. The [ARKitScenes](https://github.com/apple-aiml-research/ARKitScenes) 3D object detection archives supply the photographs, camera calibration, depth and object boxes. The sampler uses seed 42, upright scans and one video per known visit. It excludes visits shared by both official folds. Acquisition stores file hashes in the index. Keep archives, cached features, local renderings and model weights out of version control.

Install the vision and mesh extras. Place the [indoor metric Depth Anything V2 Base checkpoint](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Base-hf/tree/c6d9784685727bfc6d0a7b5452ce94afaee1e7f5) configuration and safetensors file in the local directory below. The model loader operates offline.

```bash
python -m pip install -e '.[vision,mesh]'
npm ci --prefix studio
r=build/real-rooms
net=build/models/Depth-Anything-V2-Metric-Indoor-Base-hf
run=runs/real-rooms-v1
mkdir -p "$r"
python examples/room_scans.py build/public15/archive --index "$r/scans.json"
python -m robovision.room_learning.scans build/public15/archive "$r/scans.json" "$r/paired"
python -m robovision.room_learning.features "$r/paired" "$net" "$r/visual"
python -m robovision.room_learning.train_scans "$r/paired" "$r/visual" "$run"
python -m robovision.room_learning.evaluate_scans "$r/paired" "$r/visual" "$run/model.pt" > "$run/comparison.json"
```

The pilot downloaded 4.64 GB across 48 visits. Each scan contributes 64 uniformly sampled source frames. The first sample is excluded from learning and evaluation because initial depth was less stable. Forty training visits yield 2,520 training images. The loader verifies archive digests, fold separation, cached frame identities and checkpoint provenance. Use new output directories when repeating the run.

The 1,122,755 trainable parameters include three transformer decoder layers with 12 queries, a mask head and a dense depth head. Training uses bipartite mask matching, mask overlap, pixel and object presence losses, and absolute log-depth losses. The RGB backbone and its metric prediction remain frozen. The room decoder was trained for 16 epochs with AdamW, batch size 32 and horizontal flips. No validation labels enter optimization. One scan, 41159538, had already been inspected during an earlier model failure analysis.

## Inspect another photograph locally

```bash
python -m robovision.room_learning.reconstruct "$run/model.pt" "$net" photo.png \
  --output studio/public/.local/my-room --three studio/node_modules/three
make run
```

Open [the local comparison](http://127.0.0.1:3020/.local/my-room/inspect.html). Only place images intended for local viewing under Studio's public directory. Omit `--three` and choose a folder under `runs/` to export privately without a viewer. Supply multiple file paths to compare independent predictions. The export assumes a 4:3 camera at 256 × 192 with 212 px focal length. Photographs with another aspect ratio are resized to that shape. Each folder contains the input, projected mask IDs, front and second depth arrays in metres and a GLB. Object IDs are local to each image.
