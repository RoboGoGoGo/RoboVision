# From a rebuilt package to robot actions

![A learned RGB and language policy transfers the sugar box rebuilt from video. Front and wrist views follow the measured motion.](panda-transfer.webp)

The box here comes from a YCB-Video RGB-D track. The policy learned from a separate version built from a single photo of the **same product**. This replay renders the held-out simulation at higher resolution. The policy saw only the initial 96 × 96 RGB views, robot state and task instruction.

## Record

Use Python 3.11 or 3.12 with the `panda` extra. The pinned RoboScenario and RoboPhysics revisions supply the Panda, its controller, the cameras and the learning format. Use a fresh output path for each recording.

```bash
python -m pip install -e '.[panda]'
robovision twin examples/images/box/sugar.png --mask examples/images/box/mask.png \
  --intrinsics 1066.778 1067.487 312.9869 241.3109 --longest 0.176 \
  --label "sugar box" --mark SUGAR --preview -o runs/carton
robovision panda runs/carton --seed 51 --train 4 --development 1 --test 2 \
  --size 96 --workers 4 -o runs/panda-carton
robovision panda-audit runs/panda-carton --workers 4
python examples/preview_panda.py runs/panda-carton layout-51-blue -o runs/transfer.webp
```

Choose a checksummed `box` or `twin` directory. The standard bench places a box's longest dimension along the table and grips across the narrowest. Short cylinders stay upright and use the GGG radial solid. Objects at least 80 mm across the grasp, above 115 mm in the starting pose or longer than 320 mm exceed this setup. Inspect `scan.json` for inferred scale, mass, friction, colors and hidden surfaces. Use measurements when available. The carton example assumes a lightweight box and a dry contact coefficient.

## Grasp a bottle by its fixed cap

The original demonstrations use RoboAssets 0.19. The updated 0.21 model has a 53.25 mm cap and a separate neck lip. Record new episodes to train on the updated geometry.

The original example uses three rendered milk bottle images and camera calibration from the [example builder](../examples/build_twins.py). It leaves the body at 86 mm diameter and grips the 54 mm cap. The rigid cap, uniform density, 1.1 kg mass and friction are modeling assumptions. The simulation cannot establish whether an actual cap would hold the load.

```bash
python examples/build_twins.py runs/products --steps 200
robovision panda runs/products/milk --seed 6600 --train 36 --development 6 --test 12 \
  --workers 8 -o runs/panda-milk
robovision panda-audit runs/panda-milk --workers 8
python examples/preview_panda.py runs/panda-milk layout-6600-blue -o runs/lift.webp
```

For [profiled bottles](twins.md#read-the-output) above 115 mm and up to 275 mm, the simulator lowers the support surface to 200 mm above the Panda base. It keeps the same camera mounts. The grasp planner checks for a fixed, accessible cap or stopper, pad clearance, a clear descent through the 80 mm opening and sufficient static friction. It leaves 4 mm of opening margin. Older full-cylinder exports have no neck clearance. Rebuild them with `twin` to use this grasp.

To reduce swing, the controller splits the sideways move into two overlapping smooth steps separated by half the estimated swing period. It uses the native solid's center of mass and inertia about the grasp. Check `payload.grasp` in the manifest. The scorer uses the resting center height of that solid and additionally requires the bottle to finish within 2° of upright with the tool center more than 20 mm above the cap.

The scripted controller completed all 108 transfers and all 54 holds. All 54 weak grasps failed. The 216 recordings passed exact replay, leaving 108 successful training episodes with 9,936 actions. The RGB and language policy completed 10 of 12 development transfers and [23 of 24 test transfers](panda-bottle.json), with a median test error of 4.95 mm. Its one miss ended 17.26 mm from the target. The language-only policy completed 0 of 24. Both held still on all 12 test requests. The checkpoint digests were unchanged between development and test.

![Test replay of a milk bottle held by the cap, with measured pad force and lift](panda-bottle.webp)

Install the training dependency described below to run this experiment.

```bash
python examples/train_twin.py runs/panda-milk --split development --workers 4 -o runs/milk-dev
python examples/train_twin.py runs/panda-milk --workers 4 -o runs/milk-test
python examples/preview_panda.py runs/panda-milk layout-6642-blue \
  --rollout runs/milk-test/dataset-0/rgb_language -o runs/milk-learned.webp
```

## Transfer to a bottle built from video

![A simulated Panda grasps the fitted steel bottle by the stopper and sets it on the blue target](panda-steel.webp)

The [real RGB video](twins.md#fit-one-stationary-bottle-across-a-video) supplies the model used in this simulation. Its stopper is 33.5 mm wide, the robot grasps it at 191 mm, and the estimated mass is 187 g. All 60 scripted transfers and 30 holds succeeded, all 30 deliberately weak grasps failed, and the 120 episodes passed exact replay. The fixed cap, catalog scale and friction are assumptions.

| Test object | [Milk training only](panda-bottle-transfer.json) | [Both bottles](panda-bottle-joint.json) | Median error with both |
| --- | ---: | ---: | ---: |
| Milk bottle from renders | 23/24 | 23/24 | 3.95 mm |
| Steel bottle from video | 0/16 | 15/16 | 3.77 mm |

The original 108-episode policy missed the shorter bottle entirely. Adding 54 demonstrations from 18 training layouts brought the combined total to 14,904 training actions. The new policy lifted both objects in all 40 transfer tests. The two misses ended 13.07 mm and 12.19 mm from the target, beyond the 12 mm threshold. The language-only policy completed 0/40 transfers. All policies held still on all 20 hold tests. This experiment shows the benefit of adding data for a new product in this workcell. The source video contains no robot demonstration.

```bash
robovision panda runs/orbit --seed 6800 --train 18 --development 4 --test 8 \
  --workers 4 -o runs/panda-steel
robovision panda-audit runs/panda-steel --workers 4
python examples/train_twin.py runs/panda-milk --transfer runs/panda-steel \
  --workers 4 -o runs/bottle-transfer
python examples/train_twin.py runs/panda-milk runs/panda-steel \
  --workers 4 -o runs/bottle-joint
python examples/preview_panda.py runs/panda-steel layout-6822-blue \
  --rollout runs/bottle-joint/dataset-1/rgb_language -o runs/steel-learned.webp
```

## What is recorded

Each layout uses the same starting state for blue, orange, keep still and a deliberately weak grip on the blue command. Assign whole layouts to train, development and test before simulation. Different datasets should use disjoint seed ranges. The controller adjusts its grasp height to the collider and uses a fixed smooth approach and lift. It has access to initial object and target positions. RoboPhysics advances at 500 Hz with 20 substeps per action. A transfer needs a lift above 45 mm supported by both pads, release, rest near the target within 12 mm and no disallowed link or table contact. Both ordinary failures and weak controls remain in the recording.

| Directory or file | Contents |
| --- | --- |
| `manifest.json` | RoboScenario Panda VLA v1, layout schedule, calibration, outcome and file digests |
| `payload/` | Original scan manifest, GGG contact model and GLB visual in its registered frame |
| `trajectories/` | RGB, joint state, tool position, time and actions |
| `evaluation/` | Depth, instance IDs and camera-to-world matrices in computer vision coordinates |
| `physics/` | Object pose and motion, forces, link loads, controller commands and substep efforts |

At each of 92 steps the observation precedes the 25 Hz action. The last observation records the outcome. The action contains an absolute world tool position in metres followed by signed closing force per finger in newtons. The measured joint effort trace is separate. No actions are inferred from the source camera. Use `panda-audit` with the same dependency versions and CPU environment for strict replay. It reloads the payload and compares regenerated arrays for every attempt. The standard fixed-package replay in RoboScenario uses a different collider.

```python
from roboscenario import vla

data = vla.TrainingSet("runs/panda-carton")
print(data.summary())
sample = next(data.samples(chunk_size=8))
front = sample["inputs"]["rgb"]["front"]
instruction = sample["inputs"]["instruction"]
actions = sample["action"][sample["action_mask"]]
```

The reader returns successful training demonstrations including still instructions. It excludes controls, failed attempts, reserved splits and the terminal image. The action mask keeps shorter chunks inside the episode. The separate evaluator can inspect camera visibility with `vla.coverage(path)`.

## Test whether the images help

Use the [RoboPolicy checkout](https://github.com/RoboGoGoGo/RoboPolicy/tree/15b5de1c72192488e3541312736f688b780d5e7a) on the Python path. The example fits a small behavior cloning model using image color statistics and instruction templates. One inference predicts a full path. This tests whether camera data and controls line up. It uses a fixed task vocabulary and no feedback during the move.

```bash
export PYTHONPATH="../robopolicy/src:${PYTHONPATH}"
robovision panda runs/carton --seed 5100 --train 48 --development 8 --test 16 \
  --workers 8 -o runs/train-carton
python examples/train_twin.py runs/train-carton --split development --workers 4 -o runs/dev
python examples/train_twin.py runs/train-carton --workers 4 -o runs/test
```

To reproduce the comparison, also build `depth-sugar` with [the RGB-D examples](twins.md#reproduce-the-checks) and the same YCB-Video scene 49 track. Supply the second dataset only for evaluation.

```bash
robovision panda runs/examples/depth-sugar --seed 6200 --train 6 --development 2 \
  --test 6 --workers 4 -o runs/video-carton
python examples/train_twin.py runs/train-carton --transfer runs/video-carton \
  --workers 4 -o runs/transfer
python examples/preview_panda.py runs/video-carton layout-6208-blue \
  --rollout runs/transfer/dataset-1/rgb_language -o runs/learned.webp
```

The [held-out scores](panda-transfer.json) come from executing the predicted commands in fresh simulations. The two policies trained on the same 144 demonstrations (13,248 actions). Their respective checkpoint digests were unchanged between development and test. All 344 attempts in the two source recordings passed exact replay. The weak control failed on every layout. The RGB model completed 16 of 16 development transfers.

| Test package | RGB and language | Median error | Language only | Median error |
| --- | ---: | ---: | ---: | ---: |
| Single photo | 32/32 | 3.17 mm | 0/32 | 107.88 mm |
| RGB-D video | 12/12 | 3.36 mm | 0/12 | 104.28 mm |

Both policies also held still on all 22 requested test layouts. The camera and workcell remain fixed. Target sides alternate with layout seed and both positions vary in narrow ranges. The two box fits share the same style and supplied text. These results cover a specific simulation, with no evidence yet of real robot performance.

### Changing the product

The same checkpoint failed on all 24 transfers with a smaller jelly box and a soup can. Adding 70 successful training demonstrations from those two objects improved their combined result to 22/24 on the same test layouts. The two remaining misses lifted the product but ended 13.4 and 13.6 mm from the requested target. This comparison measures the benefit of data for each product. New product categories remain a separate transfer challenge.

| Test moves | [Sugar training only](panda-unseen.json) | [Joint training](panda-joint.json) |
| --- | ---: | ---: |
| Sugar box | 32/32 | 32/32 |
| Jelly box | 0/12 | 11/12 |
| Soup can | 0/12 | 11/12 |

The language-only control completed 0/56 in both conditions. Each policy held still on all 28 requests. The additional recordings contained 160 attempts, including 40 weak grasps and two ordinary failures with the can. In those failures both commands started from the same layout and neither lifted the can by more than 10 mm. The recordings retained all attempts and passed strict replay.

```bash
robovision panda runs/examples/jelly --seed 8300 --train 12 --development 2 --test 6 \
  --workers 4 -o runs/jelly-data
robovision panda runs/examples/soup --seed 7100 --train 12 --development 2 --test 6 \
  --workers 4 -o runs/soup-data
python examples/train_twin.py runs/train-carton --transfer runs/jelly-data runs/soup-data \
  --workers 4 -o runs/unseen
python examples/train_twin.py runs/train-carton runs/jelly-data runs/soup-data \
  --workers 4 -o runs/joint
```

## Export and verify a training set

Run the export in a separate Python 3.11 or 3.12 environment. The simulated Panda uses NumPy 1.x, while the pinned LeRobot SDK uses NumPy 2.x. The export reads local files and does not upload data or run the simulator.

```bash
python3.12 -m venv .venv-export
.venv-export/bin/python -m pip install -e '.[panda-export]'
.venv-export/bin/robovision panda-export runs/panda-carton -o runs/carton-rgb
.venv-export/bin/python studio/scripts/prepare_episodes.py runs/carton-rgb
```

Supply one or more audited Panda recording directories. RoboScenario checks for repeated layouts and physical starts across the input datasets and requires compatible cameras. Only successful training episodes enter the LeRobot v3.0 release. The original recording retains all held-out, failed and weak-grip attempts. The export checks the payload and each selected trajectory but does not replace `panda-audit`.

| Field | Meaning |
| --- | --- |
| `observation.images.front`, `observation.images.wrist` | Two synchronized pre-action views at 25 Hz. Lossless RGB uses PyAV with libx264rgb. |
| `observation.state` | 9 joint positions, 9 velocities and 3 world TCP coordinates. Arm angles use radians and finger or TCP positions use metres. |
| `action` | 3 absolute world TCP targets in metres and a signed grip force in newtons per finger. Positive closes. |
| `task`, `next.done` | The recorded instruction and the last command flag. |

There are 92 rows per episode. RoboVision writes a separate `robovision/` folder for provenance, camera calibration, action units and each episode's 93rd observation. Keep that folder for full replay. The standard training rows contain no future images, object pose, target coordinates, contact scores or masks. A complete default read of both cameras checks the decoded pixels against the source digest. Use `video_backend="pyav"` with the official reader.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ds = LeRobotDataset("local/robovision-panda", root=Path("runs/carton-rgb"), video_backend="pyav")
first = ds[0]
print(first["task"], first["action"], first["observation.images.wrist"].shape)
```

### Check the effect of video compression

The five training products above provide 144 sugar box, 36 jelly box, 34 soup can, 108 milk bottle and 54 steel bottle demonstrations. Keep the separate RGB-D sugar box as a transfer set. Use the same ordered source folders for each experiment. The export command uses the separate SDK environment. The training command uses the Panda environment with RoboPolicy on the Python path and the `lerobot` extra for reading Parquet.

```bash
python -m pip install -e '.[panda,lerobot]'
export PYTHONPATH="../robopolicy/src:${PYTHONPATH}"
sources=(runs/train-carton runs/jelly-data runs/soup-data runs/panda-milk runs/panda-steel)
python examples/train_twin.py "${sources[@]}" --transfer runs/video-carton --workers 8 -o runs/native
for encoding in rgb yuv420p
do
  .venv-export/bin/robovision panda-export "${sources[@]}" --compression "$encoding" \
    -o "runs/products-$encoding"
  python examples/train_twin.py "${sources[@]}" --transfer runs/video-carton \
    --lerobot "runs/products-$encoding" --workers 8 -o "runs/test-$encoding"
done
```

The reader compares membership, labels, states, actions and terminal observations against the recordings, then trains from the decoded views and Parquet commands. Each run uses the same 34,592 actions and the same simulator observations at evaluation. The language-only control trained on native commands completed 0/108 transfers.

| Training images | Front / wrist mean absolute RGB error out of 255 | Transfers | Holds |
| --- | ---: | ---: | ---: |
| [Original simulation](panda-all-products.json) | Reference | 104/108 | 54/54 |
| [LeRobot lossless RGB](panda-rgb.json) | 0 / 0 | 104/108 | 54/54 |
| [LeRobot YUV 4:2:0 at CRF 9](panda-yuv420p.json) | 2.43 / 2.58 | 0/108 | 54/54 |

The lossless export reproduced the original model parameters and all 162 per-trial outcomes, including the saved trace digests. The transfers were 30/32 on the sugar box, 12/12 on jelly, 12/12 on soup, 23/24 on milk, 16/16 on the steel bottle and 11/12 on the separate RGB-D sugar box. The official LeRobot 0.7.0 PyAV reader also returned the expected first and last RGB, state, task, command and terminal flags for all 376 training episodes.

This small policy uses discrete color bins and executes a complete path open loop. Changing the colors during training while evaluating on the original renderer broke transfer in this experiment. The comparison combines color conversion, chroma subsampling and compression. It does not isolate their individual effects or establish how other VLA models respond.
