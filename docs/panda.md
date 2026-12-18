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

Choose a checksummed `box` or `twin` directory with one closed box or short sealed cylinder. The bench places the longest box dimension along the table and grips across the narrowest. Cylinders stay upright and use the actual GGG radial collision solid. Objects at least 80 mm across the grasp, above 115 mm in the starting pose or longer than 320 mm exceed this setup. For example, the stock 86 mm milk bottle needs a different grasp or gripper. The exporter preserves the dimensions and rejects it here. Inspect `scan.json` for inferred scale, mass, friction, colors and hidden surfaces. Use measurements when available. This example assumes a lightweight box and a dry contact coefficient.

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
