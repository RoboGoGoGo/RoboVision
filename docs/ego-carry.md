# From a first-person carry to simulated robot episodes

[ego_carry.py](../examples/ego_carry.py) uses the motion of an object
near a human hand to guide a simulated block transfer. It selects the
carry automatically. Each arm solves its own inverse kinematics and
generates its own RGB, state and action sequence. Keep both arms in
the same dataset split because they share a human demonstration.

## Run

Install the `camera` and `vision` extras to process new video and the
[MuJoCo dependencies](scan-pick.md) for simulation. Rendering requires
a working OpenGL context. The local headless test used `MUJOCO_GL=egl`.
Start at the second command for an existing stabilized action recording.

```sh
python -m robovision record carry.mp4 --interactions --stabilize --stride 2 -o build/ego-take
python examples/ego_carry.py build/ego-take -o build/ego-replay
```

The default runs both arms. Select one with `--arm panda` or
`--arm sawyer`. Use a new output directory. `report.json` gives the
recording ID, frame IDs, source times, pixel track, assumed mapping,
robot targets, attempts and straight-path comparison. An unusable
recording raises an error. Failed transfers leave an attempt report
without producing a supervised episode for that arm.

```python
from robovision import Episode

episode = Episode("build/ego-replay/panda")
print(episode.info["controls"])
print(episode.info["entities"]["payload"]["target_xy_m"])
window = next(episode.training_windows(horizon=4))
print(window["rgb"].shape, window["state"].shape, window["actions"].shape)
# (256, 384, 3) (31,) (200, 16)
```

Each successful arm produces 61 RGB observations at 10 Hz. Each of
the 60 intervals contains 50 simulation commands at 500 Hz. State
is MuJoCo position and velocity, including privileged block pose
and velocity. Actions prescribe seven joint positions and seven joint
velocities, plus two gripper actuator targets. The block remains
free and the fingers use simulated actuators. These commands are
specific to this simulation. The exporter reconstructs the model
and checks the state after each interval by replaying all 3,000
commands from the saved episode. Robot RGB depicts collision geometry.

## What transfers

- Select one [carry candidate](../README.md#follow-parts-and-interactions-through-time)
  by duration times displacement. Require a hand, stabilized coordinates,
  one stabilization segment, at least eight observations over half a second,
  and no recovered identities or gaps longer than 200 ms. Small motions
  and large jumps are rejected. Contact remains a visual hypothesis.
- Smooth the object track and sample seven equally timed positions.
  Treat image right as negative robot Y and down as negative robot X.
  Center the endpoints around (0.45, 0) m and scale the maximum
  displacement to 18 cm. These are virtual tabletop assumptions.
- Generate a grasp, 10.5 cm lift, 2.4 second carry, descent and release
  with a 100 g block and Panda gripper. Reject failed grasps, fixture
  collisions, joint range violations, unstable placements and carry
  checkpoint errors over 20 mm. Compare against a straight transfer
  with the same endpoints and timing.

## Local check

The existing [RoboX-EgoTask plate recording](../README.md#track-through-occlusion-and-camera-motion)
had 165 observations. Frames 72–150 supplied 40 samples over 2.60 s.
This single example used cached detections. The source dataset card
labels it CC BY-NC 4.0. No source frames or generated episodes are
distributed here.

| Arm | RMS XY error against six mapped targets | Straight control RMS | Final placement error |
| --- | ---: | ---: | ---: |
| Panda | 0.97 mm | 84.43 mm | 1.72 mm |
| Sawyer | 1.17 mm | 84.47 mm | 1.94 mm |

The comparison checks whether the simulated block follows the mapped
curve. Camera motion, parallax, mask drift and occlusion can distort
that curve. RGB alone in this example gives no measured metric scale,
grip force or 3D hand pose. The workflow has yet to demonstrate plate
handling, dishwasher loading, policy improvement or physical transfer.

## Batch transfer from metric hand tracks

[ego_batch.py](../examples/ego_batch.py) reads the 30 Hz, gravity-aligned
hand tracks from the [Humanola Inc. egocentric sample](https://huggingface.co/datasets/humanola-inc/egocentric-sample/tree/3c6e782911b4e82a56b288f6830d3a43bdb85d49).
The sample is labeled [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The batch records attribution and the transformation applied to the
tracks. Keep these with derived data. The repository contains the
converter and tests. Source data and robot episodes stay local.

Use the simulation environment above with PyArrow from the `lerobot`
extra. The run only requires `meta/info.json`, `meta/episodes.jsonl` and
`data/chunk-000/episode_*.parquet` in their original directory structure.
The input already contains 3D hand joints. No raw video, manual masks
or hand pose estimator are required for this route.

```sh
python examples/ego_batch.py build/ego-batch/humanola --workers 4 -o build/ego-batch/robot
python examples/evaluate_ego_motion.py build/ego-batch/humanola build/ego-batch/robot -o build/ego-batch/motion.json
```

### What the robot data represents

1. Check the world axes, units, joint layout, frame clock, recording
   IDs and task indices. Record excluded sources and file hashes.
2. Compute the mean of the wrist and four finger knuckles. Split each
   recording into disjoint 61-frame windows spanning two seconds.
   Reject missing tracks, implausible palm widths, large jumps, low
   median grip closure, short or returning motions and transfers outside
   the workspace. Choose at most one hand per window by horizontal
   displacement times median closure. Curl supplies weak evidence only.
3. Smooth the palm path and take seven samples. Map world XYZ to
   (Z, −X, −Y) and translate the endpoints around the robot workspace.
   Preserve metric displacements, including height changes. Place the
   lowest sampled block bottom 8 cm above the table during the carry.
   The original horizontal heading is arbitrary. The carry is retimed
   to 2.4 seconds. The simulator supplies grasp, placement and release.
4. Simulate the free block on each arm. Reject transfers that miss
   a 3D checkpoint by more than 20 mm, violate joint limits or fail
   the placement tests. Rebuild and replay successful runs before
   publishing. Read `batch.json` for per-window rejection counts by
   hand, attempts and episode directories. `motion` groups the arms
   sharing one source window. Split by the original task or recording
   before training to keep related examples together.

```python
import json
from pathlib import Path
from robovision import Episode

root = Path("build/ego-batch/robot")
batch = json.loads((root / "batch.json").read_text())
trial = next(t for t in batch["trials"] if "directory" in t)
episode = Episode(root / trial["directory"])
print(episode.info["entities"]["payload"]["source_event"])
window = next(episode.training_windows(horizon=4))
```

### Local conversion and forecast check

In the pinned sample, episode 2 has task ID 0 in Parquet and ID 2
in the episode manifest. It was excluded. Eight recordings covering
seven source tasks supplied 41,071 frames. Selection retained **127
of 670 windows** (76 right hand, 51 left hand). All selected motions
passed replay on both arms, yielding 254 six-second episodes and
762,000 simulation commands. These are block transfers guided by
human motions. They do not reproduce the original tasks such as
folding laundry or washing dishes.

[evaluate_ego_motion.py](../examples/evaluate_ego_motion.py) fits four
ridge regression coefficients shared across XYZ. From the previous
four 100 ms position changes it predicts the next 400 ms displacement.
The only inputs are past positions. Every fold excludes a full source
task, including both recordings of washing dishes when held out.
The robot-trained predictor uses the opposite arm for robot tests
and Panda for the human test. The human predictor uses both hands
from valid tracks, including windows outside the selection. The
synthetic control fits on 256 random walks interpolated with the same
timing and clamped cubic splines in Cartesian space.

Mean of per-task 3D displacement RMSE in millimetres, lower is better.

| Test signal | Stationary | Last velocity | Mean velocity | Synthetic fit | Human fit | Robot fit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Panda block | 45.41 | 40.91 | 50.72 | 27.80 | 35.93 | 26.32 |
| Sawyer block | 45.40 | 40.74 | 50.56 | 27.76 | 35.89 | 26.28 |
| Human palm | 82.45 | 94.69 | 99.01 | 101.98 | 71.18 | 105.46 |

Both arms share a trajectory generator. Random smooth paths captured
most of the improvement over constant velocity. A predictor trained
on robot movements did worse than holding still on human tracks.
The reverse direction gave lower error than constant velocity on
average for both arms. These are overlapping forecasts from privileged
state over a small sample. They test movement prediction. Policy
learning, generalization to new people and physical execution remain open.
