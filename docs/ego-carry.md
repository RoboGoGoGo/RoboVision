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
