# Test a pick on reconstructed collision boxes

Use [evaluate_scan_pick.py](../examples/evaluate_scan_pick.py) on a
[combined scene](gaussian.md#combine-splats-mesh-and-collision-geometry).
The script loads the arm and finger models from an installed robosuite
package. It runs on CPU without a viewer or a hardware connection. The
following versions were used for the local checks.

```sh
python -m pip install 'mujoco==3.3.7' 'robosuite==1.5.2' scipy
python examples/evaluate_scan_pick.py scene.zip --object 3 --mode all
```

Choose the tracked object ID shown in Studio or omit `--object` to evaluate every track. Inspect the box first, since
segmentation can split an object or include its surroundings. The JSON
output includes each attempted route, including failed ones. The default
`capture` mode uses the saved positions and any Studio placement edits.

| Mode | Starting geometry |
| --- | --- |
| capture | Use the captured positions and try an observed landing 18 cm away. Older archives without local support data use the original lateral transfer. |
| replace | Lift and return to the same location, including when there is no clear transfer destination. |
| staged | Keep the other boxes. Place the target at (0.45, −0.14) m relative to the base and move it 28 cm across the support. |
| isolated | Same staged transfer with the other detected boxes omitted. |
| blocked | Staged transfer with the other boxes and a 14 cm high barrier across the route. |

The robot base sits 15 cm outside one edge of the support, at surface height.
For capture and replace, the assigned support determines this frame. Other
fitted surfaces stay in the simulation as fixed obstacles. A missing local
association prevents replay. A manual placement invalidates the precomputed
landing directions for that object. Use replace to check the edited pose.
Staged controls use the primary support.
The two arms share a Panda gripper. The solver checks the start height,
jaw opening, start and goal footprints, and inverse kinematics within joint
limits. Simulation begins above the grasp. It prescribes arm joint motion,
drives the gripper with position actuators and lets MuJoCo simulate a free
100 g box. There is no attachment constraint. The planned lift is 10.5 cm.
On collision during transfer, a second simulation restarts at the same
initial state and tests a 22 cm lift. Capture can try up to three ranked
directions after a collision during transfer or release. Every retry starts
from the same initial state. The report retains failed attempts.

A grasp must clear 65 mm and retain contact with both fingers at the end of
lift and transfer. A placement requires support contact after the gripper
withdraws, no finger contact, less than 20 mm position error and a final
free-joint velocity norm below 0.05. The collision test covers the arm and
payload against the fitted boxes and support, and the payload against
non-finger links. It omits background triangles and does not certify
self-collision clearance or torque feasibility. Mass, friction and base
placement are assumptions. The test measures feasibility in this simplified
simulation. It does not establish robot policy performance or hardware safety.

## Earlier check with a single support in the kitchen

Object 3 was a 53.6 mm wide box labeled bottle. Its estimated lower face
lay 118 mm below the fitted plane. Both arms rejected the captured start.
The staged runs preserve that box's dimensions and change its placement.

| Trial | Panda | Sawyer |
| --- | --- | --- |
| Captured pose | Unsupported | Unsupported |
| Staged, other boxes present | Placed, 1.08 mm miss | Placed, 0.87 mm miss |
| Isolated | Placed, 1.08 mm miss | Placed, 0.87 mm miss |
| Blocked, first attempt | Payload hit barrier | Payload hit barrier |
| Blocked, higher retry | Placed, 0.72 mm miss | Placed, 1.03 mm miss |

These misses are relative to simulated goals. The original scene still
needs support association and scale verification. The two staged conditions
share the same geometry around the target and provide limited diversity.
Run `python -m pytest -q tests/test_scan_pick.py` with the optional robot
dependencies to check an independently constructed table and object fixture.

## Captured pick results

For a calibrated RGB-D example, use the [combined video environment](gaussian.md#combine-splats-mesh-and-collision-geometry)
and a local YCB-Video BOP test archive. Then run the evaluator using the
MuJoCo environment above.

```sh
python examples/scan_ycb.py build/real/ycbv_test_bop19.zip --scene 50 -o build/gaussian/hybrid/tabletop.zip
python examples/evaluate_scan_pick.py build/gaussian/hybrid/tabletop.zip --mode capture
```

The example samples 12 evenly spaced entries from the sorted test stream.
It uses recorded camera matrices and axial depth up to 1.5 m, holds poses
fixed during Gaussian optimization and runs automatic detection and tracking.
No object annotations supply masks, labels or placements. The input IDs are
indices in the sorted stream. The example uses all selected frames and has
no held-out image score.

The following counts use one pair per arm and tracked box. Each simulation
starts from the captured layout. A rejected pair stops before motion.
Several detected groups have incorrect labels or represent only part of a
physical object. These are exploratory results on selected scans.

| Capture | Pairs | Missing support | Jaw clearance | No landing | Start overhang | Placed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YCB-Video 50 | 6 | 0 | 0 | 0 | 0 | 6 |
| YCB-Video 52, 53, 58 | 40 | 26 | 10 | 4 | 0 | 0 |
| ARKitScenes kitchen, continuous rebuild | 10 | 2 | 4 | 4 | 0 | 0 |
| Same kitchen, sink and stove passes | 16 | 8 | 4 | 2 | 2 | 0 |
| Office and scaled tabletop rebuild | 18 | 4 | 8 | 6 | 0 | 0 |
| Total | 90 | 44 | 26 | 12 | 2 | 6 |

The original [pilot inputs](gaussian.md#pilot-results) include the office
and the scaled tabletop from scene 49. The extra kitchen clips use
ARKitScenes 47895353 at [98687.1, 98689.55) and [98675.5, 98678) seconds
respectively, encoded at 10 fps. They use the pilot settings with resolution
192 and the median recorded depth near (128, 96) in each first selected
view as an anchor (1.154 m and 1.157 m).

For kitchen object 3, the first camera looked up at a cabinet. The local
fit assigned the two bottle tracks to a shelf and two cup tracks to a
counter. It extended the shorter bottle's base by 8.6 mm and inferred
1.2 mm of additional horizontal support. The shelf had no observed 18 cm
landing. In replace mode both arms contacted the neighboring bottle box
during approach. The oven group had no accepted support.

For scene 50, the three detected boxes moved 18 cm without staging. Final
simulated position errors were 0.78, 0.63 and 0.62 mm on Panda and 1.16,
1.89 and 2.08 mm on Sawyer. An earlier version tried to land one box
against a neighbor. Screening the descent against background samples and
ranking destinations by box clearance eliminated that collision on this
scene. This scene informed development. The six placements do not establish
generalization or physical accuracy. Background screening at the destination
does not cover the entire swept volume of the arm.
