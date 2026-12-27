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

Choose the tracked object ID shown in Studio. Inspect the box first, since
segmentation can split an object or include its surroundings. The JSON
output includes each attempted route, including failed ones. The default
`capture` mode uses the saved positions and any Studio placement edits.

| Mode | Starting geometry |
| --- | --- |
| capture | All detected boxes and the finite support. Move the target 18 cm toward the other side of the work area. |
| staged | Keep the other boxes. Place the target at (0.45, −0.14) m relative to the base and move it 28 cm across the support. |
| isolated | Same staged transfer with the other detected boxes omitted. |
| blocked | Staged transfer with the other boxes and a 14 cm high barrier across the route. |

The robot base sits 15 cm outside one edge of the support, at surface height.
The two arms share a Panda gripper. The solver checks the start height,
jaw opening, start and goal footprints, and inverse kinematics within joint
limits. Simulation begins above the grasp. It prescribes arm joint motion,
drives the gripper with position actuators and lets MuJoCo simulate a free
100 g box. There is no attachment constraint. The planned lift is 10.5 cm.
On collision during transfer, a second simulation restarts at the same
initial state and tests a 22 cm lift.

A grasp must clear 65 mm and retain contact with both fingers at the end of
lift and transfer. A placement requires support contact after the gripper
withdraws, no finger contact, less than 20 mm position error and a final
free-joint velocity norm below 0.05. The collision test covers the arm and
payload against the fitted boxes and support, and the payload against
non-finger links. It omits background triangles and does not certify
self-collision clearance or torque feasibility. Mass, friction and base
placement are assumptions. The test measures feasibility in this simplified
simulation. It does not establish robot policy performance or hardware safety.

## Local check on the continuous kitchen rebuild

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
