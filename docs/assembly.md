# Assemble a room from a reviewed description

[The attic plan](../examples/attic.json) is a manual interpretation of one 256 × 192
photograph. I estimated the camera and object poses by eye, selected catalog parts,
then adjusted the layout and lighting by comparing renders with the original.
The assembler consumes only the plan. The optional photograph is copied into the
local comparison viewer. It supplies no geometry, lighting or textures.

## Reproduce

From the RoboVision directory, use an environment with the mesh and physics
extras and installed Studio dependencies.

```sh
python -m pip install -e '.[mesh,physics]'
npm --prefix studio ci
python -m robovision.assembly examples/attic.json studio/public/.local/attic
python -m robovision.room_learning.serve studio/public/.local/attic --port 3021
```

Open [the local RoboPhysics viewer](http://127.0.0.1:3021/). To include the
comparison on a machine with the original local study, append
`--photo runs/real-rooms-v1/inspection/0/input.png` to the assembly command.
Keep that directory private. Rebuilding replaces generated files there.

With Studio running on port 3020, [the layout editor](http://127.0.0.1:3020/.local/attic/index.html)
also works independently of the physics server. Drag a movable object on a
horizontal plane, drag the background to orbit, scroll to zoom and use Cutaway
to remove the ceiling and foreground obstructions. The layout editor allows
interpenetration. The RoboPhysics viewer runs contacts and adds Push and Toss.
Save GLB includes all objects at their current transforms, including hidden
cutaway parts. Scene description downloads the original plan. Edit the plan
and reassemble to persist changes to physical starting poses.

## Plan conventions

- Use metres, Z up, X right and Y forward. Camera heading turns from +Y toward
  +X, positive pitch looks up. The pinhole camera has a centered principal
  point and equal focal lengths in pixels.
- Each object has a unique `id` and either a RoboAssets `asset` or a rectangular
  `panel` with material `paint`, `oak`, `cloth` or `rug`. For example, the TV
  and stand use complementary `include` and `exclude` lists on one catalog
  design. Colors are RGB hex strings, with optional per-part `colors`.
- Set local `size` before rotation, or keep the catalog dimensions. Use
  `yaw` or XYZ Euler `rotation` in degrees. Place the center with `center`,
  or give world `xy` and an earlier object's ID in `on` to align bottom and
  top bounds. This assumes level support and does not check footprint overlap.
  A `repeat` expands a row into individually named instances.
- A positive `mass` in kilograms creates a dynamic body. Other parts are fixed.
  Contacts use oriented boxes for the visible parts or a single envelope for
  `collider: "bounds"`. Fixed `decor` has no contacts. The GLB and physics
  export share Y-up transforms. The viewer uses the plan's camera and lights.

## What this tests

The example has 77 named meshes, including 39 individually placed books.
Eleven objects can move, including both dining chairs, the armchair, side table,
red box and tabletop items. The other pieces, including the dining table,
console and television, stay fixed. Cabinet joints are frozen in the rest pose.
Materials are approximate and small clutter is simplified. The room ends
behind the camera with an open side for inspection. Occluded areas, object
counts, mass, friction and absolute scale have no independent measurement.
This experiment tests assembly and interaction. It does not measure automatic
recognition or accurate recovery of a room from a single photograph.
