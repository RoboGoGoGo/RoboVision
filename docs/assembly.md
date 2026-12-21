# Assemble a room from a reviewed description

[The attic plan](../examples/attic.json) is a manual interpretation of one 256 × 192
photograph. I estimated the camera and object poses by eye, selected catalog parts,
then adjusted the layout and lighting by comparing renders with the original.
The plan supplies the geometry, lighting and physics. By default the photo
appears beside the render. The [optional finishes file](#fit-a-surface-from-a-photograph)
also transfers selected photo textures to individual objects.

The reusable resolver now lives in [RoboAssets](https://github.com/RoboGoGoGo/RoboAssets/blob/9f70bb0b92f45837a884b0941548f52b80af90f4/docs/assembler.md).
RoboVision handles the camera, photo comparison and interactive inspection.

## Reproduce

From the RoboVision directory, prepare the examples and start Studio. The
`physics` extra is optional for layout editing.

```sh
python -m pip install -e '.[assembly,physics]'
npm --prefix studio ci
python -m robovision.assembly examples/attic.json studio/public/.local/attic --strict
ROBOVISION_PYTHON="$(command -v python)" npm --prefix studio run dev
```

For a second example with four chairs placed by rule, run the following
command with the RoboAssets checkout alongside RoboVision.

```sh
python -m robovision.assembly ../roboassets/examples/dining_room.yaml studio/public/.local/dining --strict
```

[View the dining room in Studio](http://127.0.0.1:3020/.local/dining/index.html).
It also works with your own JSON or YAML plan. Without a camera, the viewer
frames the scene automatically. Photo comparison requires an explicit camera.

To include the
comparison on a machine with the original local study, append
`--photo runs/real-rooms-v1/inspection/0/input.png` to the assembly command.
Keep that directory private. Rebuilding replaces generated files there.

## Fit a surface from a photograph

[Open the fitted attic](http://127.0.0.1:3020/.local/attic-fit/index.html)
after building it locally. The source photograph and the GLBs containing
its samples are private local artifacts. The repository includes only the
[reviewed sampling instructions](../examples/attic-finishes.json).

```sh
python -m robovision.assembly examples/attic.json studio/public/.local/attic-fit \
  --strict --photo runs/real-rooms-v1/inspection/0/input.png \
  --finishes examples/attic-finishes.json
ATTIC_FINISHES=1 node studio/tests/assembly.mjs
```

In Studio, switch between **Photo samples** and **Catalog finishes** without
changing the camera or object positions. Select **television** to highlight
its sample in the reference. Raise it, orbit behind it, and inspect the console.
Selecting a book highlights the strip shared by its row. **Save GLB** includes
the active appearance and poses. To rebuild from **Save placements**, supply
the same photo and finishes file. The plan alone uses the catalog finishes.

For another photo, set `pixels` to its width and height. For each sample:

- Mark four `corners` in image pixels from the top left, clockwise. Use
  a convex patch free of other objects. The coordinates specify pixel edges.
- Give the ordered list of target `objects`. For a row of similar items
  the rectified patch splits into nearly equal strips from left to right.
- Set `right` and `up` to perpendicular signed local axes before placement.
  For example, `x` and `z` select faces toward local negative Y. Faces
  within about 14 degrees of that normal share one planar mapping, including
  parallel parts of the same mesh. Choose one direction per object.
- Optionally adjust brightness with `gain` and mirror the patch across
  `tiles` columns and rows to cover larger surfaces.

The resulting UVs belong to each mesh. Catalog vertex colors remain on other
faces. The other sides of a sampled patterned panel use its average color.
Low-resolution samples can stretch or include baked shadows. A patch describes
a material region, not an object boundary. The lamp, front chairs, simplified
clutter, cabinet fronts and hidden geometry still need separate review.

### Attic comparison, 21 December 2026

Thirteen reviewed samples cover 50 meshes including 39 books. In local
Chromium, the browser test reduced mean absolute RGB error from **29.94 to
27.50** on a 0–255 scale. The TV region went from 13.81 to 5.78. The lower
foreground remained at 49.59, down from 51.19. These are input-view results
on one hand-tuned image. The test downsamples both renders to 256 × 192
and reports the same regions for both. Values can vary by renderer.

The assembly tests check unchanged triangle positions, independent samples
and GLB reload. The browser checks book extraction, plate transfer, a screen
export after lifting it, shaking and reset. The largest displacement across
58 bodies during five seconds of passive RoboPhysics settling was 0.125 mm,
sampled every 100 ms with sleeping enabled. Reproduce the drift check with
`python -c 'from robovision.room_learning.native import settle; print(settle("studio/public/.local/attic-fit/physics.json"))'`.
The original bodies and collision shapes are unchanged.

## Switch modes in one scene

Open [the attic in Studio](http://127.0.0.1:3020/.local/attic/index.html).
Select a chair and click **Raise 10 cm** twice. Switch to **Physics** to drop
it. Select **Layout** during a toss to freeze the object in midair.

- **Layout** starts with gravity and contacts off. Drag movable objects
  horizontally or adjust their height. Moving furniture carries objects
  resting on it. The editor estimates support from the bottom height and
  footprint of each object at the start of the edit. Overlapping objects
  are allowed. Studio makes no simulation requests while editing.
- **Physics** starts RoboPhysics on demand at the displayed poses with zero
  velocities. Drag, push or toss objects. Loose objects can slide or fall
  off moving furniture. In dense rooms, resting bodies sleep until an impulse,
  drag or nearby moving collider wakes them. Returning to Layout freezes their
  current poses. Switching back starts them at rest again. **Reset** restores
  the original scene in the current mode.

### Shake the room

Click **Shake** to scatter the contents of the room. This switches Layout
to Physics at the current poses. Books tumble off the cabinets, dishes can
slide or fall and chairs can tip. Each click picks a new random seed. The
resulting mess stays editable. **Layout** freezes it, **Save placements**
records it and **Reset** restores the original room.

The button combines a short vertical bounce with a randomized, off-center
impulse on each free object except the one being held. Lighter items get
more speed. RoboPhysics resolves the subsequent contacts, rotations and
landings. This is an intentionally exaggerated disturbance for rearranging
scenes. The room structure stays rigid. In cutaway scenes with a named
floor, invisible collision barriers around its perimeter keep scattered
objects within reach during the simulation.

**Stop shake** ends the ground motion early. Objects already in motion
continue under gravity and friction. A reduced-motion browser preference
keeps the view fixed relative to the room while the objects still respond.

### Grip objects in Physics

Press and hold an object to lift it. Drag to move it in the camera plane.
Scroll while holding to raise or lower the target in 10 cm steps. Release
to drop. For a tightly packed book, give it a moment to clear the row.
Use **Cutaway** or **Focus** to get a better angle on small objects.

With **Grip at click**, an orange dot marks the point where you grabbed
the mesh. RoboPhysics applies the impulse there. Lifting a plate near its
center keeps it level. Lifting it by the rim lets it swing and can flip it.
For more predictable placement, select **Balanced grip** to pull through
the center of mass. Choosing an object from the menu without clicking its
mesh also uses a balanced grip.

A short click sets the grip for **Pick up**. While holding an object this
way, click a clear destination to start the assisted transfer. The controller
tracks one point with a damped force and keeps collisions active. It models
neither fingers nor a grasp that locks the orientation.

### Move a book or the TV

Click a book spine or choose **book row 09** from the movable objects menu.
**Focus** brings the camera closer to the selection. Use **Cutaway** to
see the room from above, then **Pick up** and click an empty spot on the
table. Click the cloth to select the dining table. The cloth and hanging end
are rigidly attached. Dishes and the mat can be picked up individually.

Select **television** to move just the screen and its base. Moving
**media console** in Layout carries the TV if it rests on the console.

### Pick up a plate

Select **plate** in the object menu and choose **Pick up**. Click an open spot
on the floor or tabletop. Use **Cutaway** for a clearer view. In Layout, dragging
stays at the same height. The placement preview outlines the destination.

In Layout the plate moves directly to the chosen surface. In Physics the
solver lifts it, carries it over low obstacles, lowers it and lets gravity
finish the placement. For tightly packed upright objects the viewer may
first pull the item clear along its depth. A shelf or wall can still block
the transfer. Use **Release** or Escape to let go early. In Layout, Escape
cancels the placement.

Drag the background to orbit, scroll to zoom and use Cutaway to hide the roof
and foreground obstructions. Movable objects and camera controls are the same
in both modes. If the solver is unavailable, the editor retains the layout.

Studio loads physics from `studio/public/.local/<room>/physics.json`. Use a
single directory name containing letters, digits, underscores or hyphens.
Set `ROBOVISION_PYTHON` to the Python executable with the physics extra and,
if needed, `ROBOVISION_PHYSICS_PATH` to the worker's Python import path.
Each browser tab gets a separate simulation. Studio keeps up to eight active
sessions and restarts an idle worker from the displayed poses after three minutes.

For a standalone viewer, run
`python -m robovision.room_learning.serve studio/public/.local/attic --port 3021`
and [open it locally](http://127.0.0.1:3021/). It starts in Physics and offers
the same switch. A plain static file server supports Layout only.

Save GLB includes all objects at their current transforms, including hidden
cutaway parts. Scene description downloads the original plan as JSON. Save placements
writes the current poses in metres and degrees to a new plan that can be
reassembled with the same command. It replaces layout relationships with
absolute poses and omits velocities. Keep the original for relational edits.
Use `--strict` to reject placement issues. Omit it to preview and review them.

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
  or give world `xy` and another object's ID in `on` to align bottom and
  top bounds. The assembler checks overhang against upright support bounds. The attic
  allows 5 cm of tablecloth overhang.
  A `repeat` expands a row into individually named instances.
- The attic uses the original fixed-by-default convention, with positive
  `mass` in kilograms for dynamic objects. New RoboAssets plans inherit free
  body masses from the catalog. Set zero to anchor an object.
  Contacts use oriented boxes for the visible parts or a single envelope for
  `collider: "bounds"`. Fixed `decor` has no contacts. The GLB and physics
  export share Y-up transforms. The viewer uses the plan's camera and lights.

## What this tests

The example has 77 named meshes, including 39 individually placed books.
The attic has 58 movable bodies, including every book, both cabinets, the TV,
its console, both tables, the chairs, boxes and tabletop items. The cabinets
move as rigid units with closed doors. The room shell, door panel, window,
rug and hanging light remain fixed. The second dining example has ten
movable bodies and four fixed architectural elements.
Materials are approximate and small clutter is simplified. The room ends
behind the camera with an open side for inspection. Occluded areas, object
counts, mass, friction and absolute scale have no independent measurement.
This experiment tests assembly and interaction. It does not measure automatic
recognition or accurate recovery of a room from a single photograph.

## Verify the switch

With the attic example built and Studio running, use
`node studio/tests/assembly.mjs` to check selection, moving furniture with its
contents, a 20 cm drop, freezing, book and plate transfers, a rim grip on
the floor, direct book extraction, whole-room shaking, reset and recovery
from a missing solver.
This needs Playwright Chromium or a local Chromium executable supplied
through `CHROMIUM_PATH`.
