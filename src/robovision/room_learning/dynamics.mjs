// Shared by the offline interactive scene and the headless probe.
export function simulate(R, spec) {
  const [x, y, z] = spec.gravity;
  const world = new R.World({ x, y, z });
  world.timestep = 1 / 120;
  world.numSolverIterations = 8;
  const bodies = new Map();
  for (const part of spec.bodies) {
    const movable = part.role === "dynamic";
    const desc = movable
      ? R.RigidBodyDesc.dynamic().setCcdEnabled(true)
      : R.RigidBodyDesc.fixed();
    const body = world.createRigidBody(desc.setTranslation(...part.position));
    const volume = part.boxes.reduce(
      (v, b) => v + b.size[0] * b.size[1] * b.size[2],
      0,
    );
    for (const box of part.boxes) {
      const shape = R.ColliderDesc.cuboid(...box.size.map((s) => s / 2))
        .setTranslation(...box.center)
        .setFriction(part.friction);
      if (movable) shape.setDensity(part.mass_kg / volume);
      world.createCollider(shape, body);
    }
    bodies.set(part.name, body);
  }
  return { world, bodies };
}
