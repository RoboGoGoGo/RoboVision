import { readFileSync } from "node:fs";
import R from "@dimforge/rapier3d-compat";
import { simulate } from "../../src/robovision/room_learning/dynamics.mjs";

await R.init();
const spec = JSON.parse(readFileSync(process.argv[2], "utf8"));
const items = spec.bodies.filter((x) => x.role === "dynamic");
const distance = (p, [x, y, z]) => Math.hypot(p.x - x, p.y - y, p.z - z);
function probe(part, trial) {
  const { world, bodies } = simulate(R, spec);
  try {
    const body = bodies.get(part.name);
    const peers = items.filter((x) => x !== part);
    const [x, y, z] = part.position;
    if (Math.abs(body.mass() - part.mass_kg) > 0.01)
      throw Error("Mass mismatch");
    if (trial === "drop") body.setTranslation({ x, y: y + 0.1, z }, true);
    if (trial === "lift")
      body.applyImpulse(
        { x: 0, y: body.mass() * Math.sqrt(2 * 9.81 * 0.25), z: 0 },
        true,
      );
    if (trial === "push") {
      const target = peers.sort(
        (a, b) =>
          distance(body.translation(), a.position) -
          distance(body.translation(), b.position),
      )[0];
      const dx = (target?.position[0] ?? x + 1) - x,
        dz = (target?.position[2] ?? z) - z;
      const scale = (body.mass() * 1.8) / Math.hypot(dx, dz);
      body.applyImpulse({ x: dx * scale, y: 0, z: dz * scale }, true);
    }
    let peak_m = 0,
      rise_m = 0,
      neighbor_m = 0;
    for (let i = 0; i < (trial === "gravity" ? 600 : 240); i++) {
      world.step();
      peak_m = Math.max(peak_m, distance(body.translation(), part.position));
      rise_m = Math.max(rise_m, body.translation().y - y);
      for (const other of peers)
        neighbor_m = Math.max(
          neighbor_m,
          distance(bodies.get(other.name).translation(), other.position),
        );
    }
    const final_m = distance(body.translation(), part.position);
    const pass =
      trial === "gravity"
        ? peak_m < 0.01
        : trial === "push"
          ? peak_m > 0.03 && body.translation().y > -0.05
          : final_m < 0.03 && (trial === "drop" || rise_m > 0.22);
    return { peak_m, rise_m, final_m, neighbor_m, pass };
  } finally {
    world.free();
  }
}
const report = items.map((part) => ({
  name: part.name,
  colliders: part.boxes.length,
  ...Object.fromEntries(
    ["gravity", "push", "drop", "lift"].map((trial) => [
      trial,
      probe(part, trial),
    ]),
  ),
}));
console.log(JSON.stringify(report, null, 2));
if (
  !report.length ||
  report.some((row) =>
    ["gravity", "push", "drop", "lift"].some((t) => !row[t].pass),
  )
)
  process.exitCode = 1;
