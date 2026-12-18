import test from "node:test";
import assert from "node:assert/strict";
import { buildSnapshot } from "../src/server/catalog.ts";
import { hold, replay } from "../src/response.ts";

const s = buildSnapshot({ roots: [], videos: [] });
const panel = s.details.get(s.catalog.discoveries[0].id)();

test("browser replay reproduces every training and held-out error in the Python report", () => {
  const states = replay(panel);
  for (const o of panel.outputs) {
    for (const [a, b, expected] of [
      [0, panel.split, o.fit],
      [panel.split, panel.times.length, o.check],
    ]) {
      const error = [[], []];
      for (let i = a; i < b; ++i)
        error[Number(o.levels[i] > 0.35)].push(
          Math.abs(states[i][o.name] - o.levels[i]),
        );
      const balanced = error.reduce(
        (v, bin) => v + (0.5 * bin.reduce((x, y) => x + y)) / bin.length,
        0,
      );
      assert.ok(
        Math.abs(expected - balanced) < 1e-10,
        o.name + " error " + balanced + " vs " + expected,
      );
    }
  }
});
test("manual input keeps switch memory and gives reset precedence", () => {
  const d = {
    ...panel,
    outputs: ["level", "toggle", "set_reset", "proportional"].map((kind) => ({
      name: kind,
      kind,
      inputs: kind === "set_reset" ? ["control", "push_01"] : ["control"],
      high: 0.65,
      low: 0.25,
      exponent: 0.5,
      lag: 2,
    })),
  };
  const a = hold(d);
  const b = hold(d, a, { control: 0.01 });
  assert.deepEqual(b.outputs, {
    level: 1,
    toggle: 1,
    set_reset: 1,
    proportional: 1,
  });
  const c = hold(d, b, { control: 0.0035 });
  assert.equal(c.outputs.level, 1);
  assert.equal(c.outputs.toggle, 1);
  assert.equal(c.outputs.proportional, Math.sqrt(0.5));
  const reset = hold(d, c, { control: 0 });
  assert.equal(reset.outputs.level, 0);
  assert.equal(reset.outputs.set_reset, 1);
  const both = hold(d, reset, { control: 0.007, push_01: 0.007 });
  assert.deepEqual(both.outputs, {
    level: 1,
    toggle: 0,
    set_reset: 0,
    proportional: 1,
  });
  assert.equal(a.positions.control, 0);
  const outputs = replay({
    ...d,
    times: [0, 1, 2, 3, 4],
    controls: [
      { name: "control", travel: 0.01, positions: [0, 0.01, 0.01, 0, 0] },
      { name: "push_01", travel: 1, positions: [0, 0, 0, 0, 0] },
    ],
  });
  assert.deepEqual(
    outputs.map((x) => x.level),
    [0, 0, 0, 1, 1],
  );
});
