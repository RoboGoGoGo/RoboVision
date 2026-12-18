import type { DiscoveryDetails, Indicator } from "./types.ts";

type Sample = Record<string, number>;
type Memory = { high: boolean[]; level: number; queue: number[] };
export type DeviceState = {
  positions: Sample;
  outputs: Sample;
  memory: Memory[];
};

// Mirror Response.run's hysteresis, rising edges and frame delays. A simultaneous
// set and reset always resets. Each indicator carries its own independent memory.
function tick(rule: Indicator, position: Sample, previous?: Memory): Memory {
  const high = rule.inputs.map((name, i) => {
    const q = position[name];
    return q >= rule.high || (q > rule.low && !!previous?.high[i]);
  });
  const rise = high.map((value, i) => value && !previous?.high[i]);
  let level = previous?.level ?? 0;
  switch (rule.kind) {
    case "proportional":
      level = position[rule.inputs[0]] ** rule.exponent;
      break;
    case "level":
      level = Number(high[0]);
      break;
    case "toggle":
      if (rise[0]) level = 1 - level;
      break;
    case "set_reset":
      if (rise[1]) level = 0;
      else if (rise[0]) level = 1;
      break;
  }
  const queue = previous ? previous.queue.slice(1) : Array(rule.lag).fill(0);
  queue.push(level);
  return { high, level, queue };
}

export function replay(d: DiscoveryDetails): Sample[] {
  const memory: Memory[] = [];
  return d.times.map((_, t) => {
    const position: Sample = {};
    for (const c of d.controls)
      position[c.name] = Math.min(1, (c.positions[t] ?? 0) / c.travel);
    const outputs: Sample = {};
    d.outputs.forEach((o, i) => {
      const state = tick(o, position, memory[i]);
      memory[i] = state;
      outputs[o.name] = state.queue[0];
    });
    return outputs;
  });
}

// The manual view holds each pose through the response delay. No physics runs
// in the browser. Replay retains the original latency and missing observations.
export function hold(
  d: DiscoveryDetails,
  previous?: DeviceState,
  change: Sample = {},
): DeviceState {
  const normalized: Sample = {},
    positions: Sample = {},
    outputs: Sample = {};
  for (const c of d.controls) {
    const q = change[c.name] ?? previous?.positions[c.name] ?? 0;
    positions[c.name] = Math.min(c.travel, Math.max(0, q));
    normalized[c.name] = positions[c.name] / c.travel;
  }
  const memory = d.outputs.map((o, i) => {
    const state = tick(o, normalized, previous?.memory[i]);
    outputs[o.name] = state.level;
    return state;
  });
  return { positions, outputs, memory };
}
