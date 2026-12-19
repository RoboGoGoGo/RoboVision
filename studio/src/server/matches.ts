import { statSync } from "node:fs";
import { basename, join } from "node:path";
import type { Store } from "./catalog.ts";
import { checked, doc, id, num, rows, str, triple, type Doc } from "./files.ts";
import { matchModes, type MatchReport, type MatchPair } from "../types.ts";

function key(value: unknown) {
  if (typeof value !== "string" || !/^[a-z0-9][a-z0-9_-]{0,119}$/.test(value))
    throw new Error("Invalid design or source ID");
  return value;
}

function digest(value: unknown) {
  if (typeof value !== "string" || !/^[a-f0-9]{64}$/.test(value))
    throw new Error("Missing match checksum");
  return value;
}

function dimensions(value: unknown) {
  const size = triple(value);
  if (size.some((n) => n <= 0)) throw new Error("Invalid dimensions");
  return size;
}

// Results are suggestions. Never register a candidate as an exported scan or VLA source.
export function addMatches(store: Store, root: string, dir: string, data: Doc) {
  const file = (path: string, checksum: unknown) =>
    store.files(root, checked(root, join(dir, path)), digest(checksum));
  const assets: MatchReport["assets"] = {};
  const pairs: MatchPair[] = [];
  for (const [name, raw] of Object.entries(doc(data.pairs))) {
    key(name);
    const item = doc(raw);
    const choices: MatchPair["choices"] = {};
    for (const mode of matchModes) {
      const ranked = rows(doc(item.choices)[mode]).slice(0, 5).map(key);
      if (!ranked.length) continue;
      choices[mode] = ranked;
      for (const design of ranked) {
        if (Object.hasOwn(assets, design)) continue;
        const meta = doc(doc(data.assets)[design]);
        const hashes = doc(meta.sha256);
        const base = "designs/" + design;
        assets[design] = {
          name: design,
          family: str(meta.family),
          size: dimensions(meta.size_m),
          model: file(base + ".glb", hashes.glb),
          native: file(base + ".ggg", hashes.ggg),
          thumb: file(base + ".webp", hashes.webp),
        };
      }
    }
    const candidate = key(item.candidate);
    const overlap = num(item.normalized_mask_iou);
    if (
      (choices.clip_size ?? choices.clip)?.[0] !== candidate ||
      overlap === null ||
      overlap < 0 ||
      overlap > 1
    )
      throw new Error("Inconsistent candidate evidence");
    const validation = doc(item.validation);
    const simulation = doc(validation.simulation);
    pairs.push({
      key: name,
      scanHash: digest(item.scan_sha256),
      source: file(name + "/source.webp", item.source_sha256),
      projection: file(name + "/candidate.png", item.candidate_sha256),
      choices,
      candidate,
      overlap,
      size:
        item.prior_fit_size_m == null
          ? undefined
          : dimensions(item.prior_fit_size_m),
      expected: rows(item.expected).map(key),
      steps:
        simulation.status === "simulated" ? (num(simulation.steps) ?? 0) : 0,
      stable: validation.ok === true,
    });
  }
  if (!pairs.length) return;
  store.catalog.matches.push({
    id: id(dir),
    name: basename(dir),
    updated: statSync(join(dir, "matches.json")).mtimeMs,
    designs: num(data.designs) ?? 0,
    families: num(data.families) ?? 0,
    assets,
    pairs,
  });
}
