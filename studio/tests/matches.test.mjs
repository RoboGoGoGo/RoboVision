import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { buildSnapshot } from "../src/server/catalog.ts";
import { hash, stream } from "../src/server/files.ts";

function fixture(t) {
  const root = mkdtempSync(join(tmpdir(), "vision-matches-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  mkdirSync(join(root, "designs"));
  mkdirSync(join(root, "bottle"));
  const file = (name) => {
    writeFileSync(join(root, name), name);
    return hash(name);
  };
  const assets = {};
  for (const name of ["milk", "lemonade"]) {
    assets[name] = {
      family: "bottles",
      size_m: [0.07, 0.07, 0.21],
      sha256: Object.fromEntries(
        ["webp", "ggg", "glb"].map((ext) => [
          ext,
          file("designs/" + name + "." + ext),
        ]),
      ),
    };
  }
  const pair = {
    source_sha256: file("bottle/source.webp"),
    scan_sha256: hash("unrelated"),
    candidate_sha256: file("bottle/candidate.png"),
    candidate: "milk",
    expected: ["milk"],
    choices: { clip: ["milk", "lemonade"], visual: ["lemonade", "milk"] },
    normalized_mask_iou: 0.82,
    prior_fit_size_m: null,
    validation: { ok: true, simulation: { status: "simulated", steps: 200 } },
  };
  const read = () => {
    writeFileSync(
      join(root, "matches.json"),
      JSON.stringify({
        schema: "robovision/matches/1",
        pairs: { bottle: pair },
        assets,
        designs: 2,
        families: 1,
      }),
    );
    return buildSnapshot({ roots: [root], examples: false });
  };
  return { root, read, pair };
}

test("match reports keep ranked models separate from the library and pin media", async (t) => {
  const { root, read } = fixture(t);
  const { catalog, media } = read();
  assert.deepEqual(catalog.warnings, []);
  assert.equal(catalog.scans.length, 0);
  assert.equal(catalog.episodes.length, 0);
  assert.equal(media.size, 8);
  const [report] = catalog.matches;
  const [pair] = report.pairs;
  assert.equal(pair.scanId, undefined);
  assert.equal(pair.steps, 200);
  assert.equal(pair.candidate, "milk");
  assert.deepEqual(pair.choices.visual, ["lemonade", "milk"]);
  const ref = media.get(report.assets.milk.model.split("/").pop());
  const request = new Request("http://localhost");
  assert.equal(await stream(request, ref).text(), "designs/milk.glb");
  writeFileSync(join(root, "designs/milk.glb"), "changed");
  assert.equal(stream(request, ref).status, 409);
});

test("a mismatched candidate cannot inherit the evaluated model's evidence", (t) => {
  const { read, pair } = fixture(t);
  pair.candidate = "lemonade";
  const { catalog } = read();
  assert.equal(catalog.matches.length, 0);
  assert.equal(catalog.warnings.length, 1);
});

test("reject invalid IDs before looking up match files", (t) => {
  const { read, pair } = fixture(t);
  pair.choices.clip = ["../milk"];
  const { catalog } = read();
  assert.equal(catalog.matches.length, 0);
  assert.equal(catalog.warnings.length, 1);
});
