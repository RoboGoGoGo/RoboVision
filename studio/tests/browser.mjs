import { sharpFixture } from "./gaussian-fixture.mjs";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { once } from "node:events";
import { mkdirSync, readFileSync } from "node:fs";
import { createServer } from "node:net";
import { resolve } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { chromium } from "playwright";

const examples = process.env.STUDIO_LOCAL_TEST !== "1";
const web = createServer().listen(0, "127.0.0.1");
await once(web, "listening");
const port = web.address().port;
await new Promise((done) => web.close(done));
const origin = "http://127.0.0.1:" + port;
const env = { ...process.env, NEXT_TELEMETRY_DISABLED: "1" };
if (examples)
  Object.assign(env, {
    ROBOVISION_VIDEOS: "",
    ROBOVISION_RUNS: "",
    ROBOVISION_FFMPEG: "",
  });
const server = spawn(
  process.execPath,
  [
    resolve("node_modules/next/dist/bin/next"),
    "start",
    "-H",
    "127.0.0.1",
    "-p",
    String(port),
  ],
  { stdio: "inherit", env },
);
const errors = [];
let browser;
const dir = "test-results/" + (examples ? "samples" : "local") + "/";
mkdirSync(dir, { recursive: true });
const digest = (x) => createHash("sha256").update(x).digest("hex");
try {
  let ready;
  for (let i = 0; i < 80; i++) {
    if (server.exitCode !== null) throw Error("Server stopped");
    try {
      ready = await fetch(origin + "/api/catalog");
      if (ready.ok) break;
    } catch {}
    await delay(175);
  }
  assert.ok(ready?.ok, "Studio server unavailable");
  const catalog = await ready.json();
  if (examples) assert.equal(catalog.runs[0].example, true);
  console.log(
    "Catalog",
    catalog.scans.length,
    catalog.scenes.length,
    catalog.episodes.length,
  );
  const forbidden = await fetch(origin + "/api/catalog", {
    headers: { Origin: "https://elsewhere.invalid" },
  });
  assert.equal(forbidden.status, 403);
  const unknown = await fetch(origin + "/api/media/unknown.json");
  assert.equal(unknown.status, 404);
  const cached = await fetch(origin + "/api/catalog", {
    headers: { "If-None-Match": ready.headers.get("etag") },
  });
  assert.equal(cached.status, 304);
  const ep =
    catalog.episodes.find(
      (e) => e.cameras > 1 && e.index > 0 && e.instruction,
    ) || catalog.episodes[0];
  const report = await (await fetch(origin + "/api/item/" + ep.id)).json();
  if (report.streams.length) {
    const part = await fetch(origin + report.streams[0].url, {
      headers: { Range: "bytes=10-127" },
    });
    assert.equal(part.status, 206);
    assert.equal((await part.arrayBuffer()).byteLength, 118);
  }
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || undefined,
    args: [
      "--enable-unsafe-swiftshader",
      "--use-angle=swiftshader",
      "--disable-dev-shm-usage",
      "--disable-background-networking",
    ],
  });
  const page = await browser.newPage({
    viewport: { width: 1440, height: 1075 },
    reducedMotion: "reduce",
  });
  page.setDefaultTimeout(15000);
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text().slice(0, 200));
  });
  page.on("response", (r) => {
    if (r.status() >= 400) errors.push([r.status(), r.url()]);
  });
  page.on("request", (r) => {
    if (/^https?:/.test(r.url()) && !r.url().startsWith(origin + "/"))
      errors.push("Nonlocal request");
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const openTool = (name) =>
    page.getByLabel("More tools").selectOption({ label: name });
  const link = (name) => page.getByRole("link", { name, exact: true });
  const one = (s) => page.locator(s).first();
  const check = async (name, screenshot = true) => {
    await page.evaluate(async () => {
      await document.fonts.ready;
      const visible = Array.from(document.images).filter(
        (el) => el.getBoundingClientRect().top < innerHeight,
      );
      await Promise.all(visible.map((el) => el.decode().catch(() => {})));
    });
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - innerWidth,
    );
    if (overflow > 0) errors.push([name, "horizontal overflow", overflow]);
    if (screenshot)
      await page.screenshot({
        path: dir + name + ".png",
        animations: "disabled",
      });
    if (!(await page.evaluate(() => !!window.axe)))
      await page.addScriptTag({ path: "node_modules/axe-core/axe.min.js" });
    const issues = await page.evaluate(async () => {
      const result = await window.axe.run(document, {
        runOnly: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "best-practice"],
      });
      return result.violations.map((v) => ({
        id: v.id,
        target: v.nodes.slice(0, 5).map((n) => n.target),
        detail: v.nodes[0].failureSummary,
      }));
    });
    if (issues.length) errors.push({ name, issues });
    console.log("Checked", name);
  };
  const waitFor3D = async () => {
    await one('.viewer[data-render="ready"]').waitFor();
    await page.waitForFunction(
      () => document.querySelector(".viewer canvas").width > 300,
    );
    await page.waitForTimeout(350);
  };
  const rendered = async () => {
    await page.waitForTimeout(250);
    return digest(await one(".viewer canvas").screenshot());
  };
  const act = async (name) => button(name).click();
  const products = catalog.scans.filter((s) => s.product);
  const current = products.filter((s) => s.productOrder !== undefined);
  const benchmark = catalog.runs.find((r) => r.mode === "rgb");
  async function openBenchmark() {
    if (!products.length) return;
    await one(".scan-card").waitFor();
    assert.equal(
      await page.locator(".scan-card").count(),
      current.length || products.length,
    );
    assert.equal(await page.locator(".sidebar").count(), 0);
    const pairs = (current.length ? current : products).filter(
      (s) => s.input && s.original && s.thumb,
    );
    assert.equal(await page.locator(".asset-source").count(), pairs.length);
    for (const s of pairs) {
      const card = page.locator(".scan-card").filter({
        has: page.locator('a.asset-source[href*="scan=' + s.id + '"]'),
      });
      assert.equal(
        await card.locator(".asset-source img").getAttribute("src"),
        s.original,
      );
      assert.equal(
        await card.locator(".asset-model img").getAttribute("src"),
        s.overview ?? s.thumb,
      );
    }
    await check("products-" + page.viewportSize().width, false);
    if (pairs.length) {
      const crop = one(".asset-source");
      const id = new URL(
        await crop.getAttribute("href"),
        origin,
      ).searchParams.get("scan");
      const scan = pairs.find((s) => s.id === id);
      await crop.click();
      await one(".compared").waitFor();
      assert.deepEqual(
        await page
          .locator(".compared img")
          .evaluateAll((images) =>
            images.map((img) => img.getAttribute("src")),
          ),
        [scan.original, scan.thumb],
      );
      await act("Asset library");
      await act("3D models");
      assert.equal(await page.locator(".asset-source").count(), 0);
      await act("Pairs");
      await one(".asset-model").click();
      await waitFor3D();
      assert.equal(new URL(page.url()).searchParams.get("scan"), id);
    }
    await page.goto(origin + "/?run=" + benchmark.id);
  }
  // Navigation must be complete even while the catalog request is pending.
  const catalogGate = Promise.withResolvers();
  await page.route(
    "**/api/catalog",
    async (route) => {
      await catalogGate.promise;
      await route.continue();
    },
    { times: 1 },
  );
  await page.goto(origin);
  const nav = page
    .getByRole("navigation", { name: "Studio" })
    .getByRole("link");
  const expectedLinks = ["Library", "Matches", "VLA data"];
  assert.deepEqual(await nav.allTextContents(), expectedLinks);
  catalogGate.resolve();
  await one(".scan-card").waitFor();
  assert.deepEqual(await nav.allTextContents(), expectedLinks);
  await link("Matches").click();
  if (catalog.matches?.length) {
    const report = catalog.matches[0];
    await one(".match-tile").waitFor();
    assert.equal(
      await page.locator(".match-tile").count(),
      report.pairs.length,
    );
    await check("catalog-matches");
    const pair = report.pairs[0];
    await one(".match-tile").click();
    await waitFor3D();
    await check("match-inspector");
    await act("Nearest view");
    assert.equal(
      await one(".match-projection img").getAttribute("src"),
      pair.projection,
    );
    const choices = pair.choices.clip_size ?? pair.choices.clip;
    if (choices.length > 1) {
      await page.locator(".match-options button").nth(1).click();
      await waitFor3D();
      assert.equal(
        await one(".match-downloads a").getAttribute("href"),
        report.assets[choices[1]].model,
      );
      assert.equal(await page.locator(".match-projection").count(), 0);
    }
    await act("All matches");
  } else {
    await page.getByText("No match report available").waitFor();
  }
  await link("Library").click();
  await openBenchmark();
  await one('a[title="Inspect Flashlight"]').waitFor();
  await check("library");
  await act("Pause live updates");
  await act("Resume live updates");
  await page.keyboard.press("/");
  await page.keyboard.type("flash");
  assert.equal(await page.locator(".scan-card").count(), 1);
  await page.keyboard.press("Escape");
  await act("Source");
  await check("source");
  await act("3D scans");
  await act("Filters");
  await page.getByLabel("Silhouette quality").selectOption("Needs review");
  await act("Show 4 scans");
  assert.equal(await page.locator(".scan-card").count(), 4);
  await act("Clear all");
  await act("List view");
  await one(".scan-list").waitFor();
  await act("Grid view");
  await act("Save Flashlight");
  await page.reload();
  await button("Unsave Flashlight").waitFor();
  await one(".saved-nav").click();
  assert.equal(await page.locator(".scan-card").count(), 1);
  await one(".saved-nav").click();
  await openBenchmark();
  await one('a[title="Inspect Flashlight"]').click();
  await waitFor3D();
  await check("detail");
  const previews = new Set();
  for (const style of ["Color", "Wireframe", "Clay", "Collision"]) {
    await act(style);
    previews.add(await rendered());
  }
  assert.equal(
    previews.size,
    4,
    "The four display modes should be visually distinct",
  );
  await act("Color");
  await act("Camera path");
  await check("cameras");
  await act("Camera path");
  await act("Reset camera");
  await one(".viewer canvas").focus();
  const frame = await rendered();
  await page.keyboard.press("ArrowUp");
  assert.notEqual(await rendered(), frame);
  await act("Download scan");
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    one('dialog a[download$=".glb"]').click(),
  ]);
  const content = readFileSync(await download.path());
  assert.equal(content.toString("ascii", 0, 4), "glTF");
  await act("Close dialog");
  await act("Compare");
  await check("compare");
  await one(".check-grid button").click();
  await one(".match.enlarged").waitFor();
  await check("evidence");
  if (examples || (await page.locator(".review-frames").count())) {
    assert.equal(await page.locator(".review-photo img").count(), 2);
    await page
      .locator(".review-photo img")
      .evaluateAll(async (imgs) => Promise.all(imgs.map((i) => i.decode())));
    const sources = await page
      .locator(".review-photo img")
      .evaluateAll((items) =>
        items.map((img) => [
          img.naturalWidth,
          img.naturalHeight,
          img.offsetTop,
        ]),
      );
    assert.ok(
      sources[0][0] === 2 * sources[0][1] &&
        sources[0][1] > 0 &&
        sources[1][2] < 0,
    );
    assert.match(await one(".review-error").innerText(), /RGB error/);
    const label = await one(".dialog-title").innerText();
    await act("Next test frame");
    assert.equal(new URL(page.url()).searchParams.get("test"), "2");
    assert.notEqual(await one(".dialog-title").innerText(), label);
    await act("Previous test frame");
    assert.equal(await one(".dialog-title").innerText(), label);
  }
  if (await button("View in source video").count()) {
    await act("View in source video");
    if (await one(".footage input").count()) {
      await act("Play source");
      await page.waitForFunction(
        () => document.querySelector(".footage video")?.currentTime > 0.1,
      );
      await act("Pause source");
      await one(".footage img").waitFor();
    }
  } else await act("Close dialog");
  await act("3D model");
  await waitFor3D();
  await act("Next item");
  await waitFor3D();
  await act("Previous item");
  await waitFor3D();
  await act("Scan library");
  await openTool("Runs");
  await one(".result-row").waitFor();
  await check("runs");
  if (examples || (await page.locator('option[value="color"]').count())) {
    await page
      .getByLabel("Sort results", { exact: true })
      .selectOption("color");
    await page.locator(".result-value strong").first().waitFor();
    const values = (
      await page.locator(".result-value strong").allInnerTexts()
    ).map(Number);
    assert.ok(values.length > 1 && values[0] >= values[1]);
    await page
      .getByLabel("Sort results", { exact: true })
      .selectOption("weakest");
  }
  await act("Refresh");
  await one('.dist-list button[data-grade="Needs review"]').click();
  assert.equal(await page.locator(".result-row").count(), 4);
  await one(".result-row").click();
  await waitFor3D();
  await act("Run monitor");
  if (catalog.runs.some((r) => r.mode === "refined")) {
    await one('.run-tile[title="Monitor Refined RGB"]').click();
    await one(".change-legend").waitFor();
    await page.getByLabel("Sort results").selectOption("drops");
    await one('.result-row [data-trend="down"]').waitFor();
    assert.match(await one(".result-row").innerText(), /Binoculars/);
    await page.getByLabel("Sort results").selectOption("gains");
    await one(".result-row").click();
    await one(".refinement").waitFor();
    await act("Compare");
    await one('.compared[data-pair="true"]').waitFor();
    assert.equal(await page.locator(".compared figure").count(), 3);
    assert.match(await one(".iou-delta").innerText(), /83.3/);
    await check("refinement");
    await one(".compare-row:not(:disabled)").click();
    await page.waitForSelector(".compare-row[data-selected=true]");
    await act("Run monitor");
  }
  const paired = catalog.scans.find((s) => s.targets[0]?.baseline);
  if (paired) {
    await page.goto(
      origin + "/?scan=" + paired.id + "&run=" + paired.run + "&test=1",
    );
    await one('[data-paired="true"].review-frames').waitFor();
    await check("patched");
    assert.equal(await page.locator(".review-photo img").count(), 3);
    assert.match(await one(".review-error").innerText(), /→/);
    await act("Close dialog");
  }
  const crop = catalog.scans.find((s) => s.input && !s.sequence);
  if (crop) {
    await page.goto(
      origin + "/?scan=" + crop.id + "&run=" + crop.run + "&tab=compare",
    );
    await one(".compared img").waitFor();
    await check("input-crop");
    assert.equal(await page.locator(".compared img").count(), 2);
    assert.match(
      await one(".compare-results").innerText(),
      /Input silhouette overlap/,
    );
    assert.equal(await page.locator(".compare-row").count(), 0);
  }
  const review = catalog.scans.find(
    (s) => s.labelSource === "unknown" && s.suggestions?.length,
  );
  if (review) {
    await page.goto(origin + "/?run=" + review.run);
    await act("Filters");
    await page
      .getByRole("combobox", { name: "Object name" })
      .selectOption("unknown");
    await one(".dialog-actions .primary").click();
    assert.equal(
      await page.locator(".scan-card").count(),
      catalog.scans.filter(
        (s) => s.run === review.run && s.labelSource === "unknown",
      ).length,
    );
    await page
      .getByTitle("Inspect " + review.name, { exact: true })
      .first()
      .click();
    await one(".recognition summary").click();
    assert.match(await one(".recognition").innerText(), /Review name/);
    await check("label-review");
    if (await button("Review catalog name").count()) {
      await act("Review catalog name");
      await check("catalog-review");
      assert.equal(await button("Download review").isEnabled(), false);
      await one(".review-choices button").click();
      const name = page.getByLabel("Catalog name", { exact: true });
      assert.equal(
        await name.inputValue(),
        review.suggestions[0].replaceAll("_", " "),
      );
      await name.fill("  confirmed object  ");
      const [decision] = await Promise.all([
        page.waitForEvent("download"),
        act("Download review"),
      ]);
      const report = Buffer.from(
        await (await fetch(origin + review.json)).arrayBuffer(),
      );
      assert.deepEqual(JSON.parse(readFileSync(await decision.path())), {
        schema: "robovision/label-review/1",
        scan_sha256: digest(report),
        label: "confirmed object",
      });
      await act("Close dialog");
    }
  }
  await openTool("Gaussian splats");
  await one(".spl-empty").waitFor();
  await check("gaussian-input");
  const ply = Buffer.from(
    sharpFixture([
      "0 202 197 126 95 0 0 0 0 0 0 1",
      "8 201 196 127 96 0.1 0 0 0 0 0 1",
      "16 204 198 126 95 0.2 0 0 0 0 0 1",
    ]).buffer,
  );
  await one(".splats input").setInputFiles({
    name: "test.ply",
    mimeType: "application/octet-stream",
    buffer: ply,
  });
  await one(".spl-stage canvas").waitFor();
  await act("View from right");
  await act("Reset view");
  await act("Next camera");
  assert.equal(await page.getByLabel("Captured camera").inputValue(), "1");
  await page.getByLabel("Captured camera").fill("2");
  assert.ok(await button("Next camera").isDisabled());
  await act("Previous camera");
  await check("gaussian-viewer");
  const downloaded = page.waitForEvent("download");
  await link("Save PLY").click();
  assert.deepEqual(readFileSync(await (await downloaded).path()), ply);
  const gaussianStatus = await (
    await page.request.get(origin + "/api/gaussian")
  ).json();
  if (gaussianStatus.hybrid) {
    await act("Open combined office");
    await one(".scan-layers").waitFor();
    await check("hybrid-splats");
    await act("Mesh");
    await check("hybrid-mesh");
    await act("Overlay");
    await act("Colliders");
    const group = page.getByLabel("Tracked object");
    if (await group.count()) {
      await group.selectOption("1");
      await act("Lift");
      await check("hybrid-colliders");
      await act("Restore");
      assert.equal(await group.inputValue(), "0");
    }
    await act("Splats");
  }
  await openTool("Scenes");
  await one(".scene-card").waitFor();
  await check("scenes");
  await one(".scene-option").click();
  await one(".detail-layout").waitFor();
  if (await page.locator(".room-comparison").count()) {
    await page.waitForFunction(() => {
      const pair = [...document.querySelectorAll(".room-comparison img")];
      return pair.length === 2 && pair.every((image) => image.naturalWidth > 0);
    });
    await check("fitted-room");
    await act("3D scene");
  }
  await waitFor3D();
  await one(".object-list button").click();
  await act("Isolate selected object");
  await act("Isolate selected object");
  await check("scene");
  await act("Source frames");
  if (await page.locator(".kitchen-panel").count()) {
    await one(".recording-stage .mask").waitFor();
    await act("3D scene");
    await one(".paired-source .mask").waitFor();
  } else {
    await one(".frame-strip button:nth-child(2)").click();
  }
  await check("recording");
  if (catalog.discoveries[0]?.example) {
    await openTool("Controls");
    await one('.control-viewport[data-render="ready"]').waitFor();
    const controlCanvas = one(".control-viewport canvas");
    const viewHash = async () => digest(await controlCanvas.screenshot());
    const rest = await viewHash();
    await act("Next stop");
    const motion = page.getByLabel("Recording frame", { exact: true });
    assert.equal(await motion.inputValue(), "6");
    assert.notEqual(rest, await viewHash());
    await page.mouse.move(0, 0);
    await check("controls");
    await act("Collision");
    const physical = await viewHash();
    assert.notEqual(physical, rest);
    await act("Model");
    await act("Next frame");
    assert.equal(await motion.inputValue(), "7");
    await act("Previous frame");
    await act("Play recording");
    await page.waitForFunction(
      () => Number(document.querySelector(".motion-plot input").value) > 8,
    );
    await act("Pause recording");
    await motion.focus();
    await page.keyboard.press("End");
    assert.equal(await motion.inputValue(), "271");
    await act("Try controls");
    const lampStates = () =>
      page.locator(".control-response b").allTextContents();
    assert.deepEqual(await lampStates(), ["Off", "0%", "Off", "Off"]);
    const rect = await controlCanvas.boundingBox();
    // Use the visible button itself to check picking in addition to the accessible controls.
    await controlCanvas.click({
      position: { x: rect.width * 0.32, y: rect.height * 0.57 },
    });
    await button("Release Button 1").waitFor();
    assert.deepEqual(await lampStates(), ["On", "0%", "On", "Off"]);
    await act("Release Button 1");
    assert.deepEqual(await lampStates(), ["Off", "0%", "On", "Off"]);
    await act("Press Button 2");
    await act("Turn Dial");
    assert.deepEqual(await lampStates(), ["Off", "100%", "Off", "On"]);
    const dial = page.getByLabel("Dial position", { exact: true });
    await dial.focus();
    await page.keyboard.press("PageDown");
    assert.ok(parseInt((await lampStates())[1]) < 100);
    await check("try-controls");
    await act("Reset all");
    assert.deepEqual(await lampStates(), ["Off", "0%", "Off", "Off"]);
    await act("Replay");
    await one(".control-evidence summary").click();
    await page.getByText("Simulated current", { exact: true }).waitFor();
    await check("control-evidence", false);
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      one('.control-files a[download="model.ggg"]').click(),
    ]);
    assert.equal(
      digest(readFileSync(await download.path())),
      digest(readFileSync("samples/controls/model.ggg")),
    );
    await page.setViewportSize({ width: 375, height: 845 });
    await check("mobile-controls");
    await act("Try controls");
    await act("Press Button 2");
    await check("mobile-interactive");
    for (const width of [320, 768, 860, 1024]) {
      await page.setViewportSize({ width, height: 830 });
      await check("controls-" + width, false);
    }
    await page.setViewportSize({ width: 1440, height: 1075 });
  }
  await link("VLA data").click();
  await one(".clip-card").waitFor();
  const linked = catalog.episodes.find((e) => e.scanId);
  if (linked) {
    assert.equal(
      await page.getByLabel("Episode source").inputValue(),
      linked.source,
    );
    await page.getByLabel("Training asset").selectOption(linked.scanId);
    const count = catalog.episodes.filter(
      (e) => e.source === linked.source && e.scanId === linked.scanId,
    ).length;
    assert.equal(await page.locator(".clip-card").count(), count);
    await one(".clip-card").click();
    const asset = catalog.scans.find((s) => s.id === linked.scanId);
    await act(asset.name);
    await act("View " + count + " VLA episode" + (count === 1 ? "" : "s"));
    assert.equal(
      await page.getByLabel("Training asset").inputValue(),
      linked.scanId,
    );
    await page
      .getByLabel("Episode source")
      .selectOption(catalog.episodes[0].source);
  }
  await check("episodes");
  await act("Missing instruction");
  assert.equal(
    await page.locator(".clip-card").count(),
    catalog.episodes.filter(
      (e) => e.source === catalog.episodes[0].source && !e.instruction.trim(),
    ).length,
  );
  await act("All");
  const episodeUrl = origin + "/?view=episodes&episode=" + ep.id;
  await page.goto(episodeUrl);
  await one(".clip-stage canvas:visible, .episode-image").waitFor();
  await check("player");
  if (examples) {
    await page.setViewportSize({ width: 1440, height: 1310 });
    await page.getByLabel("Episode frame", { exact: true }).focus();
    await page.keyboard.press("Home");
    for (let i = 0; i < 6; i++) await page.keyboard.press("PageUp");
    await page.waitForFunction(
      () =>
        document.querySelector(".clip-stage canvas")?.dataset.frame ===
        document.querySelector(".transport input").value,
    );
    await page.evaluate(() => scrollTo(0, 0));
    await page.screenshot({ path: dir + "signals.png" });
    await page.keyboard.press("Home");
    await page.setViewportSize({ width: 1440, height: 1075 });
  }
  await act("Next observation");
  const slider = page.getByLabel("Episode frame", { exact: true });
  assert.equal(await slider.inputValue(), "1");
  if (ep.cameras > 1) {
    await page.getByLabel("Camera", { exact: true }).selectOption("1");
    await one(".clip-stage canvas[data-frame='1']:visible").waitFor();
  }
  await act("State");
  await act("Actions");
  await act("Play episode");
  await page.waitForFunction(
    () => Number(document.querySelector(".transport input").value) > 3,
  );
  await act("Pause episode");
  await slider.focus();
  await page.keyboard.press("End");
  await one(".timeline-heading")
    .getByText(/Terminal observation/)
    .waitFor();
  await act("Play episode");
  await page.waitForFunction(() => {
    const i = document.querySelector(".transport input");
    return +i.value > 0 && +i.value < +i.max;
  });
  await act("Pause episode");
  await slider.focus();
  await page.keyboard.press("End");
  await page.keyboard.press("ArrowLeft");
  await page.keyboard.press("ArrowLeft");
  await act("Play episode");
  // A pending React update can leave the old Play button mounted for a tick.
  await page.waitForFunction(() => {
    const input = document.querySelector(".transport input");
    return input.value === input.max;
  });
  await button("Play episode").waitFor();
  assert.equal(Number(await slider.inputValue()), ep.stepCount - 1);
  await page.setViewportSize({ width: 390, height: 844 });
  await check("mobile-player");
  await link("Library").click();
  await openBenchmark();
  await one('a[title="Inspect Flashlight"]').waitFor();
  await check("mobile-library");
  await one('a[title="Inspect Flashlight"]').click();
  await waitFor3D();
  await check("mobile-detail");
  await one(".check-grid button").click();
  await one(".match.enlarged").waitFor();
  await check("mobile-evidence");
  await act("Close dialog");
  for (const name of ["Runs", "Scenes", "VLA data"]) {
    if (name === "VLA data") await link(name).click();
    else await openTool(name);
    await page.waitForTimeout(350);
    await check("mobile-" + name.toLowerCase());
  }
  console.log("Finished interaction checks");
} finally {
  if (browser) await browser.close();
  if (server.exitCode === null) {
    const ended = once(server, "exit");
    server.kill("SIGTERM");
    await ended;
  }
  if (errors.length) console.error(JSON.stringify(errors, null, 2));
}
assert.deepEqual(errors, [], "Interaction, accessibility or network issues");
