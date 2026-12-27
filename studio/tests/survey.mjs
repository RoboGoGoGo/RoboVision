/** Browser check against a running Studio with the base Python environment. */
import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { chromium } from "playwright";

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
});
const dir = "test-results/survey";
await mkdir(dir, { recursive: true });
try {
  const page = await browser.newPage({
    viewport: { width: 1400, height: 1000 },
  });
  page.setDefaultTimeout(60000);
  const errors = [],
    sent = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (r.url().endsWith("/api/survey")) sent.push(r.postDataJSON());
  });
  await page.goto(
    "http://127.0.0.1:" + (process.env.PORT || 3020) + "/?view=survey",
  );
  const btn = (name) => page.getByRole("button", { name, exact: true });
  const solve = btn("Solve survey");
  const save = async (name) => {
    const waiting = page.waitForEvent("download");
    await btn(name).click();
    const file = await waiting;
    return JSON.parse(await readFile(await file.path(), "utf8"));
  };
  await solve.waitFor();
  await page.screenshot({ path: dir + "/initial.png", fullPage: true });
  const fit = async () => {
    const response = page.waitForResponse((r) =>
      r.url().endsWith("/api/survey"),
    );
    await solve.click();
    const reply = await response;
    assert.equal(reply.status(), 200, (await reply.text()).slice(0, 250));
    await page.locator(".sv-measure").waitFor();
  };
  await fit();
  assert.equal(
    await page.locator(".sv-measure strong").innerText(),
    "240.0 mm",
  );
  await page.getByLabel("To landmark").selectOption("Base");
  assert.equal(
    await page.locator(".sv-measure strong").innerText(),
    "150.0 mm",
  );
  assert.equal((await save("Blender glTF")).cameras.length, 3);
  assert.equal((await save("Report")).review.frames.length, 3);
  const marks = await save("Save marks");
  await page.screenshot({ path: dir + "/solved.png", fullPage: true });
  await btn("Clear mark").click();
  assert.equal(await solve.isDisabled(), true);
  assert.equal(await page.locator(".sv-measure").count(), 0);
  const stage = page.locator(".sv-viewport svg");
  await stage.click({ position: { x: 50, y: 100 } });
  assert.equal(await solve.isEnabled(), true);
  await stage.press("ArrowRight");
  const changed = await save("Save marks");
  assert.notDeepEqual(changed.reference.obs[1][0], marks.reference.obs[1][0]);
  await page.locator('.sv input[accept=".json"]').setInputFiles({
    name: "marks.json",
    mimeType: "application/json",
    buffer: Buffer.from(JSON.stringify(marks)),
  });
  await fit();
  await btn("View 2").click();
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: dir + "/mobile.png", fullPage: true });
  assert.equal(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
    true,
  );
  const image = await stage.screenshot();
  await page.locator(".sv input[multiple]").setInputFiles(
    ["a.png", "b.png"].map((name) => ({
      name,
      mimeType: "image/png",
      buffer: image,
    })),
  );
  await page.getByText("a.png").waitFor();
  await page.getByLabel("AB · metres").fill("0.5");
  await page.getByLabel("BC · metres").fill("0.3");
  await page.getByLabel("New landmark").fill("Bolt");
  await btn("Add landmark").click();
  await stage.click({ position: { x: 150, y: 125 } });
  assert.equal(
    Object.keys((await save("Save marks")).points.Bolt.obs).length,
    1,
  );
  assert.equal(sent.length, 2);
  assert.deepEqual(Object.keys(sent[0]).sort(), [
    "focal_guess",
    "image_size",
    "points",
    "reference",
  ]);
  assert.deepEqual(errors, []);
  console.log(
    "Survey solve, measurements, edits, local photo loading, download and restore passed",
  );
} finally {
  await browser.close();
}
