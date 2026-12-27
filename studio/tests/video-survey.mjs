/** Run against Studio with the local office survey and Python worker installed. */
import assert from "node:assert/strict";
import { mkdir, readFile } from "node:fs/promises";
import { chromium } from "playwright";
import { openScan } from "../src/viewer/hybrid-data.ts";

const browser = await chromium.launch({
  downloadsPath: "test-results/video-survey/downloads",
  executablePath: process.env.CHROMIUM_PATH,
  args: [
    "--enable-unsafe-swiftshader",
    "--use-gl=angle",
    "--use-angle=swiftshader",
  ],
});
const dir = "test-results/video-survey";
await mkdir(dir, { recursive: true });
const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
page.setDefaultTimeout(120000);
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
const button = (name) => page.getByRole("button", { name, exact: true });
const photo = page.locator(".vs-photo");
const points = page.getByLabel("Survey landmark");
async function mark() {
  const response = page.waitForResponse((r) => r.url().endsWith("/api/survey"));
  await photo.click({ position: { x: 125, y: 130 } });
  const result = await response;
  assert.equal(result.status(), 200, await result.text());
  await button("Move mark").waitFor();
}
try {
  await page.goto(
    (process.env.STUDIO_URL || "http://127.0.0.1:3020") +
      "/?view=splats&example=hybrid",
  );
  await photo.waitFor();
  const initial = await points.locator("option").count();
  assert(initial > 1);
  await page.getByLabel("Measure to").selectOption({ index: 1 });
  await page.locator(".vs-row b").waitFor();
  await page.screenshot({ path: dir + "/desktop.png", fullPage: true });
  await button("Held-out view").click();
  await page.getByText(/RGB error/).waitFor();
  await button("Scale").click();
  await photo.click({ position: { x: 120, y: 130 } });
  await photo.click({ position: { x: 170, y: 130 } });
  await page.getByLabel("Length in metres").fill("0.25");
  assert.match(
    await page.locator(".vs code").innerText(),
    /--distance .* 0.25/,
  );
  await button("Landmarks").click();
  await button("New point").click();
  await mark();
  for (const i of [1, 2]) {
    await page.locator(".vs-frames button").nth(i).click();
    await button("Place mark").click();
    await mark();
  }
  await button("Undo").click();
  await button("Place mark").waitFor();
  await page.getByLabel("Tracked object").selectOption("1");
  await button("Lift").click();
  await button("Hide survey").click();
  await button("Show survey").click();
  async function save() {
    const download = page.waitForEvent("download");
    await button("Save edits").click();
    const data = await readFile(await (await download).path());
    const scan = await openScan(new Blob([data]));
    assert.equal(scan.review.report.landmarks.length, initial + 1);
    assert.equal(
      Object.keys(scan.review.report.landmarks.at(-1).obs).length,
      2,
    );
    assert(
      Math.abs(Math.hypot(...scan.doc.placements[0].slice(12, 15)) - 0.15) <
        1e-5,
    );
    return data;
  }
  const buffer = await save();
  await page
    .locator(".splats input[type=file]")
    .setInputFiles({ name: "edited.zip", mimeType: "application/zip", buffer });
  await page.locator('a[download="edited.zip"]').waitFor();
  await save();
  if (process.env.REFINE_VIDEO) {
    const response = page.waitForResponse(
      (r) => r.url().endsWith("/api/gaussian?output=scene"),
      { timeout: 930000 },
    );
    await button("Refine geometry").click();
    const result = await response;
    if (!result.ok()) throw Error(await result.text());
    const download = page.waitForEvent("download");
    await page.getByRole("link", { name: "Download refined ZIP" }).click();
    const downloaded = await download;
    const refined = await openScan(
      new Blob([await readFile(await downloaded.path())]),
    );
    const report = refined.review.report;
    assert(report.refinement.after_px <= report.refinement.before_px);
    assert.equal(report.landmarks.length, initial + 1);
    assert.equal(Object.keys(report.landmarks.at(-1).obs).length, 2);
    assert.equal(refined.doc.placements, undefined);
    await page.getByText(/Latest rebuild/).waitFor();
    console.log(report.refinement);
  }
  await page.setViewportSize({ width: 390, height: 844 });
  await page.screenshot({ path: dir + "/mobile.png", fullPage: true });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  assert.deepEqual(errors, []);
  console.log("Survey refit, undo, object lift and ZIP round trip passed.");
} catch (e) {
  console.error(errors, (await page.locator("body").innerText()).slice(-1000));
  throw e;
} finally {
  await browser.close();
}
