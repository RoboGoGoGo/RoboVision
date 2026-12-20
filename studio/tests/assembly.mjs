/** End-to-end check against a running Studio with the local attic example. */
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { chromium } from "playwright";

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH,
  args: [
    "--enable-unsafe-swiftshader",
    "--use-gl=angle",
    "--use-angle=swiftshader",
  ],
});
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const endpoint = "/api/physics";
  const commands = [];
  page.on("request", (request) => {
    if (request.url().endsWith(endpoint)) commands.push(request.postDataJSON());
  });
  await page.goto(
    "http://127.0.0.1:" +
      (process.env.PORT || 3020) +
      "/.local/attic/index.html",
  );
  async function pose() {
    const download = page.waitForEvent("download");
    await page.click("#positions");
    const file = await (await download).path();
    return JSON.parse(await readFile(file, "utf8")).objects.find(
      (row) => row.id === "near_chair",
    );
  }
  const original = await pose();
  await page.selectOption("#items", "near_chair");
  await page.click("#up");
  await page.click("#up");
  const raised = await pose();
  assert.ok(Math.abs(raised.center[2] - original.center[2] - 0.2) < 1e-6);
  assert.equal(commands.length, 0);
  const landed = page.waitForResponse(async (response) => {
    if (!response.url().endsWith(endpoint) || !response.ok()) return false;
    const frame = await response.json();
    return Math.abs(frame.near_chair[0][1] - original.center[2]) < 0.002;
  });
  await page.click("#physics");
  await landed;
  assert.ok(
    Math.abs(commands[0].poses.near_chair[0][1] - raised.center[2]) < 1e-8,
  );
  await page.click("#layout");
  const frozen = await pose();
  assert.ok(Math.abs(frozen.center[2] - original.center[2]) < 0.02);
  const count = commands.length;
  assert.deepEqual(await pose(), frozen);
  assert.equal(commands.length, count);
  await page.click("#reset");
  assert.deepEqual(await pose(), original);
  // A missing backend must leave the editor and saved poses usable.
  await page.route("**" + endpoint, (route) => route.fulfill({ status: 503 }));
  await page.click("#physics");
  await page.locator("#status").filter({ hasText: "unavailable" }).waitFor();
  assert.equal(await page.getAttribute("#layout", "aria-pressed"), "true");
  assert.deepEqual(await pose(), original);
  assert.deepEqual(errors, []);
  console.log("Layout, drop, freeze, reset and unavailable solver passed.");
} finally {
  await browser.close();
}
