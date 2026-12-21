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
  const fitted = process.env.ATTIC_FINISHES === "1";
  await page.goto(
    "http://127.0.0.1:" +
      (process.env.PORT || 3020) +
      (fitted ? "/.local/attic-fit/index.html" : "/.local/attic/index.html"),
  );
  async function placements() {
    const download = page.waitForEvent("download");
    await page.click("#positions");
    const file = await (await download).path();
    const rows = JSON.parse(await readFile(file, "utf8")).objects;
    return Object.fromEntries(rows.map((row) => [row.id, row]));
  }
  async function pose(name = "near_chair") {
    return (await placements())[name];
  }
  async function clickRoom(x, y) {
    const canvas = await page.locator("canvas").boundingBox();
    await page.mouse.click(
      canvas.x + canvas.width * x,
      canvas.y + canvas.height * y,
    );
  }
  if (fitted) {
    await page.waitForSelector("#finish");
    await page.evaluate(() => document.querySelector("#ref").decode());
    // Compare in sRGB on the original pixel grid, without any selection outline.
    const measure = async (finish) => {
      await page.selectOption("#finish", finish);
      return page.evaluate(async () => {
        for (let i = 0; i < 2; i++) await new Promise(requestAnimationFrame);
        const image = document.querySelector("#ref");
        const target = document.createElement("canvas");
        const width = (target.width = image.naturalWidth);
        const height = (target.height = image.naturalHeight);
        const context = target.getContext("2d", { willReadFrequently: true });
        function pixels(source) {
          context.drawImage(source, 0, 0, width, height);
          return context.getImageData(0, 0, width, height).data;
        }
        const ref = pixels(image),
          render = pixels(document.querySelector("canvas"));
        function error(x, y, w, h) {
          let sum = 0;
          for (let j = y; j < y + h; j++)
            for (let i = x; i < x + w; i++)
              for (let channel = 0; channel < 3; channel++) {
                const k = (j * width + i) * 4 + channel;
                sum += Math.abs(ref[k] - render[k]);
              }
          return Number((sum / (w * h * 3)).toFixed(2));
        }
        return {
          full: error(0, 0, width, height),
          door: error(0, 10, 46, 165),
          tv: error(173, 104, 40, 25),
          books: error(55, 107, 77, 10),
          roof: error(56, 57, 100, 24),
          beam: error(75, 37, 57, 7),
          wall: error(203, 78, 30, 20),
          foreground: error(54, 142, 202, 50),
        };
      });
    };
    const catalog = await measure("catalog"),
      photo = await measure("photo");
    console.log("Mean absolute RGB error (0–255)", { catalog, photo });
    assert.ok(photo.full < catalog.full);
    assert.ok(photo.tv < catalog.tv);
  }
  const start = await placements();
  assert.equal(await page.locator("#items option:not([value=''])").count(), 58);
  await page.click("#top");
  await clickRoom(0.413307, 0.354115);
  assert.equal(await page.inputValue("#items"), "book_row_09");
  if (fitted) {
    assert.match(await page.textContent("#source-label"), /Shared strip/);
    assert.ok(await page.getAttribute("#sample", "points"));
  }
  await page.click("#focus");
  await page.click("#up");
  const books = await placements();
  assert.ok(
    Math.abs(books.book_row_09.center[2] - start.book_row_09.center[2] - 0.1) <
      1e-6,
  );
  assert.deepEqual(books.book_row_08, start.book_row_08);
  await page.click("#top");
  await clickRoom(0.6556, 0.558572);
  assert.equal(await page.inputValue("#items"), "dining_table");
  await page.click("#up");
  const table = await placements();
  for (const name of [
    "tablecloth",
    "cloth_end",
    "plate",
    "cup",
    "dining_table",
    "place_mat",
  ]) {
    assert.ok(
      Math.abs(table[name].center[2] - start[name].center[2] - 0.1) < 1e-6,
      name,
    );
  }
  assert.deepEqual(table.far_chair, start.far_chair);
  await page.selectOption("#items", "media_console");
  await page.click("#up");
  if (fitted) assert.equal(await page.getAttribute("#sample", "points"), "");
  await page.selectOption("#items", "television");
  if (fitted)
    assert.match(await page.textContent("#source-label"), /Texture sample/);
  await page.click("#up");
  const tv = await placements();
  assert.ok(
    Math.abs(tv.television.center[2] - start.television.center[2] - 0.2) < 1e-6,
  );
  assert.ok(
    Math.abs(tv.media_console.center[2] - start.media_console.center[2] - 0.1) <
      1e-6,
  );
  if (fitted) {
    for (const finish of ["catalog", "photo"]) {
      await page.selectOption("#finish", finish);
      assert.deepEqual(await placements(), tv);
      const download = page.waitForEvent("download");
      await page.click("#save");
      const bytes = await readFile(await (await download).path());
      const doc = JSON.parse(
        bytes.subarray(20, 20 + bytes.readUInt32LE(12)).toString(),
      );
      const screen = doc.nodes.find((n) => n.name === "television");
      const primitive = doc.meshes[screen.mesh].primitives[0];
      const pbr = doc.materials[primitive.material].pbrMetallicRoughness;
      assert.equal(!!pbr.baseColorTexture, finish === "photo");
      assert.ok(
        Math.abs(
          (screen.translation?.[1] ?? screen.matrix[13]) -
            tv.television.center[2],
        ) < 1e-5,
      );
    }
  }
  await page.click("#reset");
  console.log(
    "Independent book, table with contents, television and console passed.",
  );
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
  // The attic cutaway shows clear floor left of the chairs and a tablecloth to the right.
  await page.click("#top");
  await page.selectOption("#items", "plate");
  const plate = await pose("plate");
  async function place(x, y) {
    await page.click("#pick");
    await clickRoom(x, y);
    await page.locator('#pick[aria-pressed="false"]').waitFor();
  }
  await place(0.480543, 0.627384);
  assert.ok(Math.abs((await pose("plate")).center[2] - 0.014) < 0.003);
  await page.click("#physics");
  await place(0.597814, 0.516888);
  const placed = await pose("plate");
  assert.ok(
    commands.some(
      (command) =>
        command.carry && command.drag[0] === "plate" && command.drag[1][1] > 1,
    ),
  );
  for (let i = 0; i < 3; i++)
    assert.ok(Math.abs(placed.center[i] - plate.center[i]) < 0.025);
  await page.selectOption("#items", "book_row_09");
  await place(0.6556, 0.558572);
  const transferred = await placements();
  assert.ok(Math.abs(transferred.book_row_09.center[2] - 0.866) < 0.02);
  assert.ok(Math.abs(transferred.book_row_09.center[0] - 2.32) < 0.02);
  for (const id of ["book_row_08", "book_row_10"])
    for (let i = 0; i < 3; i++)
      assert.ok(
        Math.abs(transferred[id].center[i] - start[id].center[i]) < 0.002,
      );
  console.log("Carried a single book to the dining table.");
  await page.click("#layout");
  await page.click("#reset");
  // A long press on a mesh should lift it without the Pick up button.
  await page.click("#top");
  await page.selectOption("#items", "plate");
  await place(0.480543, 0.627384);
  await page.click("#physics");
  await page.waitForFunction(
    () => !document.querySelector("#status").textContent.includes("Starting"),
  );
  async function holdAt(x, y, id, check) {
    const canvas = await page.locator("canvas").boundingBox();
    await page.mouse.move(
      canvas.x + canvas.width * x,
      canvas.y + canvas.height * y,
    );
    const lifted = page.waitForResponse(async (response) => {
      if (!response.url().endsWith(endpoint) || !response.ok()) return false;
      const command = response.request().postDataJSON();
      if (command.drag?.[0] !== id || !command.anchor) return false;
      return check(await response.json(), command);
    });
    await page.mouse.down();
    await lifted;
    assert.equal(await page.inputValue("#items"), id);
    await page.mouse.up();
    await page.waitForResponse(
      (r) => r.url().endsWith(endpoint) && !r.request().postDataJSON().drag,
    );
  }
  await holdAt(
    0.488914,
    0.622523,
    "plate",
    (frame, command) =>
      command.anchor[0] > 0.08 &&
      frame.plate[0][1] > 0.15 &&
      frame.plate[1][3] > 0.45,
  );
  await holdAt(
    0.413307,
    0.354115,
    "book_row_09",
    (frame) =>
      frame.book_row_09[0][1] > 1.15 &&
      frame.book_row_09[0][2] > -4.14 &&
      Math.abs(frame.book_row_08[0][0] - start.book_row_08.center[0]) < 0.003,
  );
  await page.click("#layout");
  await page.click("#reset");
  console.log("Direct rim grip and single book extraction passed.");
  // Shake the current room without selecting or pushing an individual item.
  const scattered = page.waitForResponse(async (response) => {
    if (!response.url().endsWith(endpoint) || !response.ok()) return false;
    const command = response.request().postDataJSON();
    if (command.shake === undefined) return false;
    const { next, poses } = await response.json();
    if (next !== null) return false;
    return (
      Object.entries(poses).filter(
        ([id, [pos]]) => id.startsWith("book") && pos[1] < 0.8,
      ).length >= 10
    );
  });
  await page.click("#shake");
  assert.equal(await page.getAttribute("#physics", "aria-pressed"), "true");
  await scattered;
  const throws = commands.filter((c) => c.scatter !== undefined);
  assert.equal(throws.length, 1);
  assert.equal(throws[0].shake, 0);
  assert.ok(Number.isInteger(throws[0].scatter));
  await page.locator('#shake[aria-pressed="false"]').waitFor();
  assert.equal(await page.getAttribute("#physics", "aria-pressed"), "true");
  assert.ok(
    commands
      .filter((c) => c.shake !== undefined)
      .every((c) => !c.drag && !c.push.length),
  );
  await page.click("#shake");
  await page.locator('#shake[aria-pressed="true"]').waitFor();
  await page.click("#shake");
  assert.equal(await page.getAttribute("#shake", "aria-pressed"), "false");
  await page.click("#layout");
  await page.click("#reset");
  assert.deepEqual(await pose(), original);
  console.log(
    "Books scattered off the shelf, automatic finish, stop and reset passed.",
  );
  // A missing backend must leave the editor and saved poses usable.
  await page.route("**" + endpoint, (route) => route.fulfill({ status: 503 }));
  await page.click("#physics");
  await page.locator("#status").filter({ hasText: "unavailable" }).waitFor();
  assert.equal(await page.getAttribute("#layout", "aria-pressed"), "true");
  assert.deepEqual(await pose(), original);
  assert.deepEqual(errors, []);
  console.log(
    "Drop, freeze, floor-to-table placement, reset and unavailable solver passed.",
  );
} finally {
  await browser.close();
}
