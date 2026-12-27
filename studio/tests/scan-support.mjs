/** Check both prepared local scan examples on a running Studio. */
import assert from "node:assert/strict";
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
  const page = await browser.newPage({
    viewport: { width: 1440, height: 980 },
  });
  page.setDefaultTimeout(90000);
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const button = (name) => page.getByRole("button", { name, exact: true });
  for (const demo of ["kitchen", "tabletop"]) {
    await page.goto(
      (process.env.STUDIO_URL || "http://127.0.0.1:3020") +
        "/?view=splats&example=" +
        demo,
    );
    const select = page.getByLabel("Tracked object");
    await select.selectOption("3");
    await button("Colliders").click();
    const kitchen = demo === "kitchen";
    await page
      .getByText(kitchen ? /Capture surface 2 of 2/ : /Capture surface 1 of 1/)
      .waitFor();
    await page
      .getByText(kitchen ? /No clear 18 cm landing/ : /possible 18 cm landing/)
      .waitFor();
    await page.screenshot({
      path: "test-results/video-survey/" + demo + ".png",
      fullPage: true,
    });
    if (kitchen) {
      await select.selectOption("5");
      await page.getByText(/No local support found/).waitFor();
      assert(await button("Drop").isDisabled());
      await select.selectOption("3");
    }
    const guide = page.getByRole("region", { name: "Next capture" });
    await guide.getByText(kitchen ? /the landing area/ : /the sides/).waitFor();
    await button("Preview angle").click();
    const note = page.getByRole("button", { name: /Suggested view/ });
    await note.waitFor();
    await page.waitForTimeout(800);
    await page.screenshot({
      path: "test-results/video-survey/" + demo + "-angle.png",
      fullPage: true,
    });
    await note.click();
    await note.waitFor({ state: "hidden" });
    await button("Lift").click();
    await guide.getByText(/Restore the captured layout/).waitFor();
    const response = page.waitForResponse((r) =>
      r.url().endsWith("/api/physics"),
    );
    await button("Drop").click();
    const result = await response;
    assert.equal(result.status(), 200);
    const command = result.request().postDataJSON();
    assert.equal(command.fixed.length, kitchen ? 6 : 3);
    assert((await result.json()).frames.length);
    await page.getByText(/Contact detected|No contact in 1 s/).waitFor();
    await button("Restore").click();
    await select.selectOption("3");
    await button("Preview angle").waitFor();
  }
  assert.deepEqual(errors, []);
  console.log(
    "Both scans displayed support assignments and simulated releases.",
  );
} finally {
  await browser.close();
}
