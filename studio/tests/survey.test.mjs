import assert from "node:assert/strict";
import test from "node:test";
import { postSurvey } from "../src/server/survey.ts";

test("survey requires bounded same-origin JSON", async () => {
  for (const [headers, status] of [
    [{ host: "example.org" }, 403],
    [{ origin: "https://example.org" }, 403],
    [{ "content-type": "image/jpeg" }, 415],
    [{ "content-length": "65537" }, 413],
    [{ "content-length": "3" }, 400],
  ]) {
    const req = new Request("http://localhost:3020/api/survey", {
      method: "POST",
      headers: {
        host: "localhost:3020",
        "content-type": "application/json",
        "content-length": "2",
        ...headers,
      },
      body: "{}",
    });
    assert.equal((await postSurvey(req)).status, status);
  }
});
