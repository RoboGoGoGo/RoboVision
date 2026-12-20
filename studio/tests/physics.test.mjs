import assert from "node:assert/strict";
import test from "node:test";
import { postPhysics } from "../src/server/physics.ts";

test("the physics worker only accepts small same-origin commands for named local rooms", async () => {
  const host = "127.0.0.1:3020";
  const send = (
    headers = {},
    body = { room: "attic", session: crypto.randomUUID() },
  ) => {
    const data = JSON.stringify(body);
    return postPhysics(
      new Request("http://" + host + "/api/physics", {
        method: "POST",
        headers: {
          host,
          "content-type": "application/json",
          "content-length": String(data.length),
          ...headers,
        },
        body: data,
      }),
    );
  };
  assert.equal((await send({ host: "outside" })).status, 403);
  assert.equal((await send({ origin: "https://example.org" })).status, 403);
  assert.equal((await send({ "content-type": "text/plain" })).status, 415);
  assert.equal((await send({ "content-length": "300000" })).status, 413);
  assert.equal(
    (await send({}, { room: "../other", session: crypto.randomUUID() })).status,
    400,
  );
  assert.equal((await send({}, { room: "attic" })).status, 400);
});
