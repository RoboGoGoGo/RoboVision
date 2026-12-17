import { current } from "../../../src/server/catalog";
import { allowed } from "../../../src/server/files";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export function GET(request: Request) {
  if (!allowed(request)) return new Response(null, { status: 403 });
  try {
    const { catalog } = current(
      new URL(request.url).searchParams.has("refresh"),
    );
    const headers = {
      "Cache-Control": "private, no-cache",
      ETag: '"' + catalog.revision + '"',
      "X-RoboVision-Studio": "1",
    };
    if (request.headers.get("if-none-match") === headers.ETag)
      return new Response(null, { status: 304, headers });
    return Response.json(catalog, { headers });
  } catch {
    return Response.json(
      { error: "Cannot read the configured local folders." },
      { status: 503 },
    );
  }
}
