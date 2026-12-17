import { current } from "../../../../src/server/catalog";
import { allowed } from "../../../../src/server/files";
import { playback } from "../../../../src/server/playback";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(
  request: Request,
  { params }: { params: Promise<{ key: string }> },
) {
  if (!allowed(request)) return new Response(null, { status: 403 });
  const { key } = await params;
  try {
    const file = current().media.get(key);
    if (file) return playback(request, file);
  } catch {
    // Keep details about missing local files on the server.
  }
  return new Response(null, { status: 404 });
}
export function HEAD() {
  return new Response(null, { status: 405 });
}
