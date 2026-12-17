import { current } from "../../../../src/server/catalog";
import { allowed, stream } from "../../../../src/server/files";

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
    if (file) return stream(request, file);
  } catch {
    // Do not disclose absolute paths, including filesystem error messages.
  }
  return new Response(null, { status: 404 });
}
export const HEAD = GET;
