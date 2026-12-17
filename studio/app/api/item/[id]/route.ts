import { current } from "../../../../src/server/catalog";
import { allowed } from "../../../../src/server/files";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

export async function GET(
  request: Request,
  { params }: { params: Promise<{ id: string }> },
) {
  if (!allowed(request)) return new Response(null, { status: 403 });
  const { id } = await params;
  try {
    const item = current().details.get(id);
    if (!item) return new Response(null, { status: 404 });
    return Response.json(item(), {
      headers: { "Cache-Control": "private, no-store" },
    });
  } catch {
    return Response.json(
      { error: "Incomplete or invalid local files." },
      { status: 409 },
    );
  }
}
