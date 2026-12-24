import { API_URL, sameOrigin, sessionToken } from "@/lib/session";

// Forwards the browser's /api/* calls to FastAPI, adding the session token from the
// httpOnly cookie. Only these API areas are reachable; FastAPI checks every permission.
const ALLOWED = ["auth/me", "chat", "me", "admin"];

async function forward(req: Request, ctx: { params: Promise<{ path: string[] }> }) {
  const { path } = await ctx.params;
  if (path.some((part) => part === "." || part === "..")) return Response.json({ detail: "Not found." }, { status: 404 });
  const joined = path.map(encodeURIComponent).join("/");
  if (!ALLOWED.some((prefix) => joined === prefix || joined.startsWith(`${prefix}/`))) {
    return Response.json({ detail: "Not found." }, { status: 404 });
  }
  if (req.method !== "GET" && !sameOrigin(req)) {
    return Response.json({ detail: "Cross-site request blocked." }, { status: 403 });
  }

  const headers: Record<string, string> = {};
  const token = await sessionToken();
  if (token) headers.Authorization = `Bearer ${token}`;
  const contentType = req.headers.get("content-type");
  if (contentType) headers["content-type"] = contentType;

  let upstream: Response;
  try {
    upstream = await fetch(`${API_URL}/${joined}${new URL(req.url).search}`, {
      method: req.method,
      headers,
      body: req.method === "GET" ? undefined : await req.text(),
      cache: "no-store",
    });
  } catch {
    return Response.json({ detail: "Can't reach the support server. Please try again shortly." }, { status: 503 });
  }

  const out = new Headers({ "content-type": upstream.headers.get("content-type") ?? "application/json" });
  if (out.get("content-type")?.startsWith("text/event-stream")) {
    // no-transform stops compression from holding back the stream.
    out.set("cache-control", "no-cache, no-transform");
    out.set("x-accel-buffering", "no");
  }
  return new Response(upstream.body, { status: upstream.status, headers: out });
}

export { forward as GET, forward as POST };
