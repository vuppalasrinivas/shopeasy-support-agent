import { cookies } from "next/headers";
import { API_URL, SESSION_COOKIE, sameOrigin } from "@/lib/session";

// Logs in against FastAPI and keeps the session token in an httpOnly cookie.
// The browser gets the user's name and role, never the token.
export async function POST(req: Request) {
  if (!sameOrigin(req)) return Response.json({ detail: "Cross-site request blocked." }, { status: 403 });
  const body = (await req.json().catch(() => null)) as { email?: string; password?: string } | null;

  let upstream: Response;
  try {
    upstream = await fetch(`${API_URL}/auth/login`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ email: body?.email ?? "", password: body?.password ?? "" }),
      cache: "no-store",
    });
  } catch {
    return Response.json({ detail: "Can't reach the support server. Please try again shortly." }, { status: 503 });
  }
  const data = await upstream.json().catch(() => ({}));
  if (!upstream.ok) {
    const detail = typeof data.detail === "string" ? data.detail : "Please enter your email and password.";
    return Response.json({ detail }, { status: upstream.status });
  }

  (await cookies()).set(SESSION_COOKIE, data.token, {
    httpOnly: true,
    sameSite: "lax",
    secure: new URL(req.url).protocol === "https:",
    path: "/",
    maxAge: 8 * 60 * 60, // matches SESSION_TTL_HOURS; the API is the one that enforces it
  });
  return Response.json({ user: data.user });
}
