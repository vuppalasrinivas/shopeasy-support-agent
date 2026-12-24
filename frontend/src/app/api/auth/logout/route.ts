import { cookies } from "next/headers";
import { API_URL, SESSION_COOKIE, sameOrigin } from "@/lib/session";

export async function POST(req: Request) {
  if (!sameOrigin(req)) return Response.json({ detail: "Cross-site request blocked." }, { status: 403 });
  const store = await cookies();
  const token = store.get(SESSION_COOKIE)?.value;
  if (token) {
    // End the session on the server too, not only in this browser.
    await fetch(`${API_URL}/auth/logout`, {
      method: "POST",
      headers: { Authorization: `Bearer ${token}` },
    }).catch(() => undefined);
  }
  store.delete(SESSION_COOKIE);
  return new Response(null, { status: 204 });
}
