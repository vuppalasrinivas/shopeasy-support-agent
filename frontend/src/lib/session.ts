// Server-only helpers. The session token lives in an httpOnly cookie that browser
// JavaScript cannot read; only this Next.js server sees it and forwards it to FastAPI.
import { cookies } from "next/headers";
import { redirect } from "next/navigation";
import type { User } from "./types";

export const SESSION_COOKIE = "shopeasy_session";
export const API_URL = process.env.API_URL ?? "http://127.0.0.1:8000";

export async function sessionToken(): Promise<string | undefined> {
  return (await cookies()).get(SESSION_COOKIE)?.value;
}

export async function getUser(): Promise<User | null> {
  const token = await sessionToken();
  if (!token) return null;
  try {
    const resp = await fetch(`${API_URL}/auth/me`, {
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    return resp.ok ? ((await resp.json()) as User) : null;
  } catch {
    return null;
  }
}

export function homeFor(user: User): string {
  return user.role === "admin" ? "/admin/approvals" : "/chat";
}

// Sends people to the right place. This is for convenience only: the API checks the
// role on every request, so a page shown by mistake still gets no data.
export async function requireRole(role: User["role"]): Promise<User> {
  const user = await getUser();
  if (!user) redirect("/login");
  if (user.role !== role) redirect(homeFor(user));
  return user;
}

// Blocks cross-site form posts: a browser always sends Origin on POST.
export function sameOrigin(req: Request): boolean {
  const origin = req.headers.get("origin");
  if (!origin) return true;
  try {
    return new URL(origin).host === req.headers.get("host");
  } catch {
    return false;
  }
}
