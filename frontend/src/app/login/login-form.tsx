"use client";
import { useState } from "react";
import type { User } from "@/lib/types";

export type DemoAccount = { label: string; role: string; email: string; password: string };

export default function LoginForm({ expired, demo }: { expired: boolean; demo: DemoAccount[] }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(expired ? "Your session has expired. Please sign in again." : null);
  const [busy, setBusy] = useState(false);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const resp = await fetch("/api/auth/login", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ email, password }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        setError(data.detail ?? "Sign in failed.");
        return;
      }
      const user = data.user as User;
      window.location.assign(user.role === "admin" ? "/admin/approvals" : "/chat");
    } catch {
      setError("Can't reach the server. Check your connection and try again.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={submit} className="card space-y-4" noValidate>
      {error && (
        <p role="alert" className="rounded-md bg-rose-50 px-3 py-2 text-sm text-rose-900">
          {error}
        </p>
      )}
      <div>
        <label htmlFor="email" className="mb-1 block text-sm font-medium">Email</label>
        <input id="email" type="email" autoComplete="username" required className="input" value={email}
          onChange={(e) => setEmail(e.target.value)} />
      </div>
      <div>
        <label htmlFor="password" className="mb-1 block text-sm font-medium">Password</label>
        <input id="password" type="password" autoComplete="current-password" required className="input" value={password}
          onChange={(e) => setPassword(e.target.value)} />
      </div>
      <button type="submit" className="btn-primary w-full" disabled={busy || !email || !password}>
        {busy ? "Signing in…" : "Sign in"}
      </button>
      {demo.length > 0 && <fieldset className="border-t border-slate-200 pt-4">
        <legend className="sr-only">Demo accounts</legend>
        <p className="mb-2 text-center text-xs font-medium uppercase tracking-wide text-slate-500">Demo accounts</p>
        <div className="flex flex-wrap justify-center gap-2">
          {demo.map((d) => (
            <button key={d.email} type="button" className="btn-secondary"
              onClick={() => { setEmail(d.email); setPassword(d.password); setError(null); }}
              aria-label={`Fill in the ${d.label} ${d.role} account`}>
              {d.label} <span className="text-xs text-slate-500">({d.role})</span>
            </button>
          ))}
        </div>
      </fieldset>}
    </form>
  );
}
