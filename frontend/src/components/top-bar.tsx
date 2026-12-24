"use client";
import Link from "next/link";
import { useState } from "react";

export default function TopBar({ name, home, children }: { name: string; home: string; children?: React.ReactNode }) {
  const [busy, setBusy] = useState(false);

  async function signOut() {
    setBusy(true);
    await fetch("/api/auth/logout", { method: "POST" }).catch(() => undefined);
    window.location.assign("/login");
  }

  return (
    <header className="sticky top-0 z-20 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-7xl items-center gap-3 px-4">
        {children}
        <Link href={home} className="font-semibold text-indigo-700">ShopEasy <span className="text-slate-700">Support</span></Link>
        <div className="ml-auto flex items-center gap-3 text-sm">
          <span className="hidden text-slate-700 sm:inline">{name}</span>
          <button type="button" onClick={signOut} disabled={busy} className="btn-secondary min-h-9 px-3 py-1">
            Sign out
          </button>
        </div>
      </div>
    </header>
  );
}
