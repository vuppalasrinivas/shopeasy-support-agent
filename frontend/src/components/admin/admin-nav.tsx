"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef } from "react";

const LINKS = [
  { href: "/admin/approvals", label: "Approvals" },
  { href: "/admin/tickets", label: "Tickets" },
  { href: "/admin/conversations", label: "Conversations" },
  { href: "/admin/metrics", label: "Metrics" },
  { href: "/admin/evals", label: "Evals" },
];

function Links({ path }: { path: string }) {
  return (
    <ul className="space-y-1">
      {LINKS.map((l) => {
        const active = path === l.href || path.startsWith(`${l.href}/`);
        return (
          <li key={l.href}>
            <Link href={l.href} aria-current={active ? "page" : undefined}
              className={`block rounded-md px-3 py-2 text-sm font-medium ${active ? "bg-indigo-50 text-indigo-800" : "text-slate-700 hover:bg-slate-100"}`}>
              {l.label}
            </Link>
          </li>
        );
      })}
    </ul>
  );
}

// Desktop: a sidebar. Mobile: a menu button in the top bar (a native <details>).
export default function AdminNav({ mobile = false }: { mobile?: boolean }) {
  const path = usePathname();
  const menu = useRef<HTMLDetailsElement>(null);
  useEffect(() => { if (menu.current) menu.current.open = false; }, [path]);

  if (mobile) {
    return (
      <details ref={menu} className="relative md:hidden">
        <summary className="btn-secondary min-h-9 cursor-pointer list-none px-3 py-1" aria-label="Admin menu">☰</summary>
        <nav aria-label="Admin" className="absolute left-0 top-11 w-56 rounded-lg border border-slate-200 bg-white p-2 shadow-lg">
          <Links path={path} />
        </nav>
      </details>
    );
  }
  return (
    <nav aria-label="Admin" className="hidden w-48 shrink-0 md:block">
      <Links path={path} />
    </nav>
  );
}
