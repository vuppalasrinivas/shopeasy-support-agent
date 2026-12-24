import type { Metadata } from "next";
import { redirect } from "next/navigation";
import { getUser, homeFor } from "@/lib/session";
import LoginForm, { type DemoAccount } from "./login-form";

export const metadata: Metadata = { title: "Sign in" };

// The demo logins (one admin, two customers) are shown on purpose in this portfolio
// project. Their passwords come from the same settings the API seeds them with.
// SHOW_DEMO_ACCOUNTS=false hides them.
function demoAccounts(): DemoAccount[] {
  if (process.env.SHOW_DEMO_ACCOUNTS === "false") return [];
  const customer = process.env.DEMO_CUSTOMER_PASSWORD ?? "demo-customer";
  return [
    { label: "Alice", role: "customer", email: "alice@example.com", password: customer },
    { label: "Bob", role: "customer", email: "bob@example.com", password: customer },
    { label: "Admin", role: "admin", email: "admin@shopeasy.test", password: process.env.DEMO_ADMIN_PASSWORD ?? "demo-admin" },
  ];
}

export default async function LoginPage({ searchParams }: { searchParams: Promise<{ expired?: string }> }) {
  const user = await getUser();
  if (user) redirect(homeFor(user));
  const { expired } = await searchParams;
  return (
    <main id="main" className="flex min-h-screen items-center justify-center px-4 py-12">
      <div className="w-full max-w-sm">
        <h1 className="mb-1 text-center text-2xl font-semibold">ShopEasy Support</h1>
        <p className="mb-6 text-center text-sm text-slate-600">Sign in to chat with support or review requests.</p>
        <LoginForm expired={expired === "1"} demo={demoAccounts()} />
      </div>
    </main>
  );
}
