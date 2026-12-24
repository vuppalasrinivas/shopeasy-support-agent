import AdminNav from "@/components/admin/admin-nav";
import TopBar from "@/components/top-bar";
import { requireRole } from "@/lib/session";

export default async function AdminLayout({ children }: { children: React.ReactNode }) {
  const user = await requireRole("admin");
  return (
    <>
      <TopBar name={user.name} home="/admin/approvals"><AdminNav mobile /></TopBar>
      <div className="mx-auto flex max-w-7xl gap-6 px-4 py-6">
        <AdminNav />
        <main id="main" className="min-w-0 flex-1">{children}</main>
      </div>
    </>
  );
}
