import type { Metadata } from "next";
import ChatApp from "@/components/chat/chat-app";
import TopBar from "@/components/top-bar";
import { requireRole } from "@/lib/session";

export const metadata: Metadata = { title: "Chat" };

export default async function ChatPage() {
  const user = await requireRole("customer");
  return (
    <>
      <TopBar name={user.name} home="/chat" />
      <ChatApp firstName={user.name.split(" ")[0]} customerId={user.customer_id ?? ""} />
    </>
  );
}
