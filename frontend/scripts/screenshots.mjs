// Takes the README screenshots by driving an installed Google Chrome over the DevTools
// protocol (Node's built-in WebSocket; no extra packages). It walks the main flow:
// customers chat, a refund waits for approval, the admin approves it, the customer sees it.
//
//   node scripts/screenshots.mjs [base-url] [out-dir]
//
// Expects the frontend at base-url (default http://127.0.0.1:3000) backed by an API with
// fresh demo data, e.g. `python -m tests.demo_server`.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const BASE = process.argv[2] ?? "http://127.0.0.1:3000";
const OUT = resolve(process.argv[3] ?? "../docs/screenshots");
const CHROME = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const PORT = 9333;
const DESKTOP = { width: 1280, height: 860, deviceScaleFactor: 1, mobile: false };
const PHONE = { width: 390, height: 844, deviceScaleFactor: 2, mobile: true };

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
mkdirSync(OUT, { recursive: true });

const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, "--no-first-run",
  "--hide-scrollbars", `--user-data-dir=${mkdtempSync(join(tmpdir(), "shopeasy-shots-"))}`, "about:blank"],
  { stdio: "ignore" });

let pages;
for (let i = 0; i < 50 && !pages; i++) {
  await sleep(200);
  pages = await fetch(`http://127.0.0.1:${PORT}/json/list`).then((r) => r.json()).catch(() => undefined);
}
const ws = new WebSocket(pages.find((p) => p.type === "page").webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));

let nextId = 0;
const pending = new Map();
const waiters = [];
ws.addEventListener("message", ({ data }) => {
  const msg = JSON.parse(data);
  if (msg.id !== undefined) {
    const p = pending.get(msg.id);
    pending.delete(msg.id);
    msg.error ? p.reject(new Error(msg.error.message)) : p.resolve(msg.result);
  } else {
    for (const w of waiters.filter((w) => w.method === msg.method)) { waiters.splice(waiters.indexOf(w), 1); w.resolve(); }
  }
});
const send = (method, params = {}) => new Promise((resolve, reject) => {
  const id = ++nextId;
  pending.set(id, { resolve, reject });
  ws.send(JSON.stringify({ id, method, params }));
});
const event = (method) => new Promise((resolve) => waiters.push({ method, resolve }));

async function evaluate(expression) {
  const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? expression);
  return r.result.value;
}

async function open(path, device = DESKTOP) {
  await send("Emulation.setDeviceMetricsOverride", device);
  const loaded = event("Page.loadEventFired");
  await send("Page.navigate", { url: BASE + path });
  await loaded;
  await sleep(1200); // client-side data loads
}

async function shot(name, { full = false } = {}) {
  if (full) {
    // Grow the window to the page height, let the charts re-measure, then capture.
    const { cssContentSize } = await send("Page.getLayoutMetrics");
    await send("Emulation.setDeviceMetricsOverride", { ...DESKTOP, height: Math.min(Math.ceil(cssContentSize.height), 2400) });
    await sleep(1000);
  }
  const { data } = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(OUT, `${name}.png`), Buffer.from(data, "base64"));
  if (full) await send("Emulation.setDeviceMetricsOverride", DESKTOP);
  console.log(`saved ${name}.png`);
}

async function login(email, password) {
  await send("Network.clearBrowserCookies");
  await open("/login");
  const status = await evaluate(`fetch("/api/auth/login", {method: "POST", headers: {"content-type": "application/json"},
    body: JSON.stringify({email: ${JSON.stringify(email)}, password: ${JSON.stringify(password)}})}).then(r => r.status)`);
  if (status !== 200) throw new Error(`login ${email}: ${status}`);
}

// Types into the chat box the way a person would (React needs the native setter + input event).
async function say(text) {
  await evaluate(`(() => {
    const box = document.querySelector("#message");
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value").set.call(box, ${JSON.stringify(text)});
    box.dispatchEvent(new Event("input", { bubbles: true }));
  })()`);
  await sleep(100);
  await evaluate(`document.querySelector("form button[type=submit]").click()`);
  for (let i = 0; i < 100; i++) {
    await sleep(200);
    if (await evaluate(`!document.querySelector("[aria-busy=true]") && !document.querySelector("#message").disabled`)) break;
  }
  await sleep(300);
}

const click = (selector, text) => evaluate(`(() => {
  const el = [...document.querySelectorAll(${JSON.stringify(selector)})].find(e => e.textContent.includes(${JSON.stringify(text)}));
  if (!el) throw new Error("not found: " + ${JSON.stringify(text)});
  el.click();
})()`);

try {
  await send("Page.enable");
  await send("Network.enable");

  await open("/login");
  await shot("login");

  // Alice: an order question, a policy question with a citation, then a refund request.
  await login("alice@example.com", "demo-customer");
  await open("/chat");
  await say("Where is my order ORD-10004?");
  await say("Which countries do you ship to?");
  await say("I'd like a refund for ORD-10001, the headphones stopped working.");
  await click("button[aria-label='Helpful']", "👍");
  await sleep(500);
  await shot("chat-refund-waiting");
  await click("button", "[1]");
  await sleep(400);
  await shot("chat-citation");
  await evaluate(`document.querySelector("dialog").close()`);

  await open("/chat", PHONE);
  await say("Where is my order ORD-10004?");
  await shot("chat-mobile");

  // Bob: a refund the tools refuse, and a request for a person (a ticket).
  await login("bob@example.com", "demo-customer");
  await open("/chat");
  await say("Can I get a refund for ORD-10006?");
  await say("Please get a human to look at my smart watch, it keeps restarting.");

  // Admin.
  await login("admin@shopeasy.test", "demo-admin");
  await open("/admin/approvals");
  await click("summary", "Conversation");
  await sleep(800);
  await shot("admin-approvals", { full: true });
  await open("/admin/tickets");
  await shot("admin-tickets");
  await open("/admin/conversations");
  await evaluate(`document.querySelector("table a").click()`);
  await sleep(1500);
  await shot("admin-conversation", { full: true });
  await open("/admin/metrics");
  await shot("admin-metrics", { full: true });
  await open("/admin/evals");
  await shot("admin-evals");

  // The admin approves; Alice sees the new status.
  await open("/admin/approvals");
  await click("button", "Approve");
  await sleep(800);
  await shot("admin-approved");
  await login("alice@example.com", "demo-customer");
  await open("/chat");
  await shot("chat-approved");
} finally {
  ws.close();
  chrome.kill();
}
