// Service worker: the only place that talks to the backend (avoids page CSP / CORS issues).
// Settings live in local extension storage (not synced) and the API token is never handed to
// webmail content scripts.

const DEFAULTS = {
  apiUrl: "http://localhost:8001/api", apiToken: "", defaultTone: "default", autoInsert: false,
  processingConsent: false, includeThread: true,
};

const ready = (async () => {
  await chrome.storage.local.setAccessLevel({ accessLevel: "TRUSTED_CONTEXTS" });
  const current = await chrome.storage.local.get("migrated");
  if (!current.migrated) {
    const old = await chrome.storage.sync.get(Object.keys(DEFAULTS));
    await chrome.storage.local.set({ ...DEFAULTS, ...old, processingConsent: false, migrated: true });
    await chrome.storage.sync.remove(Object.keys(DEFAULTS));
  }
})();

function validateUrl(value) {
  const url = new URL(value);
  if (url.username || url.password || url.search || url.hash) throw new Error("Use a plain API URL without credentials or query parameters.");
  if (url.protocol !== "https:" && !(url.protocol === "http:" && ["localhost", "127.0.0.1"].includes(url.hostname))) {
    throw new Error("Remote backends require HTTPS.");
  }
  return url.href.replace(/\/$/, "");
}

async function getSettings() {
  await ready;
  return { ...DEFAULTS, ...(await chrome.storage.local.get(Object.keys(DEFAULTS))) };
}

async function callApi(path, { method = "GET", body, timeoutMs = 120000, headers = {} } = {}) {
  const { apiUrl, apiToken } = await getSettings();
  const base = validateUrl(apiUrl);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${base}${path}`, {
      method, redirect: "error", cache: "no-store", credentials: "omit",
      headers: {
        "Content-Type": "application/json",
        ...(apiToken ? { "X-API-Key": apiToken } : {}),
        ...headers,
      },
      body: body ? JSON.stringify(body) : undefined, signal: controller.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(`${res.status}: ${typeof data.detail === "string" ? data.detail : "Request failed."}`);
    return data;
  } catch (err) {
    if (err.name === "AbortError") throw new Error("The backend took too long to answer.");
    if (err instanceof TypeError) throw new Error("Can't reach the backend. Is it running? Check the API URL in the extension popup.");
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

// Fetch a profile file (e.g. a resume PDF) and hand it to the content script as base64.
async function getAttachment(key) {
  if (!/^[a-z0-9_]+$/.test(key || "")) throw new Error("Bad attachment key.");
  const { apiUrl, apiToken } = await getSettings();
  const res = await fetch(`${validateUrl(apiUrl)}/attachments/${key}`, {
    redirect: "error", cache: "no-store", credentials: "omit",
    headers: apiToken ? { "X-API-Key": apiToken } : {},
  });
  if (!res.ok) throw new Error(`${res.status}: no file for ${key}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  const name = /filename="?([^";]+)"?/.exec(res.headers.get("Content-Disposition") || "")?.[1] || `${key}.pdf`;
  return { name, type: res.headers.get("Content-Type") || "application/pdf", data: btoa(bin) };
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  const popup = sender.url === chrome.runtime.getURL("src/popup.html");
  const handlers = {
    health: () => callApi("/health", { timeoutMs: 25000 }),
    settings: async () => {
      const { apiToken, ...publicSettings } = await getSettings();
      return popup ? { ...publicSettings, apiToken } : publicSettings;
    },
    generate: async () => {
      const settings = await getSettings();
      if (!settings.processingConsent) throw new Error("Open the extension popup and allow email processing first.");
      return callApi("/generate-reply", {
        method: "POST",
        body: { ...msg.payload, thread: settings.includeThread ? (msg.payload.thread || []) : [] },
        headers: msg.noCache ? { "X-No-Cache": "1" } : {},
      });
    },
    feedback: () => callApi("/feedback", { method: "POST", body: msg.payload }),
    attachment: async () => {
      if (!(await getSettings()).processingConsent) throw new Error("Allow email processing in the popup first.");
      return getAttachment(msg.key);
    },
  };
  const handler = handlers[msg.type];
  if (!handler) return false;
  Promise.resolve().then(handler)
    .then((data) => sendResponse({ ok: true, data }))
    .catch((err) => sendResponse({ ok: false, error: err.message }));
  return true; // keep the channel open for the async response
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command !== "generate-reply") return;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.id) chrome.tabs.sendMessage(tab.id, { type: "open-panel" }).catch(() => {});
});
