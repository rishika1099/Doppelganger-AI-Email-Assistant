// Service worker: the only place that talks to the backend (avoids page CSP / CORS issues).

const DEFAULTS = {
  apiUrl: "http://localhost:8001/api",
  apiToken: "",
  defaultTone: "default",
  autoInsert: false,
};

async function getSettings() {
  return { ...DEFAULTS, ...(await chrome.storage.sync.get(Object.keys(DEFAULTS))) };
}

async function callApi(path, { method = "GET", body, timeoutMs = 120000, headers = {} } = {}) {
  const { apiUrl, apiToken } = await getSettings();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${apiUrl.replace(/\/$/, "")}${path}`, {
      method,
      headers: {
        "Content-Type": "application/json",
        ...(apiToken ? { "X-API-Key": apiToken } : {}),
        ...headers,
      },
      body: body ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const detail = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg).join("; ")
        : data.detail || res.statusText;
      throw new Error(`${res.status}: ${detail}`);
    }
    return data;
  } catch (err) {
    if (err.name === "AbortError") throw new Error("The backend took too long to answer.");
    if (err instanceof TypeError) {
      throw new Error("Can't reach the backend. Is it running? Check the API URL in the extension popup.");
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  const handlers = {
    health: () => callApi("/health", { timeoutMs: 25000 }),
    settings: () => getSettings(),
    generate: () =>
      callApi("/generate-reply", {
        method: "POST",
        body: msg.payload,
        headers: msg.noCache ? { "X-No-Cache": "1" } : {},
      }),
    feedback: () => callApi("/feedback", { method: "POST", body: msg.payload }),
  };
  const handler = handlers[msg.type];
  if (!handler) return false;
  handler()
    .then((data) => sendResponse({ ok: true, data }))
    .catch((err) => sendResponse({ ok: false, error: err.message }));
  return true; // keep the channel open for the async response
});

chrome.commands.onCommand.addListener(async (command) => {
  if (command !== "generate-reply") return;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  if (tab?.id) chrome.tabs.sendMessage(tab.id, { type: "open-panel" }).catch(() => {});
});

chrome.runtime.onInstalled.addListener(async () => {
  const current = await chrome.storage.sync.get(Object.keys(DEFAULTS));
  await chrome.storage.sync.set({ ...DEFAULTS, ...current });
});
