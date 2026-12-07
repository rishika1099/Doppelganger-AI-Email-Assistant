const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

function harness(initial = {}) {
  const values = { local: { migrated: true, ...initial }, session: {}, sync: {} };
  const calls = [];
  let handler;
  const area = (name) => ({
    setAccessLevel: async () => {},
    get: async (keys) => Object.fromEntries((Array.isArray(keys) ? keys : [keys]).filter(k => k in values[name]).map(k => [k, values[name][k]])),
    set: async (data) => Object.assign(values[name], data),
    remove: async (keys) => { for (const key of keys) delete values[name][key]; },
    clear: async () => { values[name] = {}; },
  });
  const chrome = {
    storage: { local: area("local"), session: area("session"), sync: area("sync") },
    runtime: { getURL: path => `chrome-extension://test/${path}`, onMessage: { addListener: fn => { handler = fn; } } },
    commands: { onCommand: { addListener: () => {} } },
  };
  const context = vm.createContext({ chrome, URL, AbortController, setTimeout, clearTimeout, btoa,
    fetch: async (url, options) => {
      calls.push({ url, ...options });
      return {
        ok: true, json: async () => ({ status: "ok" }),
        arrayBuffer: async () => new TextEncoder().encode("%PDF-1.4").buffer,
        headers: { get: (k) => (k === "Content-Disposition" ? 'inline; filename="resume.pdf"' : "application/pdf") },
      };
    },
  });
  vm.runInContext(fs.readFileSync(require("node:path").join(__dirname, "../src/background.js"), "utf8"), context);
  const message = (msg, popup = false) => new Promise(resolve => {
    if (!handler(msg, { url: popup ? chrome.runtime.getURL("src/popup.html") : "https://mail.google.com/" }, resolve)) resolve(null);
  });
  return { values, calls, message };
}

test("content scripts never see the API token, but the popup does", async () => {
  const h = harness({ apiToken: "LOCAL_SECRET" });
  const response = await h.message({ type: "settings" });
  assert.equal(response.ok, true);
  assert.equal(response.data.apiToken, undefined);
  assert.equal((await h.message({ type: "settings" }, true)).data.apiToken, "LOCAL_SECRET");
  assert.equal(await h.message({ type: "unknown" }), null);
});

test("consent blocks transmission; the thread is sent unless turned off", async () => {
  const h = harness();
  assert.equal((await h.message({ type: "generate", payload: { body: "private" } })).ok, false);
  assert.equal(h.calls.length, 0);
  h.values.local.processingConsent = true;
  await h.message({ type: "generate", payload: { body: "private", thread: [1, 2, 3] } });
  assert.deepEqual(JSON.parse(h.calls[0].body).thread, [1, 2, 3]);
  h.values.local.includeThread = false;
  await h.message({ type: "generate", payload: { body: "private", thread: [1, 2, 3] }, noCache: true });
  assert.deepEqual(JSON.parse(h.calls[1].body).thread, []);
  assert.equal(h.calls[1].headers["X-No-Cache"], "1");
  assert.equal(h.calls[1].redirect, "error");
  assert.equal(h.calls[1].credentials, "omit");
});

test("remote HTTP is rejected before sending data", async () => {
  const h = harness({ apiUrl: "http://insecure.example/api", processingConsent: true });
  const result = await h.message({ type: "generate", payload: { body: "private" } });
  assert.equal(result.ok, false);
  assert.equal(h.calls.length, 0);
});

test("legacy credentials migrate out of synchronized storage", async () => {
  const h = harness({ migrated: false });
  h.values.sync = { apiToken: "OLD_SECRET", processingConsent: true };
  await h.message({ type: "settings" });
  assert.equal(h.values.local.apiToken, "OLD_SECRET");
  assert.equal(h.values.local.processingConsent, false);
  assert.equal(h.values.sync.apiToken, undefined);
});

test("attachments need consent, a safe key, and come back as base64", async () => {
  const h = harness({ apiToken: "LOCAL_SECRET" });
  assert.equal((await h.message({ type: "attachment", key: "ds_resume" })).ok, false);
  h.values.local.processingConsent = true;
  assert.equal((await h.message({ type: "attachment", key: "../profile" })).ok, false);
  assert.equal(h.calls.length, 0);
  const res = await h.message({ type: "attachment", key: "ds_resume" });
  assert.equal(res.ok, true);
  assert.deepEqual({ ...res.data }, { name: "resume.pdf", type: "application/pdf", data: btoa("%PDF-1.4") });
  assert.equal(h.calls[0].url, "http://localhost:8001/api/attachments/ds_resume");
  assert.equal(h.calls[0].headers["X-API-Key"], "LOCAL_SECRET");
});
