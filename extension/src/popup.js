const $ = (id) => document.getElementById(id);
const send = (message) => chrome.runtime.sendMessage(message);
let savedUrl = "";

function setStatus(text, cls = "") {
  $("status").textContent = text;
  $("status").className = cls;
}

async function load() {
  const res = await send({ type: "settings" });
  if (!res.ok) throw new Error(res.error);
  const st = res.data;
  for (const name of ["apiUrl", "apiToken", "defaultTone"]) $(name).value = st[name];
  for (const name of ["autoInsert", "processingConsent", "includeThread"]) $(name).checked = !!st[name];
  savedUrl = st.apiUrl;
}

async function save() {
  const apiUrl = $("apiUrl").value.trim().replace(/\/$/, "") || "http://localhost:8001/api";
  const url = new URL(apiUrl);
  const local = ["localhost", "127.0.0.1"].includes(url.hostname);
  if ((url.protocol !== "https:" && !(local && url.protocol === "http:")) || url.username || url.password || url.search || url.hash) {
    throw new Error("Use HTTPS for remote backends, without credentials or query parameters.");
  }
  if (!local && !(await chrome.permissions.request({ origins: [url.origin + "/*"] }))) {
    throw new Error("Permission to reach that URL was not granted.");
  }
  // A token for the previous server must never be sent to a new server.
  if (savedUrl !== apiUrl) $("apiToken").value = "";
  await chrome.storage.local.set({ apiUrl, apiToken: $("apiToken").value.trim(),
    defaultTone: $("defaultTone").value, autoInsert: $("autoInsert").checked,
    processingConsent: $("processingConsent").checked, includeThread: $("includeThread").checked });
  savedUrl = apiUrl;
  setStatus("Settings saved.", "ok");
}

async function test() {
  const res = await send({ type: "health" });
  if (!res.ok) throw new Error(res.error);
  const h = res.data;
  setStatus(`Backend online. Model: ${h.provider}/${h.model}. LLM ${h.llm_reachable ? "reachable" : "unreachable"}.`,
    h.llm_reachable ? "ok" : "bad");
}

function bind(id, fn) {
  $(id).addEventListener("click", async () => {
    $(id).disabled = true;
    try { await fn(); } catch (err) { setStatus(err.message, "bad"); }
    finally { $(id).disabled = false; }
  });
}

$("apiUrl").addEventListener("input", () => { $("processingConsent").checked = false; });
bind("save", save);
bind("test", test);
load().then(test).catch((err) => setStatus(err.message, "bad"));
