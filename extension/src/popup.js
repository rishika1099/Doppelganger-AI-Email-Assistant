const FIELDS = ["apiUrl", "apiToken", "defaultTone", "autoInsert"];
const $ = (id) => document.getElementById(id);

function setStatus(text, cls) {
  const s = $("status");
  s.textContent = text;
  s.className = cls || "";
}

async function load() {
  const res = await chrome.runtime.sendMessage({ type: "settings" });
  const st = res.data;
  $("apiUrl").value = st.apiUrl;
  $("apiToken").value = st.apiToken;
  $("defaultTone").value = st.defaultTone;
  $("autoInsert").checked = !!st.autoInsert;
}

async function ensurePermission(apiUrl) {
  // localhost is granted in the manifest; anything else needs an optional host permission.
  const origin = new URL(apiUrl).origin + "/*";
  if (/^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?\/\*$/.test(origin)) return true;
  return chrome.permissions.request({ origins: [origin] });
}

async function save() {
  const values = {
    apiUrl: $("apiUrl").value.trim() || "http://localhost:8001/api",
    apiToken: $("apiToken").value.trim(),
    defaultTone: $("defaultTone").value,
    autoInsert: $("autoInsert").checked,
  };
  try {
    if (!(await ensurePermission(values.apiUrl))) {
      setStatus("Permission to reach that URL was not granted.", "bad");
      return;
    }
  } catch {
    setStatus("That API URL is not valid.", "bad");
    return;
  }
  await chrome.storage.sync.set(values);
  setStatus("Saved ✓", "ok");
  test();
}

async function test() {
  setStatus("Checking backend…");
  const res = await chrome.runtime.sendMessage({ type: "health" });
  if (!res.ok) return setStatus(res.error, "bad");
  const h = res.data;
  setStatus(
    `${h.llm_reachable ? "✅ Backend online" : "⚠️ Backend online, but the LLM is unreachable"}\n` +
      `Model: ${h.provider}/${h.model}\n${h.examples_indexed} examples · ${h.knowledge_indexed} facts · ${h.embedding_backend}`,
    h.llm_reachable ? "ok" : "bad"
  );
}

$("save").addEventListener("click", save);
$("test").addEventListener("click", test);
load().then(test);
void FIELDS;
