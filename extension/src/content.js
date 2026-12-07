// Injects an "AI reply" button next to every open reply editor and a panel to review drafts.
// UI lives in a shadow root so Gmail / Outlook CSS cannot break it (and vice versa).
(() => {
  "use strict";
  const { adapterFor, buildPayload, visible } = globalThis.AIEA;
  const adapter = adapterFor(location.hostname);
  if (!adapter) return;

  const BTN_ATTR = "data-aiea-attached";
  let lastEditor = null;
  let panel = null;
  let lastResult = null;
  let lastPayload = null;

  const send = (msg) =>
    new Promise((resolve) => {
      try {
        chrome.runtime.sendMessage(msg, (res) =>
          resolve(res || { ok: false, error: chrome.runtime.lastError?.message || "No response" })
        );
      } catch (e) {
        resolve({ ok: false, error: "Extension was reloaded. Refresh this tab." });
      }
    });

  // ---------- editor buttons ----------
  const BTN_STYLE = `<style>
        button{font:500 12px system-ui,sans-serif;border:1px solid #cfe3bf;background:#f0f6ea;color:#2f5a20;
          border-radius:999px;padding:5px 12px;cursor:pointer}
        button:hover{background:#e3efd8}</style>`;

  function makeButton(onClick, css) {
    const host = document.createElement("div");
    host.style.cssText = css;
    const shadow = host.attachShadow({ mode: "open" });
    shadow.innerHTML = `${BTN_STYLE}<button type="button" title="Draft a reply (Alt+Shift+R)">🧌 Ask Doppelgänger</button>`;
    shadow.querySelector("button").addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      onClick();
    });
    return host;
  }

  // Wait for a new visible reply editor after clicking the mail client's own Reply button.
  function waitForEditor(timeoutMs = 4000) {
    return new Promise((resolve) => {
      const start = Date.now();
      const tick = () => {
        const ed = [...document.querySelectorAll(adapter.editorSelector)].find(visible);
        if (ed || Date.now() - start > timeoutMs) return resolve(ed || null);
        setTimeout(tick, 100);
      };
      tick();
    });
  }

  function attachButtons() {
    if (adapter.replyButtonSelector) {
      for (const reply of document.querySelectorAll(adapter.replyButtonSelector)) {
        if (reply.hasAttribute(BTN_ATTR) || !visible(reply)) continue;
        reply.setAttribute(BTN_ATTR, "1");
        const host = makeButton(async () => {
          // Gmail listens for the full mouse sequence, not just click.
          for (const type of ["mousedown", "mouseup", "click"]) {
            reply.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, view: window }));
          }
          const ed = await waitForEditor();
          if (ed) {
            lastEditor = ed;
            ed.focus();
          }
          openPanel();
        }, "display:inline-block;vertical-align:middle;margin-left:8px;");
        reply.parentElement?.appendChild(host);
      }
    }
    for (const editor of document.querySelectorAll(adapter.editorSelector)) {
      if (editor.hasAttribute(BTN_ATTR) || !visible(editor)) continue;
      editor.setAttribute(BTN_ATTR, "1");
      editor.addEventListener("focus", () => (lastEditor = editor));
      // Where the mail client has its own Reply button, our button lives beside that instead.
      if (adapter.replyButtonSelector) continue;
      const host = makeButton(() => {
        lastEditor = editor;
        openPanel();
      }, "display:flex;justify-content:flex-end;margin:4px 8px;");
      editor.parentElement?.insertBefore(host, editor);
    }
  }

  new MutationObserver(() => requestAnimationFrame(attachButtons)).observe(document.body, {
    childList: true,
    subtree: true,
  });
  attachButtons();

  chrome.runtime.onMessage.addListener((msg) => {
    if (msg.type === "open-panel") openPanel();
  });

  // ---------- panel ----------
  function el(tag, attrs = {}, text) {
    const n = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function buildPanel() {
    const host = document.createElement("div");
    host.style.cssText = "position:fixed;right:20px;bottom:20px;z-index:2147483646;";
    const root = host.attachShadow({ mode: "open" });
    root.innerHTML = `<style>
      :host{all:initial}
      .p{width:400px;max-height:78vh;display:flex;flex-direction:column;background:#fff;color:#111827;
        font:13px/1.45 system-ui,-apple-system,sans-serif;border:1px solid #e5e7eb;border-radius:14px;
        box-shadow:0 12px 40px rgba(0,0,0,.18);overflow:hidden}
      header{display:flex;align-items:center;justify-content:space-between;padding:10px 14px;
        background:linear-gradient(90deg,#3f6b2c,#7aaa52);color:#fff;font-weight:600;cursor:move;user-select:none;
        touch-action:none}
      header button{background:none;border:0;color:#fff;font-size:18px;cursor:pointer}
      .body{padding:12px 14px;overflow:auto;display:flex;flex-direction:column;gap:10px}
      .row{display:flex;gap:8px}
      select,input,textarea{font:inherit;border:1px solid #d1d5db;border-radius:8px;padding:6px 8px;color:#111827;background:#fff}
      input{flex:1}
      textarea{width:100%;box-sizing:border-box;min-height:170px;resize:vertical}
      .btn{font:inherit;font-weight:600;border-radius:8px;padding:7px 12px;cursor:pointer;border:1px solid #d1d5db;background:#fff}
      .primary{background:#4d7a35;border-color:#4d7a35;color:#fff}
      .btn:disabled{opacity:.6;cursor:default}
      .chips{display:flex;flex-wrap:wrap;gap:5px}
      .chip{font-size:11px;padding:2px 8px;border-radius:999px;background:#f3f4f6;color:#374151}
      .chip.a{background:#ecfdf5;color:#065f46}
      .conf{height:6px;border-radius:3px;background:#e5e7eb;overflow:hidden}
      .conf>div{height:100%}
      .muted{color:#6b7280;font-size:12px}
      .warn{background:#fffbeb;color:#92400e;border-radius:8px;padding:6px 8px;font-size:12px}
      .err{background:#fef2f2;color:#991b1b;border-radius:8px;padding:8px}
      details{font-size:12px;color:#374151}
      details li{margin:4px 0}
      .spin{display:inline-block;width:12px;height:12px;border:2px solid #cfe3bf;border-top-color:#4d7a35;
        border-radius:50%;animation:s 0.8s linear infinite;vertical-align:-2px;margin-right:6px}
      @keyframes s{to{transform:rotate(360deg)}}
    </style>
    <div class="p">
      <header><span>🧌 Doppelgänger</span><button class="close" title="Close">×</button></header>
      <div class="body">
        <div class="row">
          <select class="tone" title="Tone">
            <option value="default">Your usual tone</option><option value="formal">Formal</option>
            <option value="friendly">Friendly</option><option value="concise">Concise</option>
            <option value="enthusiastic">Enthusiastic</option>
          </select>
          <input class="instr" placeholder="Optional steer, e.g. decline politely" maxlength="500">
        </div>
        <button class="btn primary gen">Generate reply</button>
        <div class="out"></div>
      </div>
    </div>`;
    root.querySelector(".close").onclick = () => host.remove();
    makeDraggable(host, root.querySelector("header"));
    root.querySelector(".gen").onclick = () => generate(root, false);
    root.querySelector(".instr").addEventListener("keydown", (e) => {
      if (e.key === "Enter") generate(root, true);
    });
    document.body.appendChild(host);
    return { host, root };
  }

  // Open the panel beside the reply box (right of it if there is room, otherwise over its right edge).
  function placeNear(host, editor) {
    if (!editor) return;
    const r = editor.getBoundingClientRect();
    const w = 400, gap = 12, pad = 8;
    let left = r.right + gap + w <= innerWidth - pad ? r.right + gap : r.right - w;
    left = Math.max(pad, Math.min(left, innerWidth - w - pad));
    const h = host.offsetHeight || 300;
    const top = Math.max(pad, Math.min(r.top - 40, innerHeight - h - pad));
    host.style.right = host.style.bottom = "auto";
    host.style.left = `${left}px`;
    host.style.top = `${top}px`;
  }

  // Drag the panel around by its header; it always stays on screen.
  function makeDraggable(host, handle) {
    handle.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || e.target.closest("button")) return;
      e.preventDefault();
      const r = host.getBoundingClientRect();
      const dx = e.clientX - r.left;
      const dy = e.clientY - r.top;
      handle.setPointerCapture(e.pointerId);
      const move = (ev) => {
        const left = Math.min(Math.max(ev.clientX - dx, 0), innerWidth - r.width);
        const top = Math.min(Math.max(ev.clientY - dy, 0), innerHeight - 40);
        host.style.right = host.style.bottom = "auto";
        host.style.left = `${left}px`;
        host.style.top = `${top}px`;
      };
      const up = () => {
        handle.removeEventListener("pointermove", move);
        handle.removeEventListener("pointerup", up);
        handle.removeEventListener("pointercancel", up);
      };
      handle.addEventListener("pointermove", move);
      handle.addEventListener("pointerup", up);
      handle.addEventListener("pointercancel", up);
    });
  }

  async function openPanel() {
    if (!panel || !panel.host.isConnected) {
      panel = buildPanel();
      placeNear(panel.host, currentEditor());
      const res = await send({ type: "settings" });
      if (res.ok) panel.root.querySelector(".tone").value = res.data.defaultTone || "default";
    }
    generate(panel.root, false);
  }

  async function generate(root, noCache) {
    const out = root.querySelector(".out");
    const btn = root.querySelector(".gen");
    const thread = adapter.extractThread(document);
    const payload = buildPayload(thread, String(window.getSelection() || ""));
    if (!payload) {
      out.replaceChildren(
        el("div", { class: "err" }, "Couldn't find an open email. Open a message (or select its text) and try again.")
      );
      return;
    }
    payload.tone = root.querySelector(".tone").value;
    payload.instructions = root.querySelector(".instr").value.trim();
    lastPayload = payload;

    btn.disabled = true;
    out.innerHTML = '<div class="muted"><span class="spin"></span>Reading the thread and drafting…</div>';
    const res = await send({ type: "generate", payload, noCache });
    btn.disabled = false;
    btn.textContent = "Regenerate";
    if (!res.ok) {
      out.replaceChildren(el("div", { class: "err" }, res.error));
      return;
    }
    lastResult = res.data;
    render(root, res.data);
    const { data: settings } = await send({ type: "settings" });
    if (settings?.autoInsert) {
      insertDraft(res.data.draft_reply);
      attachFiles(root, res.data.attachments);
    }
  }

  function render(root, r) {
    const out = root.querySelector(".out");
    out.replaceChildren();

    const chips = el("div", { class: "chips" });
    r.intents.forEach((i) => chips.append(el("span", { class: "chip" }, i.replace(/_/g, " "))));
    r.artifacts.forEach((a) => chips.append(el("span", { class: "chip a" }, "📎 " + a.replace(/_/g, " "))));
    out.append(chips);

    const pct = Math.round(r.confidence * 100);
    const color = pct >= 75 ? "#10b981" : pct >= 50 ? "#f59e0b" : "#ef4444";
    const conf = el("div", { class: "conf", title: JSON.stringify(r.confidence_breakdown) });
    const bar = el("div");
    bar.style.cssText = `width:${pct}%;background:${color}`;
    conf.append(bar);
    out.append(
      el("div", { class: "muted" }, `Confidence ${pct}% · ${r.model} · ${r.strategy}${r.candidates_considered > 1 ? ` (best of ${r.candidates_considered})` : ""} · ${r.cached ? "cached" : r.latency_ms + " ms"}`),
      conf
    );

    for (const w of r.warnings) out.append(el("div", { class: "warn" }, "⚠️ " + w));

    const ta = el("textarea", { class: "draft", spellcheck: "true" });
    ta.value = r.draft_reply;
    out.append(ta);

    const actions = el("div", { class: "row" });
    const ins = el("button", { class: "btn primary" }, "Insert");
    const copy = el("button", { class: "btn" }, "Copy");
    const save = el("button", { class: "btn", title: "Teach the assistant: save this as an example of your style" }, "👍 Save as example");
    ins.onclick = () => {
      insertDraft(ta.value);
      attachFiles(root, r.attachments);
    };
    copy.onclick = async () => {
      await navigator.clipboard.writeText(ta.value);
      copy.textContent = "Copied ✓";
    };
    save.onclick = async () => {
      save.disabled = true;
      const finalText = editorText() || ta.value;
      const res = await send({
        type: "feedback",
        payload: {
          subject: lastPayload?.subject || "",
          sender: lastPayload?.sender || "",
          body: lastPayload?.body || "",
          final_reply: finalText,
          intents: lastResult?.intents || [],
          artifacts: lastResult?.artifacts || [],
          topic: lastResult?.topic || "",
          draft_id: lastResult?.draft_id || "",
          save_as_example: true,
        },
      });
      save.textContent = res.ok
        ? `Saved ✓${res.data.reward != null ? ` · kept ${Math.round(res.data.reward * 100)}% of draft` : ""}`
        : "Failed";
      if (!res.ok) save.title = res.error;
    };
    actions.append(ins, copy, save);
    out.append(actions);

    if (r.sources.examples.length || r.sources.knowledge.length) {
      const det = el("details");
      det.append(el("summary", {}, "Why this draft? (retrieved context)"));
      const ul = el("ul");
      r.sources.examples.forEach((e) => ul.append(el("li", {}, `✉️ ${e.subject} (${e.score.toFixed(2)})`)));
      r.sources.knowledge.forEach((k) => ul.append(el("li", {}, `📚 ${k.text.split("\n")[0]}`)));
      det.append(ul);
      out.append(det);
    }
  }

  function currentEditor() {
    if (lastEditor && lastEditor.isConnected) return lastEditor;
    return [...document.querySelectorAll(adapter.editorSelector)].find(visible) || null;
  }

  function editorText() {
    const ed = currentEditor();
    return ed ? globalThis.AIEA.cleanText(ed.innerText) : "";
  }

  // Attach profile files (resume PDFs) by dropping them on the reply box, the way a drag and drop would.
  // Each file is attached once per reply box; if the drop fails, the link in the draft still works.
  const attachedTo = new WeakMap();

  async function attachFiles(root, keys) {
    const ed = currentEditor();
    if (!ed || !keys?.length) return;
    const done = attachedTo.get(ed) || new Set();
    attachedTo.set(ed, done);
    const out = root.querySelector(".out");
    for (const key of keys) {
      if (done.has(key)) continue;
      done.add(key);
      const res = await send({ type: "attachment", key });
      if (!res.ok) {
        out.append(el("div", { class: "warn" }, `⚠️ Couldn't attach ${key.replace(/_/g, " ")}: ${res.error}`));
        continue;
      }
      const bytes = Uint8Array.from(atob(res.data.data), (c) => c.charCodeAt(0));
      const file = new File([bytes], res.data.name, { type: res.data.type });
      await dropFile(ed, file);
      out.append(el("div", { class: "muted" }, `📄 Attached ${res.data.name}`));
    }
  }

  // Gmail shows a "Drop files here" overlay on dragenter and only accepts the drop on that overlay,
  // so drag over the editor first, then drop on whatever sits at that point.
  async function dropFile(ed, file) {
    const dt = new DataTransfer();
    dt.items.add(file);
    const r = ed.getBoundingClientRect();
    const x = Math.min(Math.max(r.left + 40, 0), innerWidth - 1);
    const y = Math.min(Math.max(r.top + 40, 0), innerHeight - 1);
    const fire = (node, type) =>
      node.dispatchEvent(new DragEvent(type, { bubbles: true, cancelable: true, dataTransfer: dt, clientX: x, clientY: y }));
    fire(ed, "dragenter");
    fire(ed, "dragover");
    await new Promise((res) => setTimeout(res, 300));
    const target = document.elementFromPoint(x, y) || ed;
    for (const type of ["dragenter", "dragover", "drop"]) fire(target, type);
    await new Promise((res) => setTimeout(res, 300));
  }

  function insertDraft(text) {
    const ed = currentEditor();
    if (!ed) {
      navigator.clipboard.writeText(text).catch(() => {});
      alert("Open a reply box first. The draft was copied to your clipboard.");
      return;
    }
    ed.focus();
    // Put the caret at the very start so quoted history (if any) stays below the reply.
    const range = document.createRange();
    range.setStart(ed, 0);
    range.collapse(true);
    const sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    // execCommand keeps the editor's undo stack and framework state in sync; fall back to DOM insertion.
    const ok = document.execCommand("insertText", false, text + "\n\n");
    if (!ok) {
      const frag = document.createDocumentFragment();
      for (const line of text.split("\n")) {
        const div = document.createElement("div");
        if (line) div.textContent = line;
        else div.append(document.createElement("br"));
        frag.append(div);
      }
      ed.prepend(frag);
      ed.dispatchEvent(new InputEvent("input", { bubbles: true }));
    }
  }
})();
