// Mail-client adapters: find the open thread and the reply editor in Gmail / Outlook.
// Loaded before content.js; also importable from Node for unit tests.
(function (root) {
  "use strict";

  const QUOTE_MARKERS = [
    /\n\s*On .{5,200}wrote:\s*\n[\s\S]*$/i,
    /\n\s*-{2,}\s*Original Message\s*-{2,}[\s\S]*$/i,
    /\n\s*From: .+\n\s*Sent: [\s\S]*$/i,
  ];

  function cleanText(text) {
    let t = (text || "").replace(/\r\n/g, "\n").replace(/ /g, " ");
    for (const re of QUOTE_MARKERS) t = t.replace(re, "");
    return t
      .split("\n")
      .map((l) => l.trimEnd())
      .filter((l) => !l.trimStart().startsWith(">"))
      .join("\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function visible(el) {
    if (!el) return false;
    const r = el.getBoundingClientRect();
    return r.width > 0 && r.height > 0;
  }

  function textOf(el) {
    return el ? cleanText(el.innerText || el.textContent || "") : "";
  }

  const gmail = {
    name: "gmail",
    matches: (host) => host === "mail.google.com",
    editorSelector: 'div[contenteditable="true"][role="textbox"]',
    // The Reply button under the last message of an open thread.
    replyButtonSelector: "span.ams.bkH",
    extractThread(doc) {
      const subject = doc.querySelector("h2.hP")?.innerText?.trim() || "";
      const messages = [];
      for (const msg of doc.querySelectorAll("div.adn")) {
        const from = msg.querySelector("span.gD");
        const body = msg.querySelector("div.a3s");
        const text = textOf(body);
        if (!text) continue; // collapsed messages have no rendered body
        const name = from?.getAttribute("name") || from?.innerText || "";
        const email = from?.getAttribute("email") || "";
        messages.push({ sender: email ? `${name} <${email}>` : name, body: text });
      }
      return { subject, messages };
    },
  };

  const outlook = {
    name: "outlook",
    matches: (host) => /(^|\.)outlook\.(live|office|office365)\.com$/.test(host),
    editorSelector:
      'div[contenteditable="true"][aria-label*="Message body" i], div[contenteditable="true"][role="textbox"]',
    extractThread(doc) {
      const pane = doc.querySelector('[role="main"]') || doc;
      const subject =
        pane.querySelector('[role="heading"][aria-level="2"]')?.innerText?.trim() ||
        pane.querySelector('div[role="heading"]')?.innerText?.trim() ||
        "";
      const messages = [];
      const bodies = pane.querySelectorAll(
        'div[aria-label="Message body"]:not([contenteditable="true"]), div.allowTextSelection'
      );
      for (const body of bodies) {
        if (body.closest('[contenteditable="true"]')) continue;
        const text = textOf(body);
        if (!text) continue;
        const item = body.closest('[role="listitem"], [data-convid], [aria-label*="message" i]') || pane;
        const fromEl = item.querySelector('[aria-label^="From" i], span[title*="@"]');
        const sender = fromEl?.getAttribute("title") || fromEl?.innerText || "";
        messages.push({ sender: sender.trim(), body: text });
      }
      return { subject, messages };
    },
  };

  const ADAPTERS = [gmail, outlook];

  function adapterFor(host) {
    return ADAPTERS.find((a) => a.matches(host)) || null;
  }

  // Build the API payload: last message is the one being replied to, the rest are thread context.
  function buildPayload(thread, selection) {
    const msgs = (thread.messages || []).filter((m) => m.body);
    if (selection && selection.trim().length > 20) {
      return { subject: thread.subject || "", sender: "", body: cleanText(selection), thread: [] };
    }
    if (!msgs.length) return null;
    const last = msgs[msgs.length - 1];
    return {
      subject: thread.subject || "",
      sender: last.sender || "",
      body: last.body.slice(0, 20000),
      thread: msgs.slice(-5, -1).map((m) => ({ sender: m.sender || "", body: m.body.slice(0, 20000) })),
    };
  }

  const api = { cleanText, visible, adapterFor, buildPayload, ADAPTERS };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.AIEA = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
