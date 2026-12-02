const test = require("node:test");
const assert = require("node:assert");
const { cleanText, adapterFor, buildPayload } = require("../src/extract.js");

test("cleanText strips quoted history and > lines", () => {
  const raw = "Sounds good!\r\n\r\nOn Mon, Jan 5, 2026 at 9:00 AM Bob <b@x.com> wrote:\n> earlier";
  assert.strictEqual(cleanText(raw), "Sounds good!");
  assert.strictEqual(cleanText("a\n> quoted\nb"), "a\nb");
});

test("adapterFor picks the right client", () => {
  assert.strictEqual(adapterFor("mail.google.com").name, "gmail");
  assert.strictEqual(adapterFor("outlook.office.com").name, "outlook");
  assert.strictEqual(adapterFor("outlook.live.com").name, "outlook");
  assert.strictEqual(adapterFor("example.com"), null);
});

test("buildPayload replies to the last message and keeps earlier ones as thread", () => {
  const p = buildPayload({
    subject: "Hi",
    messages: [
      { sender: "A <a@x.com>", body: "first" },
      { sender: "B <b@x.com>", body: "second" },
      { sender: "C <c@x.com>", body: "latest" },
    ],
  });
  assert.strictEqual(p.body, "latest");
  assert.strictEqual(p.sender, "C <c@x.com>");
  assert.deepStrictEqual(p.thread.map((m) => m.body), ["first", "second"]);
});

test("buildPayload prefers a long text selection and returns null when empty", () => {
  const p = buildPayload({ subject: "S", messages: [] }, "Please send me your portfolio and GitHub links.");
  assert.match(p.body, /portfolio/);
  assert.strictEqual(buildPayload({ subject: "", messages: [] }, ""), null);
});
