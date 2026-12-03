// The settings page (settings.js) on a small fake page: the controls a test names.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { createContext, runInContext } = require("node:vm");

const flush = () => new Promise((resolve) => setImmediate(resolve));

function element(props = {}) {
  const listeners = new Map();
  const classes = new Set(props.classes || []);
  return {
    style: {},
    dataset: {},
    value: "",
    textContent: "",
    classList: {
      add: (...names) => {
        for (const name of names) classes.add(name);
      },
      remove: (...names) => {
        for (const name of names) classes.delete(name);
      },
      contains: (name) => classes.has(name),
      toggle: (name, enabled) => {
        if (enabled ?? !classes.has(name)) classes.add(name);
        else classes.delete(name);
      },
    },
    addEventListener(name, fn) {
      listeners.set(name, [...(listeners.get(name) || []), fn]);
    },
    async emit(name, event = {}) {
      for (const fn of listeners.get(name) || [])
        await fn.call(this, { preventDefault() {}, target: this, ...event });
    },
    closest: () => null,
    querySelector: () => null,
    querySelectorAll: () => [],
    ...props,
  };
}

// The page: `ids` are its elements by id, `selectors` what querySelectorAll finds;
// `respond(url, options)` answers each fetch.
function page({ ids = {}, selectors = {}, ccStyle = {}, respond }) {
  const calls = [];
  const reloads = [];
  const errors = [];
  const document = {
    getElementById: (id) => ids[id] || null,
    querySelector: () => null,
    querySelectorAll: (selector) => selectors[selector] || [],
  };
  const context = createContext({
    window: { SETTINGS_CONFIG: { ccStyle } },
    document,
    location: { reload: () => reloads.push(true), pathname: "/settings" },
    // Node's FormData refuses a fake form; the tests read only what was appended.
    FormData: class {
      constructor() {
        this.fields = [];
      }
      append(name, value) {
        this.fields.push([name, value]);
      }
    },
    setTimeout: () => 0,
    setInterval: () => 0,
    clearInterval() {},
    console: {
      log() {},
      warn: (...a) => errors.push(a),
      error: (...a) => errors.push(a),
    },
    fetch: async (url, options = {}) => {
      calls.push({ url, options });
      return respond?.(url, options) || response({});
    },
  });
  context.window.document = document;
  for (const script of ["caption-style.js", "settings.js"]) {
    runInContext(
      readFileSync(join(__dirname, "../../netv/static/js", script), "utf8"),
      context,
    );
  }
  return { calls, reloads, errors };
}

// A fetch response; `redirected` is a session that expired into the login page.
function response(body, { status = 200, redirected = false, text = null } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    redirected,
    json: async () => {
      if (text !== null) throw new SyntaxError("Unexpected token '<'");
      return body;
    },
    text: async () => text ?? JSON.stringify(body),
  };
}

test("the caption preview draws the background the player draws", () => {
  const background = (ccStyle) => {
    const preview = element();
    page({ ids: { "cc-preview": preview }, ccStyle });
    return preview.style.backgroundColor;
  };
  // The same defaults and colors as the player (player-live-integration.test.cjs).
  assert.equal(background({}), "rgba(0,0,0,0.75)");
  assert.equal(background({ cc_bg_opacity: 0 }), "rgba(0,0,0,0)");
  assert.equal(background({ cc_bg_opacity: "0" }), "rgba(0,0,0,0)");
  assert.equal(
    background({ cc_bg: "#333333", cc_bg_opacity: "0.25" }),
    "rgba(51,51,51,0.25)",
  );
});

test("an unset caption setting shows its default in its select", () => {
  const select = element({ dataset: { setting: "cc_bg_opacity" } });
  page({ selectors: { ".cc-setting": [select] } });
  assert.equal(select.value, "0.75");
});

// What fetch returns once an expired session's request is sent to the login page.
const signedOut = () => response(null, { redirected: true, text: "<html>" });
const failed = (feedback) => feedback.classList.contains("ring-red-500");

test("a save answered by the login page shows as failed", async () => {
  const select = element({ dataset: { setting: "cc_bg" } });
  page({ selectors: { ".cc-setting": [select] }, respond: signedOut });
  select.value = "#333333";
  await select.emit("change");
  assert.equal(failed(select), true);
  assert.equal(select.classList.contains("ring-green-500"), false);
});

test("a toggle the login page answered is put back", async () => {
  const toggle = element({
    checked: true,
    closest: () => ({ dataset: { username: "bob" } }),
  });
  page({ selectors: { ".lan-only-toggle": [toggle] }, respond: signedOut });
  await toggle.emit("change");
  assert.equal(toggle.checked, false);
});

function apiKeyForm(value) {
  const key = element({ value });
  const form = element({ dataset: { service: "tmdb" }, elements: { key } });
  return { form, key };
}

test("an API key the server refused shows as failed, not reloaded", async () => {
  for (const respond of [signedOut, () => response({}, { status: 500 })]) {
    const { form, key } = apiKeyForm("abc");
    const p = page({ selectors: { ".api-key-form": [form] }, respond });
    await form.emit("submit");
    await flush();
    assert.deepEqual(p.reloads, []);
    assert.equal(failed(key), true);
  }
});

test("a saved API key reloads the page", async () => {
  const { form } = apiKeyForm("abc");
  const p = page({ selectors: { ".api-key-form": [form] } });
  await form.emit("submit");
  await flush();
  assert.deepEqual(p.reloads, [true]);
});

test("a home network the server refused says why, whatever the body", async () => {
  for (const [answer, shown] of [
    [response({ detail: "Not a network: x" }, { status: 400 }), "Not a network: x"],
    [
      response(null, { status: 502, text: "<html>Bad gateway</html>" }),
      "Request failed (502)",
    ],
    [signedOut(), "Signed out: sign in again."],
  ]) {
    const form = element();
    const msg = element({ classes: ["hidden"] });
    const p = page({
      ids: { "home-networks-form": form, "home-networks-msg": msg },
      respond: () => answer,
    });
    await form.emit("submit");
    await flush();
    assert.deepEqual(p.reloads, []);
    assert.equal(msg.textContent, shown);
    assert.equal(msg.classList.contains("hidden"), false);
  }
});
