const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");
const { test } = require("node:test");
const { createContext, runInContext } = require("node:vm");

function renderProgram(program) {
  const context = createContext({ program, window: {} });
  runInContext(
    readFileSync(join(__dirname, "../../netv/static/js/virtual-guide.js"), "utf8"),
    context,
  );
  return runInContext(
    `
    VirtualGuide.prototype.renderRow.call({
      currentRowHeight: 64, logoUrlFilter: value => value,
    }, {
      channel: { stream_id: '1', name: 'Stream', play_url: '/play/k3f9x2abqe' },
      programs: [program], programs_mobile: [program],
    }, 0)
  `,
    context,
  );
}

// A fake of the guide's rows: render() replaces them, as innerHTML does.
function guideWithFocus(focused) {
  const calls = [];
  const document = { activeElement: focused };
  const cell = (row, col) => {
    const el = {
      dataset: { nav: "epg", row: String(row), col: String(col) },
      offsetParent: {},
      scrollIntoView: (options) =>
        calls.push(JSON.parse(JSON.stringify({ row, col, shown: options }))),
      focus: (options) => {
        document.activeElement = el;
        // As plain data: options come from the script's own realm.
        calls.push(JSON.parse(JSON.stringify({ row, col, options })));
      },
    };
    return el;
  };
  let cells = [focused];
  const content = {
    style: {},
    contains: (el) => cells.includes(el),
    set innerHTML(_) {
      cells = [cell(5, 2), cell(5, -1), cell(9, 0), cell(9, -1)];
      document.activeElement = { dataset: {} };
    },
    querySelectorAll: (selector) => {
      const [, row, col] = selector.match(/data-row="(\d+)"\]\[data-col="(-?\d+)"/);
      return cells.filter((c) => c.dataset.row === row && c.dataset.col === col);
    },
  };
  const context = createContext({ window: {}, document });
  runInContext(
    readFileSync(join(__dirname, "../../netv/static/js/virtual-guide.js"), "utf8"),
    context,
  );
  const guide = runInContext("Object.create(VirtualGuide.prototype)", context);
  Object.assign(guide, {
    content,
    renderedRange: { start: 5, end: 10 },
    sections: new Map(),
    cache: new Map(),
    pendingFocus: null,
    rowTop: () => 0,
    renderRow: () => "",
    renderPlaceholder: () => "",
  });
  return { guide, calls };
}

// A guide whose row requests go to fetchRows, with timers it runs by hand.
function guideFetching(fetchRows) {
  const timers = [];
  const context = createContext({
    window: {},
    console: { error: () => {} },
    URLSearchParams,
    AbortController,
    fetch: fetchRows,
    setTimeout: (fn, ms) => {
      const timer = { fn, ms };
      timers.push(timer);
      return timer;
    },
    clearTimeout: (timer) => {
      const i = timers.indexOf(timer);
      if (i >= 0) timers.splice(i, 1);
    },
  });
  runInContext(
    readFileSync(join(__dirname, "../../netv/static/js/virtual-guide.js"), "utf8"),
    context,
  );
  const guide = runInContext("Object.create(VirtualGuide.prototype)", context);
  Object.assign(guide, {
    cache: new Map(),
    failedRanges: new Map(),
    pendingFetch: null,
    pendingFetchRange: null,
    recheckTimeout: null,
    offset: 0,
    cats: "",
    renderedRange: { start: 0, end: 0 },
    maxCacheSize: 500,
    bufferSize: 50,
  });
  return { guide, timers };
}

test("virtual guide abandons a row request that never answers and asks again", async () => {
  const { guide, timers } = guideFetching(
    (_, { signal }) =>
      new Promise((_, reject) =>
        signal.addEventListener("abort", () =>
          reject(Object.assign(new Error("aborted"), { name: "AbortError" })),
        ),
      ),
  );
  const fetching = guide.fetchMissingRanges([{ start: 0, end: 5 }]);
  assert.deepEqual(
    timers.map((t) => t.ms),
    [10000],
  );
  timers.shift().fn();
  await fetching;
  assert.equal(guide.pendingFetch, null);
  // The rows are asked for again after a pause, not left as placeholders.
  assert.deepEqual(
    timers.map((t) => t.ms),
    [1000],
  );
  let rechecks = 0;
  guide.updateVisibleRange = () => rechecks++;
  timers.shift().fn();
  assert.equal(rechecks, 1);
});

test("virtual guide retries failing rows with growing pauses until they arrive", async () => {
  let ok = false;
  const { guide, timers } = guideFetching(async () =>
    ok ? { ok: true, json: async () => ({ rows: [] }) } : { ok: false, status: 503 },
  );
  const pauses = [];
  for (let i = 0; i < 12; i++) {
    await guide.fetchMissingRanges([{ start: 0, end: 5 }]);
    pauses.push(timers.map((t) => t.ms));
    timers.length = 0;
  }
  // One retry each time, never abandoned while the server is down.
  assert.deepEqual(
    pauses,
    [1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000, 10000, 10000].map(
      (ms) => [ms],
    ),
  );
  ok = true;
  await guide.fetchMissingRanges([{ start: 0, end: 5 }]);
  assert.deepEqual(
    timers.map((t) => t.ms),
    [50],
  );
  assert.equal(guide.failedRanges.size, 0);
});

test("virtual guide keeps keyboard focus when it re-renders its rows", () => {
  const { guide, calls } = guideWithFocus({
    dataset: { nav: "epg", row: "5", col: "2" },
  });
  guide.render();
  // The same programme, without scrolling the page to it.
  assert.deepEqual(calls, [{ row: 5, col: 2, options: { preventScroll: true } }]);
});

test("virtual guide focuses a row a key asked for once it arrives", () => {
  const { guide, calls } = guideWithFocus({
    dataset: { nav: "epg", row: "5", col: "2" },
  });
  guide.pendingFocus = { row: 9, col: 0 };
  guide.render();
  // The row asked for is scrolled into the window too, as the last row must be.
  assert.deepEqual(calls, [
    { row: 9, col: 0, options: { preventScroll: true } },
    { row: 9, col: 0, shown: { block: "nearest", inline: "nearest" } },
  ]);
  assert.equal(guide.pendingFocus, null);
  // A row not yet fetched has no cells: focus stays where it was, unscrolled,
  // and the request waits for the next render.
  guide.pendingFocus = { row: 12, col: -1 };
  guide.render();
  assert.deepEqual(calls.slice(2), [
    { row: 9, col: 0, options: { preventScroll: true } },
  ]);
  assert.deepEqual(guide.pendingFocus, { row: 12, col: -1 });
});

test("virtual guide falls back to the channel when the column is gone", () => {
  const { guide, calls } = guideWithFocus({
    dataset: { nav: "epg", row: "9", col: "3" },
  });
  guide.render();
  assert.deepEqual(calls, [{ row: 9, col: -1, options: { preventScroll: true } }]);
});

test("virtual guide scrolls far enough to show its last row under the time header", () => {
  const context = createContext({ window: { innerWidth: 1600 }, document: {} });
  runInContext(
    readFileSync(join(__dirname, "../../netv/static/js/virtual-guide.js"), "utf8"),
    context,
  );
  const guide = runInContext("Object.create(VirtualGuide.prototype)", context);
  Object.assign(guide, {
    totalRows: 10,
    rowHeight: 64,
    sectionHeight: 32,
    sectionStarts: [0, 5],
    isMobile: false,
    // The time header sits above the rows inside the scrolling viewport.
    content: { offsetTop: 41 },
  });
  assert.equal(guide.scrollableHeight, 10 * 64 + 2 * 32 + 41);
});

// A guide starting up with `saved` as its stored scroll position.
function guideRestoring(saved, { totalRows, initialRows }) {
  const viewport = { scrollTop: 0, clientHeight: 640 };
  const context = createContext({
    window: { innerWidth: 1600 },
    document: {},
    sessionStorage: { getItem: (key) => (key === "guide_scroll:news" ? saved : null) },
  });
  runInContext(
    readFileSync(join(__dirname, "../../netv/static/js/virtual-guide.js"), "utf8"),
    context,
  );
  const guide = runInContext("Object.create(VirtualGuide.prototype)", context);
  Object.assign(guide, {
    cats: "news",
    totalRows,
    initialRows: Array.from({ length: initialRows }, (_, index) => ({ index })),
    rowHeight: 64,
    sectionStarts: [],
    isMobile: false,
    bufferSize: 50,
    cache: new Map(),
    setupDOM() {
      this.viewport = viewport;
    },
    bindEvents() {},
    updateVisibleRange() {},
  });
  guide.init();
  return viewport;
}

test("virtual guide restores a scroll position within its first rows", () => {
  const viewport = guideRestoring("128", { totalRows: 200, initialRows: 50 });
  assert.equal(viewport.scrollTop, 128);
});

test("every guide link is built one way, its categories escaped", () => {
  const html = readFileSync(join(__dirname, "../../netv/templates/guide.html"), "utf8");
  const links = html.match(/\/guide\?offset=[^"`\n]*/g);
  assert.deepEqual(links, [
    "/guide?offset={{ at }}{% if cats is not none %}&cats={{ cats | urlencode }}{% endif %}{% endmacro %}",
  ]);
});

test("virtual guide disables unavailable past listings on desktop and mobile", () => {
  const html = renderProgram({
    title: "Earlier",
    start_timestamp: 100,
    end_timestamp: 200,
    catchup: false,
    unavailable: true,
  });
  const links = [...html.matchAll(/<a\s+([^>]+)>([\s\S]*?)<\/a>/g)].filter(
    ([, attributes]) => attributes.includes('title="Earlier'),
  );
  assert.equal(links.length, 2);
  for (const [, attributes] of links) {
    assert.match(attributes, /aria-disabled="true"/);
    assert.match(attributes, /tabindex="-1"/);
    assert.match(attributes, /Not available in the upstream archive/);
    assert.doesNotMatch(attributes, /href=|data-nav=|focusable/);
  }
});

test("virtual guide retains archive URLs and current or future live links", () => {
  for (const catchup of [true, false]) {
    const html = renderProgram({
      title: "Program",
      start_timestamp: 100,
      end_timestamp: 200,
      catchup,
      unavailable: false,
    });
    const expected = catchup ? "/play/k3f9x2abqe?start=100" : "/play/k3f9x2abqe";
    const links = [...html.matchAll(/<a\s+([^>]+)>([\s\S]*?)<\/a>/g)].filter(
      ([, attributes]) => attributes.includes('title="Program'),
    );
    assert.equal(links.length, 2);
    for (const [, attributes] of links) {
      assert.ok(attributes.includes(`href="${expected}"`));
      assert.match(attributes, /data-nav="epg"/);
      assert.doesNotMatch(attributes, /aria-disabled/);
    }
  }
});
