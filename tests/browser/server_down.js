// Browser test of the reader page when the server stops answering (UAT bug of 19 Dec 2026: the page
// kept saying "still processing" with the server off). Run by tests/test_browser_server_down.py.
//
//   node tests/browser/server_down.js
//
// Needs Node and Playwright only, no Python server: the page and its assets are read from frontend/,
// and every /api call is answered by a stand-in inside the browser. "Server down" is a refused
// connection, the same error a browser gets when run_server.py is stopped. The page clock is faked,
// so the three minutes of retries take a few seconds. Prints one JSON line; exit code 1 on a failure.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const FRONTEND = path.join(__dirname, '..', '..', 'frontend');
const BASE = 'http://qalam.test';
const RUN_ID = 'run-down-1';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2' };

const checks = [];
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok, detail: detail === undefined ? null : detail });
}

const RUNNING_EVENTS = [
  { type: 'agent_start', agent: 'render', label: 'Page Rendering' },
  { type: 'agent_done', agent: 'render', label: 'Page Rendering', result: { pages: 1, dpi: 400 }, duration: 0.4, incomplete: false },
  { type: 'agent_start', agent: 'ocr', label: 'OCR' },
];
const DONE_EVENTS = [
  { type: 'agent_done', agent: 'ocr', label: 'OCR', result: 'ايبو ڤد', duration: 3, incomplete: false, provider: 'trocr', mean_confidence: 0.9, pages: [] },
  { type: 'pipeline_done', run_id: RUN_ID, status: 'needs_review', total_duration: 9, model: 'm', mode: 'live',
    incomplete_stages: [], output_checks: {}, provenance: {}, needs_human_review: true, error: null },
];

// state.down: refuse every /api call. state.upload: POST /api/documents answers (false: refused too).
async function openPage(browser, state) {
  const context = await browser.newContext({ viewport: { width: 1366, height: 900 } });
  await context.addInitScript(() => localStorage.setItem('qalam-lang', 'ms'));
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.clock.install();

  await page.route(`${BASE}/**`, async route => {
    const url = new URL(route.request().url());
    if (url.pathname === '/' || url.pathname.startsWith('/assets/')) {
      const file = url.pathname === '/' ? 'index.html' : url.pathname.slice('/assets/'.length);
      const full = path.join(FRONTEND, file);
      if (!full.startsWith(FRONTEND) || !fs.existsSync(full)) return route.fulfill({ status: 404, body: '' });
      return route.fulfill({ status: 200, body: fs.readFileSync(full), contentType: TYPES[path.extname(full)] || 'application/octet-stream' });
    }
    const json = body => route.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(body) });
    if (url.pathname === '/api/client-errors') return route.fulfill({ status: 204, body: '' });
    if (state.down || (url.pathname === '/api/documents' && state.upload === false)) {
      state.refused += 1;
      return route.abort('connectionrefused');
    }
    if (url.pathname === '/api/config') return json({ live_events: false, access_gate: false, allowed_models: ['m'], default_model: 'm' });
    if (url.pathname === '/api/session') return json({ participant: null });
    if (url.pathname === '/api/runs') return json({ runs: [] });
    if (url.pathname === '/api/health') return json({ database: { enabled: false } });
    if (url.pathname === '/api/documents') {
      return route.fulfill({ status: 202, contentType: 'application/json',
        body: JSON.stringify({ run_id: RUN_ID, document_id: 'd1', file_type: 'pdf', page_count: 1, queue: null }) });
    }
    if (url.pathname === `/api/runs/${RUN_ID}/events/poll`) {
      const after = Number(url.searchParams.get('after') || 0);
      if (after === 0) {
        // The first answer starts the run; from then on the server is gone (or back, see state.next).
        state.down = state.goDownAfterFirstPoll;
        return json({ events: RUNNING_EVENTS, next: RUNNING_EVENTS.length, finished: false });
      }
      return json({ events: DONE_EVENTS, next: RUNNING_EVENTS.length + DONE_EVENTS.length, finished: true });
    }
    if (url.pathname === `/api/runs/${RUN_ID}`) return json({ run_id: RUN_ID, status: 'needs_review', reviews: [] });
    return route.fulfill({ status: 404, contentType: 'application/json', body: JSON.stringify({ detail: 'Not found' }) });
  });

  await page.goto(`${BASE}/`);
  await page.waitForFunction(() => typeof runPipeline === 'function');
  await page.setInputFiles('#fileInput', { name: 'scan.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4\n%%EOF\n') });
  return { page, errors };
}

const stepView = page => page.evaluate(() => {
  const ids = ['render', 'ocr', 'romanisation', 'translation', 'summary', 'knowledge'];
  return {
    spinning: ids.filter(id => document.querySelector(`#step-${id} .agent-icon .spin`)),
    runBtnSpin: !document.getElementById('iconSpin').classList.contains('hidden'),
    button: document.getElementById('btnLabel').textContent,
    runBtnDisabled: document.getElementById('runBtn').disabled,
    notice: document.getElementById('connNotice').classList.contains('hidden') ? '' : document.getElementById('connNotice').textContent,
    error: document.getElementById('errorBox').classList.contains('hidden') ? '' : document.getElementById('errorMsg').textContent,
    badge: document.getElementById('reviewBadge').textContent.trim(),
    reasons: document.getElementById('reviewReasons').textContent,
    logShown: !document.getElementById('pipelineLog').classList.contains('hidden'),
  };
});

// Let the page's fetches settle, moving its (fake) clock on by `ms` in steps.
async function advance(page, ms) {
  for (let done = 0; done < ms; done += 1000) {
    await page.clock.fastForward(1000);
    await page.waitForTimeout(15);
  }
}

const STILL_PROCESSING = /masih diproses|Sedang diproses/;

(async () => {
  const browser = await chromium.launch();
  const allErrors = [];
  try {
    // 1. The server stops during OCR and never comes back.
    {
      const state = { down: false, goDownAfterFirstPoll: true, refused: 0 };
      const { page, errors } = await openPage(browser, state);
      await page.click('#runBtn');
      await advance(page, 3000);
      const during = await stepView(page);
      check('while retrying, the page says the server cannot be reached', /tidak dapat dihubungi/.test(during.notice), during.notice);
      check('while retrying, no claim that the document is still being processed', !STILL_PROCESSING.test(during.notice + during.button), during);
      check('while retrying, no step spinner and no button spinner', during.spinning.length === 0 && !during.runBtnSpin, during);
      await advance(page, 240000);
      const after = await stepView(page);
      check('after the retries, the error says the status is unknown', /status dokumen ini tidak diketahui/.test(after.error), after.error);
      check('after the retries, the error does not say still processing', !STILL_PROCESSING.test(after.error), after.error);
      check('after the retries, the review badge is "Status tidak diketahui"', after.badge === 'Status tidak diketahui', after.badge);
      check('after the retries, nothing spins and the button is free', after.spinning.length === 0 && !after.runBtnSpin && !after.runBtnDisabled, after);
      check('after the retries, the reconnect notice is gone', after.notice === '', after.notice);
      check('the page kept retrying while waiting', state.refused >= 10, state.refused);
      allErrors.push(...errors);
      await page.context().close();
    }

    // 2. The server is down for a moment, then answers again: the run picks up and ends normally.
    {
      const state = { down: false, goDownAfterFirstPoll: true, refused: 0 };
      const { page, errors } = await openPage(browser, state);
      await page.click('#runBtn');
      await advance(page, 3000);
      const paused = await stepView(page);
      state.down = false;
      await advance(page, 15000);
      const back = await stepView(page);
      check('a short outage pauses the OCR spinner', paused.spinning.length === 0 && /tidak dapat dihubungi/.test(paused.notice), paused);
      check('when the server answers again the run finishes as needs review', back.badge === 'Perlu disemak' && back.notice === '' && back.error === '', back);
      allErrors.push(...errors);
      await page.context().close();
    }

    // 3. The server is already off when the librarian presses Run: no run, and no "still processing".
    {
      const state = { down: false, upload: false, refused: 0 };
      const { page, errors } = await openPage(browser, state);
      await page.click('#runBtn');
      await advance(page, 2000);
      const view = await stepView(page);
      check('an upload with the server off says the server cannot be reached', /tidak dapat dihubungi/.test(view.error), view.error);
      check('an upload with the server off claims nothing is processing', !STILL_PROCESSING.test(view.error + view.button) && !view.logShown, view);
      allErrors.push(...errors);
      await page.context().close();
    }
  } catch (err) {
    check('test ran to the end', false, String(err && err.stack || err));
  } finally {
    await browser.close();
  }
  check('no script error on the page', allErrors.length === 0, allErrors);
  const failed = checks.filter(c => !c.ok);
  console.log(JSON.stringify({ passed: failed.length === 0, checks }));
  process.exit(failed.length ? 1 : 0);
})();
