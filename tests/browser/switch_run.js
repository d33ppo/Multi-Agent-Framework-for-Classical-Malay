// Browser test of "Dokumen terdahulu" while a run is still being followed (found 23 Dec 2026:
// "Buka" did nothing until that run ended). Run by tests/test_browser_switch_run.py.
//
//   node tests/browser/switch_run.js
//
// Needs Node and Playwright only, no Python server: the page and its assets are read from frontend/,
// and every /api call is answered by a stand-in inside the browser. Prints one JSON line; exit code
// 1 on a failure.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');

const FRONTEND = path.join(__dirname, '..', '..', 'frontend');
const BASE = 'http://qalam.test';
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.woff2': 'font/woff2' };

const checks = [];
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok, detail: detail === undefined ? null : detail });
}

const RUNS = [
  { run_id: 'run-busy', file_name: 'busy.pdf', status: 'running' },
  { run_id: 'run-review', file_name: 'review.pdf', status: 'needs_review' },
  { run_id: 'run-failed', file_name: 'failed.pdf', status: 'failed' },
];
const BUSY_EVENTS = [
  { type: 'agent_start', agent: 'render', label: 'Page Rendering' },
  { type: 'agent_done', agent: 'render', label: 'Page Rendering', result: { pages: 1, dpi: 400 }, duration: 0.4, incomplete: false },
  { type: 'agent_start', agent: 'ocr', label: 'OCR' },
];
const endEvent = (runId, status) => ({ type: 'pipeline_done', run_id: runId, status, total_duration: 9, model: 'm', mode: 'live',
  incomplete_stages: [], output_checks: {}, provenance: {}, needs_human_review: true, error: status === 'failed' ? 'OCR failed' : null });

// state.holdUpload: a promise the upload answer waits for. state.polled: run ids asked for, in order.
async function openPage(browser, state) {
  const context = await browser.newContext({ viewport: { width: 1366, height: 900 } });
  await context.addInitScript(() => localStorage.setItem('qalam-lang', 'ms'));
  const page = await context.newPage();
  page.on('pageerror', e => state.errors.push(e.message));
  page.on('framenavigated', () => { state.loads += 1; });
  await page.route(`${BASE}/**`, async route => {
    const url = new URL(route.request().url());
    const json = (body, status = 200) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(body) }).catch(() => {});
    if (url.pathname === '/' || url.pathname.startsWith('/assets/')) {
      const file = url.pathname === '/' ? 'index.html' : url.pathname.slice('/assets/'.length);
      const full = path.join(FRONTEND, file);
      if (!full.startsWith(FRONTEND) || !fs.existsSync(full)) return route.fulfill({ status: 404, body: '' });
      return route.fulfill({ status: 200, body: fs.readFileSync(full), contentType: TYPES[path.extname(full)] || 'application/octet-stream' });
    }
    if (url.pathname === '/api/client-errors') return route.fulfill({ status: 204, body: '' });
    if (url.pathname === '/api/config') return json({ live_events: false, access_gate: false, allowed_models: ['m'], default_model: 'm' });
    if (url.pathname === '/api/session') return json({ participant: 'P9' });
    if (url.pathname === '/api/runs') return json({ runs: RUNS });
    if (url.pathname === '/api/health') return json({ database: { enabled: false } });
    if (url.pathname === '/api/documents') {
      await state.holdUpload;
      return json({ run_id: 'run-busy', document_id: 'd1', file_type: 'pdf', page_count: 1, queue: null }, 202);
    }
    const poll = url.pathname.match(/^\/api\/runs\/([^/]+)\/events\/poll$/);
    if (poll) {
      const run = RUNS.find(item => item.run_id === poll[1]);
      state.polled.push(run.run_id);
      if (run.status !== 'running') return json({ events: [endEvent(run.run_id, run.status)], next: 1, finished: true });
      const after = Number(url.searchParams.get('after') || 0);
      if (after > 0) await new Promise(resolve => setTimeout(resolve, 300));  // the server waits for a new event
      return json({ events: BUSY_EVENTS.slice(after), next: BUSY_EVENTS.length, finished: false });
    }
    const one = RUNS.find(item => url.pathname === `/api/runs/${item.run_id}`);
    if (one) return json({ ...one, reviews: [] });
    return json({ detail: 'Not found' }, 404);
  });
  await page.goto(`${BASE}/`);
  await page.waitForFunction(() => document.querySelectorAll('#historyRows tr').length === 3);
  return page;
}

const newState = () => ({ errors: [], polled: [], loads: 0, holdUpload: null });
const shown = page => page.evaluate(() => ({ run: currentRunId, running, badge: document.getElementById('reviewBadge').textContent.trim() }));
const press = (page, file) => page.locator('#historyRows tr', { hasText: file }).getByRole('button').click();
// True once the page shows this run; false when it does not within 5 s.
const reaches = (page, runId, running) => page.waitForFunction(
  ([id, busy]) => currentRunId === id && running === busy,
  [runId, running], { timeout: 5000 }).then(() => true, () => false);
const upload = async page => {
  await page.setInputFiles('#fileInput', { name: 'busy.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-1.4\n%%EOF\n') });
  await page.click('#runBtn');
};

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  try {
    // 1. A running document opened from the list: other documents open from there, and back again.
    {
      const state = newState();
      const page = await openPage(browser, state);
      await press(page, 'busy.pdf');
      check('a running document opens', await reaches(page, 'run-busy', true), await shown(page));
      const loads = state.loads;
      await press(page, 'busy.pdf');
      await page.waitForTimeout(500);
      check('pressing the document already shown does not reload the page', state.loads === loads, state.loads - loads);
      await press(page, 'review.pdf');
      check('a "Perlu disemak" document opens while another is processed', await reaches(page, 'run-review', false), await shown(page));
      check('its status is shown', (await shown(page)).badge === 'Perlu disemak', await shown(page));
      const from = state.polled.length;
      await page.waitForTimeout(1000);
      check('the page no longer follows the running document', !state.polled.slice(from).includes('run-busy'), state.polled.slice(from));
      await press(page, 'busy.pdf');
      check('the running document opens again', await reaches(page, 'run-busy', true), await shown(page));
      await press(page, 'failed.pdf');
      check('a "Gagal" document opens while another is processed', await reaches(page, 'run-failed', false), await shown(page));
      errors.push(...state.errors);
      await page.context().close();
    }

    // 2. The reader's own upload: it can be left too, and a later reload still goes back to it.
    {
      const state = newState();
      const page = await openPage(browser, state);
      await upload(page);
      check('the upload is followed', await reaches(page, 'run-busy', true), await shown(page));
      await press(page, 'review.pdf');
      check('another document opens during the own upload', await reaches(page, 'run-review', false), await shown(page));
      await page.reload();
      check('a reload goes back to the own upload', await reaches(page, 'run-busy', true), await shown(page));
      errors.push(...state.errors);
      await page.context().close();
    }

    // 3. While the file is still being sent, "Buka" must not reload the page and lose the upload.
    {
      const state = newState();
      let release;
      state.holdUpload = new Promise(resolve => { release = resolve; });
      const page = await openPage(browser, state);
      const loads = state.loads;
      await upload(page);
      await press(page, 'review.pdf');
      await page.waitForTimeout(500);
      check('no reload while the file is being sent', state.loads === loads, state.loads - loads);
      release();
      check('the upload then carries on', await reaches(page, 'run-busy', true), await shown(page));
      errors.push(...state.errors);
      await page.context().close();
    }
  } catch (err) {
    check('test ran to the end', false, String(err && err.stack || err));
  } finally {
    await browser.close();
  }
  check('no script error on the page', errors.length === 0, errors);
  const failed = checks.filter(c => !c.ok);
  console.log(JSON.stringify({ passed: failed.length === 0, checks }));
  process.exit(failed.length ? 1 : 0);
})();
