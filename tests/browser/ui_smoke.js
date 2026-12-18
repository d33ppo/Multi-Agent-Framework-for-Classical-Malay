// Browser smoke test of the reader page: one librarian's journey in a real (headless) Chromium.
// Run by tests/test_browser_smoke.py, which starts a mock server; it needs Node and Playwright.
//
//   node tests/browser/ui_smoke.js <base url> <password> <scan.pdf>
//
// Covers what the HTTP tests cannot: the result tabs, the page image switch, the Word download,
// a librarian correction marked word by word, changing the decision, the print title block, the
// English switch and the phone layout. Any page error fails the run.
'use strict';

const { chromium } = require('playwright');

const [base, password, pdf] = process.argv.slice(2);
const checks = [];
function check(name, ok, detail) {
  checks.push({ name, ok: !!ok, detail: detail === undefined ? null : detail });
}

async function waitDone(page) {
  await page.waitForFunction(() => !document.getElementById('runBtn').disabled &&
    document.getElementById('reviewBadge').textContent.trim() &&
    !/Sedang|Processing/.test(document.getElementById('reviewBadge').textContent), null, { timeout: 120000 });
}

(async () => {
  const browser = await chromium.launch();
  const errors = [];
  try {
    const context = await browser.newContext({ viewport: { width: 1366, height: 900 }, acceptDownloads: true });
    await context.addInitScript(() => localStorage.setItem('qalam-lang', 'ms'));
    const page = await context.newPage();
    page.on('pageerror', e => errors.push(e.message));
    page.on('console', m => { if (m.type() === 'error' && !/401/.test(m.text())) errors.push(m.text()); });

    await page.goto(`${base}/login`);
    await page.fill('#participant', 'P9');
    await page.fill('#password', password);
    await page.click('#submitBtn');
    await page.waitForURL(`${base}/`);
    await page.waitForTimeout(500);
    await page.evaluate(() => {
      const select = document.getElementById('modelSelect');
      if (![...select.options].some(o => o.value === 'mock')) select.add(new Option('mock', 'mock'));
      select.value = 'mock';
    });
    await page.setInputFiles('#fileInput', pdf);
    await page.click('#runBtn');
    await waitDone(page);

    // Tabs: the translation opens first, one output at a time.
    const tabs = await page.evaluate(() => ({
      shown: !document.getElementById('outputTabsWrap').classList.contains('hidden'),
      open: document.querySelector('#outputTabs [aria-selected="true"]').dataset.card,
    }));
    check('tabs shown, translation open first', tabs.shown && tabs.open === 'translation', tabs);
    await page.click('#outputTabs [data-card="knowledge"]');
    const oneAtATime = await page.evaluate(() =>
      document.getElementById('card-knowledge').offsetParent !== null && document.getElementById('card-translation').offsetParent === null);
    check('a tab shows its output and hides the others', oneAtATime);

    // Page image: the other pages are fetched in the background once page 1 is shown.
    const preloaded = await page.waitForFunction(
      () => performance.getEntriesByType('resource').some(entry => /\/pages\/2$/.test(entry.name)),
      null, { timeout: 15000 }).then(() => true, () => false);
    check('page 2 is fetched before it is clicked', preloaded);

    // The second page loads as the small JPEG copy, and the loading note goes away.
    await page.click('#scanPages button[data-page="2"]');
    await page.waitForFunction(() => document.getElementById('scanImage').complete && document.getElementById('scanImage').naturalWidth > 0);
    await page.waitForFunction(() => document.getElementById('scanLoading').classList.contains('hidden'), null, { timeout: 5000 })
      .catch(() => {});
    const loadingCleared = await page.evaluate(() => document.getElementById('scanLoading').classList.contains('hidden')
      && !document.getElementById('scanImage').classList.contains('loading'));
    check('no loading note once the page is shown', loadingCleared);
    const image = await page.evaluate(async () => {
      const res = await fetch(document.getElementById('scanImage').src);
      return { type: res.headers.get('content-type'), full: document.getElementById('scanLink').href.endsWith('?full=true') };
    });
    check('page 2 is a JPEG copy, full size one click away', image.type === 'image/jpeg' && image.full, image);

    // Word download through the page.
    const [download] = await Promise.all([page.waitForEvent('download'), page.click('#exportDocx')]);
    const name = download.suggestedFilename();
    check('Word file downloads', name.endsWith('.docx'), name);

    // A correction is marked word by word, and the tab says so.
    await page.fill('#reviewerName', 'P9');
    await page.click('#btnCorrect');
    await page.waitForFunction(() => document.getElementById('editTranslation').value.length > 0);
    const original = await page.inputValue('#editTranslation');
    await page.fill('#editTranslation', `Pembetulan pertama. ${original}`);
    await page.click('#btnSaveCorrection');
    await page.waitForFunction(() => /Diperbetulkan/.test(document.getElementById('reviewBadge').textContent));
    const marked = await page.evaluate(() => ({
      added: [...document.querySelectorAll('#translationText ins.edit-add')].map(e => e.textContent.trim()),
      tab: !document.getElementById('tabMark-translation').classList.contains('hidden'),
    }));
    check('correction marked in its tab', marked.tab && marked.added.join(' ').includes('Pembetulan pertama.'), marked);

    // Changing the decision starts from the latest correction; a rejection shows the AI text again.
    await page.click('#reviewDecision button');
    const approveHidden = await page.evaluate(() => document.getElementById('btnApprove').offsetParent === null);
    check('after a correction, approve is not offered', approveHidden);
    await page.click('#btnCorrect');
    await page.waitForFunction(() => document.getElementById('editTranslation').value.includes('Pembetulan pertama.'));
    check('second correction starts from the first', true);
    await page.click('#btnCancelCorrection');
    await page.click('#btnReject');
    await page.waitForFunction(() => /Ditolak|Rejected/.test(document.getElementById('reviewBadge').textContent));
    const cleared = await page.evaluate(() => document.querySelectorAll('#translationText ins, #translationText del').length === 0 &&
      document.getElementById('tabMark-translation').classList.contains('hidden'));
    check('a later rejection removes the marks', cleared);

    // Print: the title block is filled before printing.
    await page.evaluate(() => { window.print = () => {}; });
    await page.evaluate(() => printResult());
    const rows = await page.evaluate(() => document.getElementById('printMeta').rows.length);
    check('print title block filled', rows === 5, rows);

    // English switch keeps the tab marks and labels in English.
    await page.click('[data-lang-choice="en"]');
    const english = await page.evaluate(() => document.querySelector('#outputTabs [data-card="translation"]').textContent.trim());
    check('English labels on the tabs', english.startsWith('Translation'), english);
    await page.click('[data-lang-choice="ms"]');

    // Phone: reopening the run from the list, no sideways scrolling.
    const phone = await (await browser.newContext({ viewport: { width: 390, height: 844 }, storageState: await context.storageState() })).newPage();
    phone.on('pageerror', e => errors.push(e.message));
    await phone.goto(`${base}/`);
    await phone.waitForSelector('#historyRows button');
    await phone.click('#historyRows button');
    await waitDone(phone);
    const fits = await phone.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth + 1);
    check('phone layout has no sideways scrolling', fits);

    check('no page errors', errors.length === 0, errors);
  } catch (err) {
    check('journey finished', false, String(err && err.message || err));
  } finally {
    await browser.close();
  }
  console.log(JSON.stringify(checks, null, 2));
  process.exit(checks.every(c => c.ok) ? 0 : 1);
})();
