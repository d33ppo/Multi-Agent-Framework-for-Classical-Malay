// Run with: node --test tests/test_error_messages.js
// (tests/test_frontend_markdown.py runs it from pytest when Node is installed.)
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const { toMalay, GENERAL } = require(path.join(__dirname, '..', 'frontend', 'error_messages.js'));

// Every English `detail` the API returns to the page today, with words the Malay text must contain.
const CASES = [
  ['Failed to fetch', 'tidak dapat dihubungi'],
  ['NetworkError when attempting to fetch resource.', 'tidak dapat dihubungi'],
  ['Load failed', 'tidak dapat dihubungi'],
  ['Unsupported file type. Upload a PDF, PNG or JPEG file.', 'Jenis fail tidak disokong'],
  ['File is too large. The limit is 25 MB.', 'Had maksimum ialah 25 MB'],
  ['The document has 42 pages. The limit is 30.', '42 halaman'],
  ['The PDF is password protected.', 'kata laluan'],
  ['The PDF has no pages.', 'tidak mempunyai sebarang halaman'],
  ['The PDF could not be opened: cannot open broken document', 'Fail tidak dapat dibuka'],
  ['The image could not be read: cannot identify image file', 'Fail tidak dapat dibuka'],
  ['OCR is not available: OCR_MODEL_PATH does not exist', 'OCR'],
  ['OCR model check failed: trocr weights differ. Fix OCR_MODEL_PATH', 'OCR'],
  ['jawi_text cannot be empty', 'Sila masukkan teks Jawi'],
  ['jawi_text is too long (60000 characters). The limit is 50000.', '60000 aksara'],
  ['jawi_text has no Jawi letters.', 'tidak mengandungi huruf Jawi'],
  ['LLM provider is not available: OPENROUTER_API_KEY is not set.', 'Perkhidmatan AI tidak tersedia'],
  ['OpenRouter API error 402: {"error":"Insufficient credits"}', 'Kredit perkhidmatan AI telah habis'],
  ['OpenRouter API error 401: invalid key', 'tidak sah'],
  ["Model 'x/y' is not allowed. Allowed models: a", 'tidak dibenarkan'],
  ['Stage exceeded 180.0s timeout.', 'terlalu lama'],
  ['No OCR text was produced, so the agent stages were skipped.', 'Tiada teks Jawi dikesan'],
  ['The page does not look like Jawi text, so the AI stages were skipped to save cost. Reason: only 3% of the letters read are Jawi.', 'tidak kelihatan seperti teks Jawi'],
  ['The OCR model could not read this page with confidence, so the AI stages were skipped to save cost. Reason: the OCR model was unsure of what it read (mean confidence 0.72, at least 0.85 needed).', 'tidak dapat membaca tulisan pada halaman ini dengan yakin'],
  ['The server restarted before this run finished.', 'dimulakan semula'],
  ['The connection closed before the run finished. Run ID r1: its status is at /api/runs/r1.', 'Sambungan terputus'],
  ['Run not found.', 'tidak dijumpai'],
  ['The run has not finished yet, so it cannot be reviewed.', 'belum selesai'],
  ['Reviewer name cannot be empty.', 'nama anda'],
  ['HTTP 500', 'Ralat berlaku pada pelayan'],
  // Cloudflare's own error pages when the tunnel cannot reach the laptop.
  ['HTTP 502', 'sambungan terputus). Tunggu'],
  ['HTTP 530', 'sambungan terputus). Tunggu'],
  ['The system is busy: 10 documents are waiting. Try again in a few minutes.', '10 dokumen sedang menunggu'],
  ['The connection closed before the run finished.', 'jangan muat naik semula'],
  ['The server could not be reached, so the status of this document is unknown.', 'status dokumen ini tidak diketahui'],
  ['The online storage cannot be reached right now. Try again in a few minutes.', 'Storan dalam talian'],
  ['No OCR text was produced, so the agent stages were skipped. Cause: SupabaseError: HTTP 503 busy', 'Storan dalam talian'],
];

test('each known server message becomes a Malay sentence', () => {
  for (const [raw, expected] of CASES) {
    const { text, known } = toMalay(raw);
    assert.equal(known, true, raw);
    assert.ok(text.includes(expected), `${raw} -> ${text}`);
  }
});

test('numbers from the server message are kept', () => {
  assert.match(toMalay('File is too large. The limit is 10 MB.').text, /10 MB/);
  assert.match(toMalay('The document has 31 pages. The limit is 30.').text, /31 halaman.*30 halaman/);
});

test('Malay messages written by the page are shown unchanged', () => {
  for (const raw of ['Sila log masuk semula.', 'Pilih fail PDF, PNG atau JPEG dahulu.']) {
    assert.deepEqual(toMalay(raw), { text: raw, known: true });
  }
  // The server's bracketed English is left for the English view.
  assert.deepEqual(toMalay('Kata laluan salah. (Wrong password.)'), { text: 'Kata laluan salah.', known: true });
});

test('an unknown or empty message gets the general Malay sentence, marked unknown', () => {
  assert.deepEqual(toMalay('Something odd: KeyError x'), { text: GENERAL, known: false });
  assert.deepEqual(toMalay(''), { text: GENERAL, known: false });
  assert.deepEqual(toMalay(undefined), { text: GENERAL, known: false });
});

// Causes shown in "Status semakan" when one stage could not finish (the run still ends).
const { stageCause } = require(path.join(__dirname, '..', 'frontend', 'error_messages.js'));
const CAUSE_CASES = [
  ['LLMAccountError: OpenRouter API error 402: {"error":{"message":"Insufficient credits"}}', 'kredit perkhidmatan AI telah habis'],
  ['LLMAccountError: OpenRouter API error 401: {"error":"No auth credentials found"}', 'kunci perkhidmatan AI tidak sah'],
  ['RuntimeError: OpenRouter API error 429: rate limited', 'terlalu banyak permintaan'],
  ['RuntimeError: OpenRouter API error 503: upstream unavailable', 'tidak dapat dihubungi'],
  ['APIConnectionError: Connection error.', 'tidak dapat dihubungi'],
  ['APITimeoutError: Request timed out.', 'tidak dapat dihubungi'],
  ['Stage exceeded 180.0s timeout.', 'terlalu lama'],
  ['Stage returned empty output.', 'tidak memberi sebarang hasil'],
  ['OCR failed on page(s) 2: Stage exceeded 600s timeout.', 'halaman 2 tidak dapat dibaca (peringkat ini mengambil masa terlalu lama'],
  ['OCR failed on page(s) 1, 3: ValueError: odd', 'halaman 1, 3 tidak dapat dibaca'],
];

test('every known stage failure has a Malay cause', () => {
  for (const [raw, expected] of CAUSE_CASES) {
    const cause = stageCause(raw);
    assert.ok(cause && cause.includes(expected), `${raw} -> ${cause}`);
  }
});

test('an unknown or missing stage error gives no cause, so the generic sentence stays', () => {
  for (const raw of ['KeyError: x', '', null, undefined]) assert.equal(stageCause(raw), null);
});

// English view (BM / EN switch): every rule and cause has an English sentence too.
const { translate, GENERAL_EN } = require(path.join(__dirname, '..', 'frontend', 'error_messages.js'));
const MALAY_WORDS = /\b(sila|tidak|dahulu|halaman|pelayan|dokumen|perkhidmatan|hubungi|muat|naik)\b/i;

test('each known server message also has an English sentence with the same numbers', () => {
  for (const [raw] of CASES) {
    const { text, known } = translate(raw, 'en');
    assert.equal(known, true, raw);
    assert.ok(!MALAY_WORDS.test(text), `${raw} -> ${text}`);
  }
  assert.match(translate('The document has 31 pages. The limit is 30.', 'en').text, /31 pages.*30 pages/);
});

test('server Malay messages show their bracketed English in the English view', () => {
  assert.deepEqual(translate('Kata laluan salah. (Wrong password.)', 'en'), { text: 'Wrong password.', known: true });
  assert.deepEqual(translate('Sila log masuk dahulu. (Please log in first.)', 'en'), { text: 'Please log in first.', known: true });
  assert.deepEqual(translate('Something odd', 'en'), { text: GENERAL_EN, known: false });
});

test('every known stage failure has an English cause', () => {
  for (const [raw] of CAUSE_CASES) {
    const cause = stageCause(raw, 'en');
    assert.ok(cause && !MALAY_WORDS.test(cause), `${raw} -> ${cause}`);
  }
  assert.match(stageCause('OCR failed on page(s) 2: Stage exceeded 600s timeout.', 'en'), /page\(s\) 2 could not be read \(this step took too long/);
});

// UAT bug of 19 Dec 2026: with the server off, the page must never claim the document is still being processed.
test('an unreachable server or a closed connection never says the document is still processing', () => {
  const lost = [
    'The server could not be reached, so the status of this document is unknown.',
    'The connection closed before the run finished.',
    'Failed to fetch',
    'HTTP 530',
  ];
  for (const raw of lost) {
    for (const lang of ['ms', 'en']) {
      const { text } = require(path.join(__dirname, '..', 'frontend', 'error_messages.js')).translate(raw, lang);
      assert.doesNotMatch(text, /masih diproses|still being processed|still processing/i, `${raw} (${lang}) -> ${text}`);
    }
  }
});
