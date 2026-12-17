/*
 * Malay messages for the errors a librarian can meet. The API keeps its English `detail`
 * (it is also read by scripts and tests); the page shows the Malay sentence and keeps the
 * original text for the "Butiran teknikal" view.
 *
 * toMalay(raw) returns { text, known }: `text` is the Malay sentence to show and `known` says
 * whether the raw message was recognised. An unrecognised message gets a general Malay sentence,
 * and the page shows the raw text under it so no information is lost.
 *
 * Loaded by index.html as /assets/error_messages.js; tests/test_error_messages.js runs it under Node.
 */
(function (root) {
  'use strict';

  // Order matters: the first pattern that matches wins.
  const RULES = [
    // Browser-level network failures (Chrome, Firefox, Safari wording).
    [/Failed to fetch|NetworkError|Load failed|network connection was lost/i,
      () => 'Pelayan sistem tidak dapat dihubungi. Pastikan sistem sedang berjalan dan sambungan internet aktif, kemudian cuba lagi.'],

    // Upload checks (POST /api/documents).
    [/Unsupported file type/i,
      () => 'Jenis fail tidak disokong. Sila muat naik fail PDF, PNG atau JPEG.'],
    [/File is too large\. The limit is (\d+) MB/i,
      m => `Fail terlalu besar. Had maksimum ialah ${m[1]} MB. Kecilkan saiz fail atau pisahkan dokumen, kemudian cuba lagi.`],
    [/The document has (\d+) pages\. The limit is (\d+)/i,
      m => `Dokumen ini mempunyai ${m[1]} halaman. Had maksimum ialah ${m[2]} halaman. Pisahkan dokumen kepada beberapa fail.`],
    [/password protected/i,
      () => 'PDF ini dilindungi kata laluan. Buang kata laluan dahulu, kemudian muat naik semula.'],
    [/PDF has no pages/i,
      () => 'PDF ini tidak mempunyai sebarang halaman.'],
    [/PDF could not be opened|image could not be read/i,
      () => 'Fail tidak dapat dibuka. Fail mungkin rosak. Simpan atau imbas semula dokumen, kemudian muat naik lagi.'],
    [/The system is busy: (\d+) documents are waiting/i,
      m => `Sistem sedang sibuk: ${m[1]} dokumen sedang menunggu giliran. Sila cuba muat naik semula dalam 5 hingga 10 minit.`],
    [/OCR is not available|OCR model check failed/i,
      () => 'Model pembacaan Jawi (OCR) tidak tersedia pada pelayan. Sila hubungi pentadbir sistem.'],

    // Pasted text checks (POST /api/pipeline/run).
    [/jawi_text cannot be empty/i,
      () => 'Sila masukkan teks Jawi dahulu.'],
    [/jawi_text is too long \((\d+) characters\)\. The limit is (\d+)/i,
      m => `Teks terlalu panjang (${m[1]} aksara). Had maksimum ialah ${m[2]} aksara.`],
    [/no Jawi letters/i,
      () => 'Teks ini tidak mengandungi huruf Jawi. Sila tampal teks yang ditulis dalam tulisan Jawi.'],

    // LLM provider (OpenRouter).
    [/LLM provider is not available|OPENROUTER_API_KEY|ALLOW_EXTERNAL_MANUSCRIPT_API/i,
      () => 'Perkhidmatan AI tidak tersedia pada pelayan ini (kunci API atau tetapan). Sila hubungi pentadbir sistem.'],
    [/OpenRouter API error 402/i,
      () => 'Kredit perkhidmatan AI telah habis. Sila hubungi pentadbir sistem.'],
    [/OpenRouter API error 40[13]/i,
      () => 'Kunci perkhidmatan AI tidak sah atau tidak dibenarkan. Sila hubungi pentadbir sistem.'],
    [/Model '.*' is not allowed|Mock mode is only available/i,
      () => 'Model AI yang dipilih tidak dibenarkan pada pelayan ini. Pilih model lain atau gunakan tetapan asal.'],
    [/exceeded .*timeout/i,
      () => 'Satu peringkat mengambil masa terlalu lama dan dihentikan. Sila cuba lagi.'],

    // Upload runs.
    [/No OCR text was produced/i,
      () => 'Tiada teks Jawi dikesan pada imbasan ini, jadi terjemahan dan ringkasan tidak dijalankan. Pastikan fail ialah imbasan halaman bertulisan Jawi yang jelas dan tidak terbalik.'],
    [/server restarted before this run finished/i,
      () => 'Pelayan dimulakan semula sebelum proses selesai. Sila muat naik dokumen sekali lagi.'],
    [/connection closed before the run finished/i,
      () => 'Sambungan terputus sebelum proses selesai. Dokumen anda masih diproses di pelayan, jadi jangan muat naik semula. Muat semula halaman ini dalam beberapa minit untuk melihat hasilnya, atau buka dokumen itu dari senarai "Dokumen terdahulu".'],
    [/Run not found|Page not found/i,
      () => 'Rekod dokumen ini tidak dijumpai.'],
    [/has not finished yet/i,
      () => 'Proses belum selesai. Tunggu sehingga selesai, kemudian cuba lagi.'],
    [/Reviewer name cannot be empty/i,
      () => 'Sila tulis nama anda sebelum menghantar semakan.'],

    // Anything else, by HTTP status.
    [/HTTP 413/, () => 'Fail atau teks terlalu besar untuk diproses.'],
    // Cloudflare answers these with its own page when the tunnel cannot reach the laptop.
    [/HTTP (502|504|52\d|530)\b/,
      () => 'Pelayan sistem tidak dapat dihubungi buat masa ini (sambungan terowong terputus). Tunggu satu atau dua minit, kemudian muat semula halaman ini.'],
    [/HTTP 5\d\d/, () => 'Ralat berlaku pada pelayan. Sila cuba lagi sebentar lagi.'],
  ];

  const GENERAL = 'Ralat tidak dijangka berlaku. Sila cuba lagi. Jika ralat berulang, hubungi pentadbir sistem.';

  // Why one stage could not finish, as a short Malay clause for "Status semakan". The run still
  // ends with the earlier stages' output, so these are causes, not error boxes. Order matters.
  const CAUSES = [
    [/OpenRouter API error 402/i, 'kredit perkhidmatan AI telah habis. Maklumkan kepada pentadbir sistem; dokumen lain juga akan terjejas sehingga kredit ditambah'],
    [/OpenRouter API error 40[13]/i, 'kunci perkhidmatan AI tidak sah atau tidak dibenarkan. Maklumkan kepada pentadbir sistem'],
    [/OpenRouter API error 429/i, 'perkhidmatan AI menerima terlalu banyak permintaan pada masa itu. Cuba muat naik semula dalam beberapa minit'],
    [/OpenRouter API error 5\d\d|APIConnectionError|Connection error|APITimeoutError|Request timed out/i,
      'perkhidmatan AI tidak dapat dihubungi pada masa itu. Cuba muat naik semula dalam beberapa minit'],
    [/exceeded .*timeout/i, 'peringkat ini mengambil masa terlalu lama dan dihentikan'],
    [/returned empty output/i, 'agen tidak memberi sebarang hasil'],
    [/OCR failed on page\(s\) ([\d, ]+)/i, null],  // handled below: names the pages
  ];

  function stageCause(raw) {
    const message = String(raw == null ? '' : raw);
    if (!message.trim()) return null;
    const pages = message.match(/OCR failed on page\(s\) ([\d, ]+)/i);
    if (pages) {
      const inner = message.slice(pages.index + pages[0].length);
      const cause = stageCause(inner);
      return `halaman ${pages[1].trim()} tidak dapat dibaca` + (cause ? ` (${cause})` : '');
    }
    for (const [pattern, text] of CAUSES) {
      if (text && pattern.test(message)) return text;
    }
    return null;
  }

  // Messages the page already writes in Malay are shown as they are.
  const ALREADY_MALAY = /^(Sila |Pilih |Teks |Mod |Kata laluan|Terlalu banyak|Proses |Fail |Imej )/;

  function toMalay(raw) {
    const message = String(raw == null ? '' : raw).trim();
    if (!message) return { text: GENERAL, known: false };
    if (ALREADY_MALAY.test(message)) return { text: message, known: true };
    for (const [pattern, build] of RULES) {
      const match = message.match(pattern);
      if (match) return { text: build(match), known: true };
    }
    return { text: GENERAL, known: false };
  }

  const api = { toMalay, stageCause, GENERAL };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ErrorMessages = api;
})(typeof window !== 'undefined' ? window : globalThis);
