/*
 * Malay (and English) messages for the errors a librarian can meet. The API keeps its English `detail`
 * (it is also read by scripts and tests); the page shows the Malay sentence and keeps the
 * original text for the "Butiran teknikal" view.
 *
 * translate(raw, lang) and toMalay(raw) return { text, known }: `text` is the Malay sentence to show and `known` says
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
      () => ['Pelayan sistem tidak dapat dihubungi. Pastikan sistem sedang berjalan dan sambungan internet aktif, kemudian cuba lagi.', 'The server cannot be reached. Check your internet connection, then try again.']],

    // Upload checks (POST /api/documents).
    [/Unsupported file type/i,
      () => ['Jenis fail tidak disokong. Sila muat naik fail PDF, PNG atau JPEG.', 'This file type is not supported. Please upload a PDF, PNG or JPEG file.']],
    [/File is too large\. The limit is (\d+) MB/i,
      m => [`Fail terlalu besar. Had maksimum ialah ${m[1]} MB. Kecilkan saiz fail atau pisahkan dokumen, kemudian cuba lagi.`, `The file is too large. The limit is ${m[1]} MB. Make the file smaller or split the document, then try again.`]],
    [/The document has (\d+) pages\. The limit is (\d+)/i,
      m => [`Dokumen ini mempunyai ${m[1]} halaman. Had maksimum ialah ${m[2]} halaman. Pisahkan dokumen kepada beberapa fail.`, `This document has ${m[1]} pages. The limit is ${m[2]} pages. Split the document into several files.`]],
    [/password protected/i,
      () => ['PDF ini dilindungi kata laluan. Buang kata laluan dahulu, kemudian muat naik semula.', 'This PDF is password protected. Remove the password, then upload it again.']],
    [/PDF has no pages/i,
      () => ['PDF ini tidak mempunyai sebarang halaman.', 'This PDF has no pages.']],
    [/PDF could not be opened|image could not be read/i,
      () => ['Fail tidak dapat dibuka. Fail mungkin rosak. Simpan atau imbas semula dokumen, kemudian muat naik lagi.', 'The file could not be opened and may be damaged. Save or scan the document again, then upload it.']],
    [/The system is busy: (\d+) documents are waiting/i,
      m => [`Sistem sedang sibuk: ${m[1]} dokumen sedang menunggu giliran. Sila cuba muat naik semula dalam 5 hingga 10 minit.`, `The system is busy: ${m[1]} documents are waiting. Please upload again in 5 to 10 minutes.`]],
    // Supabase, the store (STORAGE_BACKEND=supabase), could not be reached after three attempts.
    [/online storage cannot be reached|SupabaseError/i,
      () => ['Storan dalam talian tidak dapat dihubungi sekarang. Cuba lagi dalam beberapa minit. Jika masih gagal, sila hubungi pentadbir sistem.', 'The online storage cannot be reached right now. Try again in a few minutes. If it still fails, please contact the system administrator.']],
    [/OCR is not available|OCR model check failed/i,
      () => ['Model pembacaan Jawi (OCR) tidak tersedia pada pelayan. Sila hubungi pentadbir sistem.', 'Jawi text recognition (OCR) is not available on the server. Please contact the system administrator.']],

    // Pasted text checks (POST /api/pipeline/run).
    [/jawi_text cannot be empty/i,
      () => ['Sila masukkan teks Jawi dahulu.', 'Please enter some Jawi text first.']],
    [/jawi_text is too long \((\d+) characters\)\. The limit is (\d+)/i,
      m => [`Teks terlalu panjang (${m[1]} aksara). Had maksimum ialah ${m[2]} aksara.`, `The text is too long (${m[1]} characters). The limit is ${m[2]} characters.`]],
    [/no Jawi letters/i,
      () => ['Teks ini tidak mengandungi huruf Jawi. Sila tampal teks yang ditulis dalam tulisan Jawi.', 'This text has no Jawi letters. Please paste text written in Jawi script.']],

    // LLM provider (OpenRouter).
    [/LLM provider is not available|OPENROUTER_API_KEY|ALLOW_EXTERNAL_MANUSCRIPT_API/i,
      () => ['Perkhidmatan AI tidak tersedia pada pelayan ini (kunci API atau tetapan). Sila hubungi pentadbir sistem.', 'The AI service is not available on this server (API key or settings). Please contact the system administrator.']],
    [/OpenRouter API error 402/i,
      () => ['Kredit perkhidmatan AI telah habis. Sila hubungi pentadbir sistem.', 'The AI service has run out of credit. Please contact the system administrator.']],
    [/OpenRouter API error 40[13]/i,
      () => ['Kunci perkhidmatan AI tidak sah atau tidak dibenarkan. Sila hubungi pentadbir sistem.', 'The AI service key is not valid or not allowed. Please contact the system administrator.']],
    [/Model '.*' is not allowed|Mock mode is only available/i,
      () => ['Model AI yang dipilih tidak dibenarkan pada pelayan ini. Pilih model lain atau gunakan tetapan asal.', 'The chosen AI model is not allowed on this server. Choose another model or use the default.']],
    [/exceeded .*timeout/i,
      () => ['Satu peringkat mengambil masa terlalu lama dan dihentikan. Sila cuba lagi.', 'A step took too long and was stopped. Please try again.']],

    // Upload runs.
    [/does not look like Jawi text/i,
      () => ['Halaman ini tidak kelihatan seperti teks Jawi, jadi terjemahan dan ringkasan tidak dijalankan. Sila muat naik imbasan halaman Majalah Qalam yang bertulisan Jawi.', 'This page does not look like Jawi text, so no translation or summary was made. Please upload a scan of a Majalah Qalam page written in Jawi.']],
    // A confident-reading failure: also real Jawi the model cannot read (a low-resolution scan, a modern Jawi PDF).
    [/could not read this page with confidence/i,
      () => ['Sistem tidak dapat membaca tulisan pada halaman ini dengan yakin, jadi terjemahan dan ringkasan tidak dijalankan. Ini berlaku jika fail bukan halaman Majalah Qalam bertulisan Jawi, atau jika imbasannya kabur, beresolusi rendah atau kebanyakannya gambar. Sila muat naik imbasan halaman Majalah Qalam yang jelas.', 'The system could not read the writing on this page with confidence, so no translation or summary was made. This happens when the file is not a Majalah Qalam page in Jawi, or when the scan is blurred, low in resolution or mostly pictures. Please upload a clear scan of a Majalah Qalam page.']],
    [/No OCR text was produced/i,
      () => ['Tiada teks Jawi dikesan pada imbasan ini, jadi terjemahan dan ringkasan tidak dijalankan. Pastikan fail ialah imbasan halaman bertulisan Jawi yang jelas dan tidak terbalik.', 'No Jawi text was found on this scan, so no translation or summary was made. Make sure the file is a clear, upright scan of a page in Jawi.']],
    [/server restarted before this run finished/i,
      () => ['Pelayan dimulakan semula sebelum proses selesai. Sila muat naik dokumen sekali lagi.', 'The server restarted before processing finished. Please upload the document again.']],
    // The page gave up reaching the server: it cannot know whether the run is still going, so it never says it is.
    [/server could not be reached, so the status of this document is unknown/i,
      () => ['Pelayan sistem tidak dapat dihubungi, jadi status dokumen ini tidak diketahui. Pelayan mungkin telah berhenti, jadi proses mungkin tidak selesai. Jangan muat naik semula dahulu: apabila pelayan berjalan semula, muat semula halaman ini atau buka dokumen itu dari senarai "Dokumen terdahulu" untuk melihat keputusannya.', 'The server cannot be reached, so the status of this document is unknown. The server may have stopped, so processing may not have finished. Do not upload it again yet: when the server is running again, reload this page or open the document from "Earlier documents" to see the result.']],
    [/connection closed before the run finished/i,
      () => ['Sambungan terputus sebelum keputusan diterima. Status dokumen ini belum diketahui, jadi jangan muat naik semula dahulu. Muat semula halaman ini dalam beberapa minit, atau buka dokumen itu dari senarai "Dokumen terdahulu".', 'The connection closed before the result arrived. The status of this document is not known yet, so do not upload it again yet. Reload this page in a few minutes, or open it from "Earlier documents".']],
    [/Run not found|Page not found/i,
      () => ['Rekod dokumen ini tidak dijumpai.', 'This document record was not found.']],
    [/has not finished yet/i,
      () => ['Proses belum selesai. Tunggu sehingga selesai, kemudian cuba lagi.', 'Processing has not finished yet. Wait until it finishes, then try again.']],
    [/Reviewer name cannot be empty/i,
      () => ['Sila tulis nama anda sebelum menghantar semakan.', 'Please write your name before you send the review.']],

    // Anything else, by HTTP status.
    [/HTTP 413/, () => ['Fail atau teks terlalu besar untuk diproses.', 'The file or text is too large to process.']],
    // Cloudflare answers these with its own page when the tunnel cannot reach the laptop.
    [/HTTP (502|504|52\d|530)\b/,
      () => ['Pelayan sistem tidak dapat dihubungi buat masa ini (sambungan terputus). Tunggu satu atau dua minit, kemudian muat semula halaman ini.', 'The server cannot be reached at the moment (connection lost). Wait a minute or two, then reload this page.']],
    [/HTTP 5\d\d/, () => ['Ralat berlaku pada pelayan. Sila cuba lagi sebentar lagi.', 'A server error occurred. Please try again shortly.']],
  ];

  const GENERAL = 'Ralat tidak dijangka berlaku. Sila cuba lagi. Jika ralat berulang, hubungi pentadbir sistem.';
  const GENERAL_EN = 'An unexpected error occurred. Please try again. If it happens again, contact the system administrator.';

  // Why one stage could not finish, as a short Malay clause for "Status semakan". The run still
  // ends with the earlier stages' output, so these are causes, not error boxes. Order matters.
  const CAUSES = [
    [/OpenRouter API error 402/i, ['kredit perkhidmatan AI telah habis. Maklumkan kepada pentadbir sistem; dokumen lain juga akan terjejas sehingga kredit ditambah', 'the AI service has run out of credit. Tell the system administrator; other documents are affected until credit is added']],
    [/OpenRouter API error 40[13]/i, ['kunci perkhidmatan AI tidak sah atau tidak dibenarkan. Maklumkan kepada pentadbir sistem', 'the AI service key is not valid or not allowed. Tell the system administrator']],
    [/OpenRouter API error 429/i, ['perkhidmatan AI menerima terlalu banyak permintaan pada masa itu. Cuba muat naik semula dalam beberapa minit', 'the AI service had too many requests at that moment. Upload again in a few minutes']],
    [/OpenRouter API error 5\d\d|APIConnectionError|Connection error|APITimeoutError|Request timed out/i,
      ['perkhidmatan AI tidak dapat dihubungi pada masa itu. Cuba muat naik semula dalam beberapa minit', 'the AI service could not be reached at that moment. Upload again in a few minutes']],
    [/exceeded .*timeout/i, ['peringkat ini mengambil masa terlalu lama dan dihentikan', 'this step took too long and was stopped']],
    [/returned empty output/i, ['agen tidak memberi sebarang hasil', 'the agent gave no output']],
    [/OCR failed on page\(s\) ([\d, ]+)/i, null],  // handled below: names the pages
  ];

  const pick = (pair, lang) => (lang === 'en' ? pair[1] : pair[0]);

  function stageCause(raw, lang = 'ms') {
    const message = String(raw == null ? '' : raw);
    if (!message.trim()) return null;
    const pages = message.match(/OCR failed on page\(s\) ([\d, ]+)/i);
    if (pages) {
      const inner = message.slice(pages.index + pages[0].length);
      const cause = stageCause(inner, lang);
      const head = lang === 'en' ? `page(s) ${pages[1].trim()} could not be read` : `halaman ${pages[1].trim()} tidak dapat dibaca`;
      return head + (cause ? ` (${cause})` : '');
    }
    for (const [pattern, text] of CAUSES) {
      if (text && pattern.test(message)) return pick(text, lang);
    }
    return null;
  }

  // Messages the page or the server already writes in Malay are shown as they are. The server
  // adds its English in brackets at the end ("Kata laluan salah. (Wrong password.)").
  const ALREADY_MALAY = /^(Sila |Pilih |Teks |Mod |Kata laluan|Terlalu banyak|Proses |Fail |Imej |ID pengguna)/;
  const BRACKETED_ENGLISH = /^(.*?)\s*\(([^()]+)\)\s*$/;

  // translate(raw, lang) returns { text, known } in Bahasa Melayu ('ms') or English ('en').
  function translate(raw, lang = 'ms') {
    const message = String(raw == null ? '' : raw).trim();
    const general = lang === 'en' ? GENERAL_EN : GENERAL;
    if (!message) return { text: general, known: false };
    if (ALREADY_MALAY.test(message)) {
      const both = message.match(BRACKETED_ENGLISH);
      if (lang === 'en') return { text: both ? both[2] : message, known: true };
      return { text: both ? both[1] : message, known: true };
    }
    for (const [pattern, build] of RULES) {
      const match = message.match(pattern);
      if (match) return { text: pick(build(match), lang), known: true };
    }
    return { text: general, known: false };
  }

  const toMalay = raw => translate(raw, 'ms');

  const api = { toMalay, translate, stageCause, GENERAL, GENERAL_EN };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.ErrorMessages = api;
})(typeof window !== 'undefined' ? window : globalThis);
