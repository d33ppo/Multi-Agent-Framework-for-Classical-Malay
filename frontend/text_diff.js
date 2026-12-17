/*
 * Word-level comparison of a librarian's corrected text with the AI text, so the reader view can
 * mark what the librarian changed: added or changed words and removed words. Nothing is stored;
 * the review record keeps the corrected text and the run keeps the AI text.
 *
 * diffWords(before, after) returns [{ type: 'same' | 'add' | 'del', text }], in reading order,
 * where joining the 'same' and 'add' parts gives `after` and joining 'same' and 'del' gives
 * `before`. Spaces and line breaks are kept as their own tokens, so the text keeps its layout.
 *
 * Loaded by index.html as /assets/text_diff.js; tests/test_text_diff.js runs it under Node.
 */
(function (root) {
  'use strict';

  // Above this many token pairs the middle part is shown as one replacement, not word by word.
  const MAX_CELLS = 4000000;

  const tokens = text => (text || '').split(/(\s+)/).filter(token => token !== '');

  function push(parts, type, text) {
    if (!text) return;
    const last = parts[parts.length - 1];
    if (last && last.type === type) last.text += text;
    else parts.push({ type, text });
  }

  function diffWords(before, after) {
    const a = tokens(before);
    const b = tokens(after);
    // Most corrections touch a few words: the common start and end are compared cheaply first.
    let start = 0;
    while (start < a.length && start < b.length && a[start] === b[start]) start++;
    let endA = a.length;
    let endB = b.length;
    while (endA > start && endB > start && a[endA - 1] === b[endB - 1]) { endA--; endB--; }
    const parts = [];
    push(parts, 'same', a.slice(0, start).join(''));
    const midA = a.slice(start, endA);
    const midB = b.slice(start, endB);
    if (midA.length * midB.length > MAX_CELLS) {
      push(parts, 'del', midA.join(''));
      push(parts, 'add', midB.join(''));
    } else {
      // Longest common subsequence of tokens, then walked from the start.
      const n = midA.length;
      const m = midB.length;
      const table = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
      for (let i = n - 1; i >= 0; i--) {
        for (let j = m - 1; j >= 0; j--) {
          table[i][j] = midA[i] === midB[j] ? table[i + 1][j + 1] + 1 : Math.max(table[i + 1][j], table[i][j + 1]);
        }
      }
      let i = 0;
      let j = 0;
      while (i < n || j < m) {
        if (i < n && j < m && midA[i] === midB[j]) { push(parts, 'same', midA[i]); i++; j++; }
        else if (j < m && (i === n || table[i][j + 1] >= table[i + 1][j])) { push(parts, 'add', midB[j]); j++; }
        else { push(parts, 'del', midA[i]); i++; }
      }
    }
    push(parts, 'same', a.slice(endA).join(''));
    // Each run of changes is shown as its removed words, then its added words. A space between two
    // changes belongs to the change (it is in both texts, so it goes to both sides).
    const out = [];
    let block = null;
    const flush = () => {
      if (block) { push(out, 'del', block.del); push(out, 'add', block.add); }
      block = null;
    };
    parts.forEach((part, k) => {
      const glue = part.type === 'same' && /^\s+$/.test(part.text) && block &&
        k + 1 < parts.length && parts[k + 1].type !== 'same';
      if (part.type === 'same' && !glue) { flush(); push(out, 'same', part.text); return; }
      block = block || { del: '', add: '' };
      if (part.type !== 'add') block.del += part.text;
      if (part.type !== 'del') block.add += part.text;
    });
    flush();
    return out;
  }

  // The LLM writes some Markdown (**bold**, *italic*, # heading). A corrected text is compared as
  // plain words, so a changed mark does not show up as a changed word.
  function plainMarkdown(text) {
    return (text || '')
      .replace(/^\s{0,3}#{1,6}\s+/gm, '')
      .replace(/\*\*(.+?)\*\*/gs, '$1')
      // No look-behind: Safari before iOS 16.4 cannot parse it, and the whole file would fail.
      .replace(/(^|[^*\w])\*(?!\s)(.*?\S)\*(?![*\w])/gs, '$1$2');
  }

  const api = { diffWords, plainMarkdown, MAX_CELLS };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.TextDiff = api;
})(typeof window !== 'undefined' ? window : globalThis);
