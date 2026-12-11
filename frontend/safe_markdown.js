/*
 * Safe display of the small amount of Markdown the LLM stages write (**bold**, *italic*,
 * headings, bullets). The stored outputs keep the model's text unchanged: this only changes
 * how the page shows it.
 *
 * Model output is never parsed as HTML. parseLines() turns the text into plain tokens, and
 * renderSafeMarkdown() builds <strong> and <em> elements whose text is set with createTextNode,
 * so a model that writes <script> or <img onerror=...> shows that text literally.
 *
 * Loaded by index.html as /assets/safe_markdown.js; tests/test_safe_markdown.js runs the
 * parser under Node.
 */
(function (root) {
  'use strict';

  const HEADING = /^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$/;
  const BULLET = /^(\s*)[*+-]\s+(.*)$/;
  const RULE = /^\s{0,3}([*_-])(?:\s*\1){2,}\s*$/;

  // Inline tokens: { text, bold, italic }. Unmatched markers stay as literal text.
  function parseInline(line, bold = false, italic = false) {
    const tokens = [];
    let plain = '';
    let i = 0;
    const flush = () => {
      if (plain) tokens.push({ text: plain, bold, italic });
      plain = '';
    };
    while (i < line.length) {
      if (line.startsWith('**', i) || line.startsWith('__', i)) {
        const marker = line.slice(i, i + 2);
        let end = line.indexOf(marker, i + 2);
        // In "**a *b***" the bold closes on the last two markers of the run.
        while (end !== -1 && line[end + 2] === marker[0]) end += 1;
        const inner = end > i + 2 ? line.slice(i + 2, end) : '';
        if (inner.trim() && !(marker === '__' && /\w/.test(line[i - 1] || ''))) {
          flush();
          tokens.push(...parseInline(inner, true, italic));
          i = end + 2;
          continue;
        }
      } else if (line[i] === '*' && line[i + 1] && line[i + 1] !== ' ') {
        // A single * opens italic only when a non-space follows it and a closing * comes
        // after a non-space, so "5 * 3" and a lone asterisk stay as they are.
        let end = i + 1;
        while ((end = line.indexOf('*', end + 1)) !== -1) {
          if (line[end - 1] !== ' ' && line[end + 1] !== '*') break;
        }
        if (end !== -1) {
          flush();
          tokens.push(...parseInline(line.slice(i + 1, end), bold, true));
          i = end + 1;
          continue;
        }
      }
      plain += line[i];
      i += 1;
    }
    flush();
    return tokens;
  }

  // One entry per input line: { tokens }. Headings become bold, bullets start with "• ",
  // and a horizontal rule (---, ***) becomes an empty line.
  function parseLines(text) {
    return String(text == null ? '' : text).replace(/\r\n?/g, '\n').split('\n').map(line => {
      if (RULE.test(line)) return { tokens: [] };
      const heading = line.match(HEADING);
      if (heading) return { tokens: parseInline(heading[1], true) };
      const bullet = line.match(BULLET);
      if (bullet) return { tokens: [{ text: `${bullet[1]}• `, bold: false, italic: false }, ...parseInline(bullet[2])] };
      return { tokens: parseInline(line) };
    });
  }

  // Plain text without the markers, for places that cannot hold elements.
  function toPlainText(text) {
    return parseLines(text).map(line => line.tokens.map(token => token.text).join('')).join('\n');
  }

  // Replace target's content with the rendered text. Needs a white-space: pre-wrap target.
  function renderSafeMarkdown(target, text) {
    const doc = target.ownerDocument;
    target.textContent = '';
    parseLines(text).forEach((line, index) => {
      if (index > 0) target.appendChild(doc.createTextNode('\n'));
      line.tokens.forEach(token => {
        let node = doc.createTextNode(token.text);
        if (token.italic) { const em = doc.createElement('em'); em.appendChild(node); node = em; }
        if (token.bold) { const strong = doc.createElement('strong'); strong.appendChild(node); node = strong; }
        target.appendChild(node);
      });
    });
  }

  const api = { parseInline, parseLines, toPlainText, renderSafeMarkdown };
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.SafeMarkdown = api;
})(typeof window !== 'undefined' ? window : globalThis);
