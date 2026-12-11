// Run with: node --test tests/test_safe_markdown.js
// (tests/test_frontend_markdown.py runs it from pytest when Node is installed.)
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const { parseInline, parseLines, toPlainText, renderSafeMarkdown } =
  require(path.join(__dirname, '..', 'frontend', 'safe_markdown.js'));

const plain = text => ({ text, bold: false, italic: false });
const bold = text => ({ text, bold: true, italic: false });
const italic = text => ({ text, bold: false, italic: true });

// A minimal stand-in for the browser DOM: enough to see which nodes are created.
function fakeDocument() {
  const doc = {
    createTextNode: text => ({ nodeType: 3, text }),
    createElement: tag => ({ nodeType: 1, tag, children: [], appendChild(child) { this.children.push(child); } }),
  };
  return doc;
}

function fakeTarget() {
  const doc = fakeDocument();
  return {
    ownerDocument: doc,
    children: ['old content'],
    set textContent(value) { this.children = value ? [doc.createTextNode(value)] : []; },
    appendChild(child) { this.children.push(child); },
  };
}

test('bold heading written by the translation model (seen on page 1950_07_002)', () => {
  assert.deepEqual(parseInline('**Gambar Kulit:**'), [bold('Gambar Kulit:')]);
  assert.deepEqual(toPlainText('**Gambar Kulit:**\nGambar pada kulit hadapan'), 'Gambar Kulit:\nGambar pada kulit hadapan');
});

test('bold and italic inside a sentence', () => {
  assert.deepEqual(parseInline('Ibu **Fatmawati** dan *Sukarno* di Jakarta'), [
    plain('Ibu '), bold('Fatmawati'), plain(' dan '), italic('Sukarno'), plain(' di Jakarta'),
  ]);
  assert.deepEqual(parseInline('__tebal__ sahaja'), [bold('tebal'), plain(' sahaja')]);
  assert.deepEqual(parseInline('**tebal dan *condong***'), [bold('tebal dan '), { text: 'condong', bold: true, italic: true }]);
});

test('markers without a pair stay as literal text', () => {
  for (const text of ['harga 5 * 3 sen', '**tidak ditutup', 'satu * dua', 'a ** b', 'nama_fail_ini', 'a ** ** b', 'a__b__']) {
    assert.equal(toPlainText(text), text, text);
  }
});

test('headings, bullets and rules', () => {
  assert.equal(toPlainText('## Gambar Hadiah'), 'Gambar Hadiah');
  assert.deepEqual(parseLines('# Tajuk')[0].tokens, [bold('Tajuk')]);
  assert.equal(toPlainText('* satu\n- dua\n  + tiga'), '• satu\n• dua\n  • tiga');
  assert.equal(toPlainText('atas\n---\nbawah'), 'atas\n\nbawah');
  assert.equal(toPlainText('a\r\nb'), 'a\nb');
  assert.equal(toPlainText(null), '');
});

test('model text is never turned into HTML elements', () => {
  const target = fakeTarget();
  renderSafeMarkdown(target, '<img src=x onerror=alert(1)> **<script>alert(1)</script>**');
  const [first, strong] = target.children;
  assert.deepEqual(first, { nodeType: 3, text: '<img src=x onerror=alert(1)> ' });
  assert.equal(strong.tag, 'strong');
  assert.deepEqual(strong.children, [{ nodeType: 3, text: '<script>alert(1)</script>' }]);
  assert.equal(target.children.length, 2, 'old content is cleared');
});

test('rendering keeps line breaks and nests italic inside bold', () => {
  const target = fakeTarget();
  renderSafeMarkdown(target, '**a *b***\nc');
  const tags = target.children.map(node => node.tag || JSON.stringify(node.text));
  assert.deepEqual(tags, ['strong', 'strong', '"\\n"', '"c"']);
  assert.equal(target.children[1].children[0].tag, 'em');
});
