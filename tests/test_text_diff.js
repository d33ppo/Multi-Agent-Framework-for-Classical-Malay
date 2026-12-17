// Run with: node --test tests/test_text_diff.js
// (tests/test_frontend_markdown.py runs it from pytest when Node is installed.)
'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');

const { diffWords, plainMarkdown } = require(path.join(__dirname, '..', 'frontend', 'text_diff.js'));

const join = (parts, keep) => parts.filter(p => keep.includes(p.type)).map(p => p.text).join('');

test('a changed word is one removal and one addition, the rest is kept', () => {
  const parts = diffWords('Ibu pada masa dahulu.', 'Ibu pada zaman dahulu.');
  assert.deepEqual(parts, [
    { type: 'same', text: 'Ibu pada ' },
    { type: 'del', text: 'masa' },
    { type: 'add', text: 'zaman' },
    { type: 'same', text: ' dahulu.' },
  ]);
});

test('both texts can be rebuilt from the parts, line breaks included', () => {
  const before = 'hikayat penerang hati\nkarangan oleh alang ahmad\n\nguru tulis melayu';
  const after = 'Hikayat Penerang Hati\nkarangan oleh Alang Ahmad\n\nguru tulis Melayu di Perak';
  const parts = diffWords(before, after);
  assert.equal(join(parts, ['same', 'add']), after);
  assert.equal(join(parts, ['same', 'del']), before);
});

test('an unchanged text has no marks and an empty correction removes everything', () => {
  assert.deepEqual(diffWords('sama sahaja', 'sama sahaja'), [{ type: 'same', text: 'sama sahaja' }]);
  assert.deepEqual(diffWords('dibuang semua', ''), [{ type: 'del', text: 'dibuang semua' }]);
  assert.deepEqual(diffWords('', 'baharu'), [{ type: 'add', text: 'baharu' }]);
});

test('a space between two changed words belongs to the change', () => {
  const parts = diffWords('satu dua tiga empat', 'satu DUA TIGA empat');
  assert.deepEqual(parts.map(p => p.type), ['same', 'del', 'add', 'same']);
  assert.equal(join(parts, ['add']), 'DUA TIGA');
});

test('a very long rewrite is shown as one replacement', () => {
  const words = n => Array.from({ length: n }, (_, i) => `w${i}`).join(' ');
  const before = `awal ${words(2500)} akhir`;
  const after = `awal ${words(2500).replace(/w/g, 'x')} akhir`;
  const parts = diffWords(before, after);
  assert.deepEqual(parts.map(p => p.type), ['same', 'del', 'add', 'same']);
  assert.equal(join(parts, ['same', 'add']), after);
});

test('Markdown marks are dropped before comparing', () => {
  assert.equal(plainMarkdown('## Tajuk\n**Gambar Kulit:** masa *dahulu*'), 'Tajuk\nGambar Kulit: masa dahulu');
  assert.equal(plainMarkdown('2 * 3 = 6'), '2 * 3 = 6');
});

test('the script parses without look-behind, which older iPhone Safari cannot read', () => {
  const fs = require('node:fs');
  const source = fs.readFileSync(path.join(__dirname, '..', 'frontend', 'text_diff.js'), 'utf8');
  assert.equal(/\(\?<[!=]/.test(source), false);
  assert.equal(plainMarkdown('masa *dahulu* kala, *x*'), 'masa dahulu kala, x');
});
