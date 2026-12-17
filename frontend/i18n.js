/*
 * Bahasa Melayu / English switch for the page and the login page.
 *
 * The Malay text stays in the HTML as written. An element that can switch carries its English
 * in data-en (text), data-en-placeholder, data-en-title or data-en-alt; the first switch to English
 * keeps the Malay in data-ms-* so the page can switch back. Text built by the page script uses
 * I18n.L('Malay', 'English'). The choice is kept in localStorage ('qalam-lang'), so the login page
 * and the main page open in the same language.
 *
 * Loaded by index.html and login.html as /assets/i18n.js; the access gate serves this one file
 * before login (backend/access_gate.py, OPEN_ASSETS).
 */
(function (root) {
  'use strict';

  const KEY = 'qalam-lang';
  const ATTRS = [['data-en-placeholder', 'placeholder'], ['data-en-title', 'title'], ['data-en-alt', 'alt'],
                 ['data-en-aria-label', 'aria-label']];
  const listeners = [];
  let lang = 'ms';
  try { lang = localStorage.getItem(KEY) === 'en' ? 'en' : 'ms'; } catch (_) { /* private mode: Malay */ }

  function L(ms, en) { return lang === 'en' && en != null ? en : ms; }

  function apply(scope) {
    const area = scope || document;
    area.querySelectorAll('[data-en]').forEach(el => {
      if (el.dataset.ms == null) el.dataset.ms = el.textContent;
      el.textContent = lang === 'en' ? el.dataset.en : el.dataset.ms;
    });
    ATTRS.forEach(([source, target]) => {
      const keep = `data-ms-${target}`;
      area.querySelectorAll(`[${source}]`).forEach(el => {
        if (!el.hasAttribute(keep)) el.setAttribute(keep, el.getAttribute(target) || '');
        el.setAttribute(target, lang === 'en' ? el.getAttribute(source) : el.getAttribute(keep));
      });
    });
    area.querySelectorAll('[data-lang-choice]').forEach(button => {
      const active = button.dataset.langChoice === lang;
      button.setAttribute('aria-pressed', String(active));
      button.classList.toggle('is-on', active);
    });
    if (!scope) document.documentElement.lang = lang;
  }

  function set(next) {
    lang = next === 'en' ? 'en' : 'ms';
    try { localStorage.setItem(KEY, lang); } catch (_) {}
    apply();
    listeners.forEach(fn => { try { fn(lang); } catch (err) { console.error(err); } });
  }

  const api = {
    L, apply, set,
    get lang() { return lang; },
    onChange(fn) { listeners.push(fn); },
  };
  root.I18n = api;
})(window);
