// The page in Finnish or English. The code holds the English text and asks for it with t('...');
// fi.js maps each English text to its Finnish one. A text fi.js lacks is shown in English, and
// its key is collected in window.i18nMissing (a check for whoever adds texts).
// The language is a setting of the app on this PC (settings.json "language", English by default):
// the server writes its own messages in it (app/lang.py). It is mirrored in this browser, so the
// page is in the right language before the settings have arrived.
import FI from '/static/fi.js';

export const LANGS = { en: 'English', fi: 'Suomi' };
let lang = 'en';
try { const l = localStorage.getItem('seg-ui:lang'); if (l in LANGS) lang = l; } catch (e) { /* storage blocked */ }
document.documentElement.lang = lang;
const missing = window.i18nMissing = new Set();

export const getLang = () => lang;
export function setLang(l) {
  lang = l in LANGS ? l : 'en';
  try { localStorage.setItem('seg-ui:lang', lang); } catch (e) { /* storage blocked */ }
}

// t('Added {n} projects.', { n: 3 }): the text in the page's language, with the values put in
export function t(en, vars) {
  let s = en;
  if (lang === 'fi') { if (en in FI) s = FI[en]; else missing.add(en); }
  return vars ? s.replace(/\{(\w+)\}/g, (m, k) => (k in vars ? vars[k] : m)) : s;
}

// one text for 1, another for the rest; {n} is the number
export const tn = (n, one, many, vars) => t(n === 1 ? one : many, { n: num(n), ...vars });

const locale = () => (lang === 'fi' ? 'fi-FI' : 'en-US');
export const num = x => x.toLocaleString(locale());  // 29 686 483 or 29,686,483
export const dec = (x, digits) => x.toLocaleString(locale(), { minimumFractionDigits: digits, maximumFractionDigits: digits, useGrouping: false });  // 80,3 or 80.3

// The texts written in index.html: data-t holds the English text of an element, data-t-title and
// data-t-label those of its tooltip and its name for screen readers.
export function translatePage(root = document) {
  for (const el of root.querySelectorAll('[data-t]')) el.textContent = t(el.dataset.t);
  for (const el of root.querySelectorAll('[data-t-title]')) el.title = t(el.dataset.tTitle);
  for (const el of root.querySelectorAll('[data-t-label]')) el.setAttribute('aria-label', t(el.dataset.tLabel));
  document.title = t('Splat segmentation');
}
