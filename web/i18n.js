/* Web UI language support.

   Each locale is a dictionary file (web/i18n-<code>.js) in the
   SPARKING_LOCALES shape. Every dictionary is loaded with a classic
   <script> tag before this file; all of them run before the deferred
   app/monitor scripts, so BTI18N is ready when they start. This file
   selects the locale and builds BTI18N from its dictionary.

   The locale is the one stored in localStorage under sparking-lang,
   defaulting to English ('en') until explicitly changed by the user.
   The <select id="lang"> in the page header stores the choice and
   reloads the page.

   Static labels opt in with data-i18n (text) or data-i18n-title /
   data-i18n-placeholder / data-i18n-aria-label (attributes). Dynamic
   strings go through BTI18N.t(key, params): one whole sentence per key
   with named {placeholders}, plain text only. Markup stays in the
   calling code, which passes the result through esc() before it goes
   into html; values are inserted into the sentence, so other languages
   can reorder words freely. */
'use strict';
(function () {
  var locales = window.SPARKING_LOCALES || {};
  var tags = { en: 'en-US', zh: 'zh-CN', es: 'es-ES', ru: 'ru-RU' };
  var stored = localStorage.getItem('sparking-lang');
  var hasOwn = Object.prototype.hasOwnProperty;
  var lang = (stored && hasOwn.call(locales, stored)) ? stored : (hasOwn.call(locales, 'en') ? 'en' : 'zh');
  var dict = locales[lang];

  window.BTI18N = {
    lang: lang,
    tag: tags[lang],
    t: function (key, params) {
      var s = (dict && dict.strings && dict.strings[key])
        || (locales.en && locales.en.strings && locales.en.strings[key])
        || key;
      if (params) s = s.replace(/\{(\w+)\}/g, function (m, k) { return params[k] != null ? params[k] : m; });
      return s;
    },
    stateLabel: function (state) {
      var label = dict.states && dict.states[state];
      if (label) return label;
      var base = state || 'idle';
      return base.charAt(0).toUpperCase() + base.slice(1);
    },
    num: function (v, digits) {
      return new Intl.NumberFormat(this.tag, { minimumFractionDigits: digits || 0, maximumFractionDigits: digits || 0 }).format(v);
    },
    date: function (ts, opts) { return new Date(ts).toLocaleDateString(this.tag, opts); }
  };

  function applyStatic() {
    document.querySelectorAll('[data-i18n]').forEach(function (el) {
      if (el.childNodes.length === 1 && el.firstChild.nodeType === 3) {
        el.textContent = window.BTI18N.t(el.getAttribute('data-i18n'));
      }
    });
    ['title', 'placeholder', 'aria-label'].forEach(function (attr) {
      document.querySelectorAll('[data-i18n-' + attr + ']').forEach(function (el) {
        el.setAttribute(attr, window.BTI18N.t(el.getAttribute('data-i18n-' + attr)));
      });
    });
    var select = document.getElementById('lang');
    if (select) {
      select.value = lang;
      select.addEventListener('change', function () {
        localStorage.setItem('sparking-lang', select.value);
        location.reload();
      });
    }
  }

  document.documentElement.lang = lang;
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', applyStatic);
  else applyStatic();
})();
