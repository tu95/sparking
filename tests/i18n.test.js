'use strict';
// Run offline with node --test tests/i18n.test.js. Load the scripts shipped by each page.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const read = name => fs.readFileSync(path.join(__dirname, '..', 'web', name), 'utf8');
const labels = { en: 'Language', zh: '语言', es: 'Idioma', ru: 'Язык' };

for (const page of ['index.html', 'monitor.html']) {
  const html = read(page);
  const scripts = [...html.matchAll(/<script\b[^>]*\bsrc="web\/(i18n[^"?]*\.js)(?:\?[^"]*)?"/g)];

  test(page + ' loads each dictionary and one synchronous bootstrap in the head', () => {
    assert.equal(scripts.at(-1)[1], 'i18n.js');
    assert.deepEqual(scripts.slice(0, -1).map(m => m[1]).sort(),
      Object.keys(labels).map(code => 'i18n-' + code + '.js').sort());
    for (const m of scripts) {
      assert.ok(m.index < html.indexOf('</head>'));
      assert.doesNotMatch(m[0], /\b(async|defer)\b/);
    }
    assert.equal(html.match(/id="lang"/g).length, 1);
  });

  function load(navigator, { stored = null, blocked = false, readOnly = false } = {}) {
    const document = new EventTarget();
    const select = new EventTarget();
    const storage = new Map([['sparking-lang', stored]]);
    let reloads = 0;
    select.getAttribute = () => 'static.language';
    select.setAttribute = (name, value) => { select[name] = value; };
    document.documentElement = { lang: 'en', style: { visibility: '' } };
    document.readyState = 'loading';
    document.getElementById = id => id === 'lang' ? select : null;
    document.querySelectorAll = selector => selector === '[data-i18n-aria-label]' ? [select] : [];
    const context = vm.createContext({
      document, navigator, location: { reload() { ++reloads; } },
      get localStorage() {
        if (blocked) throw new Error('Storage denied');
        return {
          getItem: key => storage.get(key),
          setItem(key, value) {
            if (readOnly) throw new Error('Quota exceeded');
            storage.set(key, value);
          }
        };
      }
    });
    context.window = context;
    for (const [, name] of scripts) vm.runInContext(read(name), context, { filename: name });
    const lang = context.BTI18N.lang;
    assert.equal(document.documentElement.lang, lang);
    assert.equal(document.documentElement.style.visibility, lang === 'en' ? '' : 'hidden');
    document.readyState = 'interactive';
    document.dispatchEvent(new Event('readystatechange'));
    assert.equal(document.documentElement.style.visibility, '');
    assert.equal(select.value, lang);
    assert.equal(select['aria-label'], labels[lang]);
    assert.equal(storage.get('sparking-lang'), stored, 'automatic selection never persists');
    return { lang, select, storage, get reloads() { return reloads; } };
  }

  test(page + ' follows browser preference order, then language, then English', () => {
    assert.equal(load({ languages: ['de', 'ZH-Hant-TW', 'es-MX'], language: 'en' }).lang, 'zh');
    assert.equal(load({ languages: ['es-MX', 'zh-CN'] }).lang, 'es');
    assert.equal(load({ languages: ['fr'], language: 'ru-RU' }).lang, 'ru');
    assert.equal(load({ language: 'zh-CN' }).lang, 'zh');
    assert.equal(load({ languages: ['en-GB', 'ru'] }).lang, 'en');
    assert.equal(load({ languages: ['ja-JP'], language: 'ko-KR' }).lang, 'en');
    assert.equal(load({}).lang, 'en');
  });

  test(page + ' only honors supported saved choices and preserves manual selection', () => {
    const browser = { languages: ['zh-CN'] };
    for (const stored of ['de', 'constructor', '__proto__']) assert.equal(load(browser, { stored }).lang, 'zh');
    const ui = load(browser);
    ui.select.value = 'ru';
    ui.select.dispatchEvent(new Event('change'));
    assert.equal(ui.reloads, 1);
    assert.equal(ui.storage.get('sparking-lang'), 'ru');
    assert.equal(load(browser, { stored: ui.storage.get('sparking-lang') }).lang, 'ru');
  });

  test(page + ' handles blocked storage and failed writes without reloading', () => {
    for (const options of [{ blocked: true }, { readOnly: true }]) {
      const ui = load({ languages: ['es-ES'] }, options);
      assert.equal(ui.lang, 'es');
      ui.select.value = 'zh';
      ui.select.dispatchEvent(new Event('change'));
      assert.equal(ui.reloads, 0);
      assert.equal(ui.select.value, 'es');
    }
  });
}
