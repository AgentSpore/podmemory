// Counters are optional. No material, URL, language, cookie or persistent ID.
(() => {
  const disabled = 'pm.stats.disabled';
  const stateKey = 'pm.stats.day';
  const actions = ['material', 'whisper_start', 'whisper_done', 'cards', 'reveal', 'anki', 'anki_saved'];
  const blocked = navigator.webdriver || navigator.doNotTrack === '1' ||
    Reflect.get(navigator, 'globalPrivacyControl') === true || location.hash === '#pm-test';

  /** @param {number} age */
  function cohortFor(age) {
    if (age === 0) return 'first';
    if (age === 1) return 'd1';
    if (age === 7) return 'd7';
    return 'other';
  }

  function dailyState() {
    const today = Math.floor(Date.now() / 86400000);
    const old = JSON.parse(localStorage.getItem(stateKey) || 'null');
    const first = Number.isInteger(old?.first) && old.first <= today ? old.first : today;
    const age = today - first;
    const cohort = cohortFor(age);
    const valid = old?.day === today && typeof old.id === 'string' &&
      /^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/.test(old.id);
    const id = valid ? old.id : crypto.randomUUID();
    if (!valid) {
      localStorage.setItem(stateKey, JSON.stringify({day: today, first, id}));
    }
    return {id, cohort};
  }

  /** @param {string} event */
  function count(event) {
    try {
      if (blocked || localStorage.getItem(disabled)) return;
      const {id, cohort} = dailyState();
      void fetch('/api/usage', {
        method: 'POST', credentials: 'omit', referrerPolicy: 'no-referrer',
        mode: 'same-origin', redirect: 'error', keepalive: true,
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({event, day_id: id, cohort}),
      }).catch(() => {});
    } catch { /* No storage or random UUID support: skip metrics. */ }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const box = /** @type {HTMLInputElement|null} */ (document.getElementById('usageOptOut'));
    if (!box) return;
    try {
      box.checked = blocked || Boolean(localStorage.getItem(disabled));
      box.disabled = blocked;
    } catch {
      box.checked = box.disabled = true;
      return;
    }
    if (blocked) return;
    box.addEventListener('change', () => {
      try {
        if (box.checked) {
          localStorage.setItem(disabled, '1');
          localStorage.removeItem(stateKey);
        } else {
          localStorage.removeItem(disabled);
          count('open');
        }
      } catch {
        box.checked = box.disabled = true;
        const label = document.getElementById('usageSessionOnly');
        if (label) label.hidden = false;
      }
    });
    for (const action of actions) {
      document.addEventListener('pm:' + action, () => { if (!box.checked) count(action); });
    }
    function visible() {
      if (!box?.checked && document.visibilityState === 'visible') count('open');
    }
    document.addEventListener('visibilitychange', visible);
    visible();
  });
})();
