/* ROADNETRA AI · Global Dark-Mode Persistence + Cross-Platform Reset Sync */
(function () {
  var KEY = 'rn_theme';
  function getTheme() {
    try {
      var qp = new URLSearchParams(window.location.search).get('theme');
      if (qp === 'dark' || qp === 'light') {
        localStorage.setItem(KEY, qp);
        return qp;
      }
      var saved = localStorage.getItem(KEY);
      if (saved === 'dark' || saved === 'light') return saved;
    } catch (e) {}
    return document.documentElement.dataset.theme || 'light';
  }

  function applyTheme(t) {
    var mode = t === 'dark' ? 'dark' : 'light';
    document.documentElement.dataset.theme = mode;
    if (document.documentElement.classList) {
      document.documentElement.classList.toggle('dark', mode === 'dark');
    }
    try {
      document.querySelectorAll('iframe.rn-anim-frame').forEach(function (fr) {
        if (fr.contentDocument && fr.contentDocument.documentElement) {
          fr.contentDocument.documentElement.dataset.theme = mode;
        }
      });
    } catch (e) {}
  }

  applyTheme(getTheme());

  window.addEventListener('storage', function (e) {
    if (e.key === KEY && (e.newValue === 'dark' || e.newValue === 'light')) {
      applyTheme(e.newValue);
    }
  });

  window.toggleRnTheme = function () {
    var cur = document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem(KEY, next); } catch (e) {}
    applyTheme(next);
    return next;
  };

  function showGlobalToast(msg) {
    var el = document.getElementById('toast');
    if (el) {
      el.textContent = msg;
      el.classList.add('on');
      el.classList.add('show');
      clearTimeout(showGlobalToast._h);
      showGlobalToast._h = setTimeout(function () {
        el.classList.remove('on');
        el.classList.remove('show');
      }, 3000);
      return;
    }
    var n = document.getElementById('rnGlobalToast');
    if (!n) {
      n = document.createElement('div');
      n.id = 'rnGlobalToast';
      n.style.cssText = 'position:fixed;left:50%;bottom:24px;transform:translateX(-50%);background:#161616;color:#fff;padding:10px 18px;border-radius:999px;font-size:12.5px;font-weight:500;z-index:9999;box-shadow:0 16px 36px rgba(0,0,0,0.28);font-family:-apple-system,BlinkMacSystemFont,"SF Pro Text",sans-serif;transition:opacity .25s';
      document.body.appendChild(n);
    }
    n.textContent = msg;
    n.style.opacity = '1';
    clearTimeout(showGlobalToast._h);
    showGlobalToast._h = setTimeout(function () { n.style.opacity = '0'; }, 3000);
  }

  window.resetAllIncidents = async function (btn) {
    if (btn) btn.disabled = true;
    try {
      var res = await fetch('/api/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ seed_demo: false })
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      showGlobalToast('Cleared all hazard & accident data across web & mobile');
      window.dispatchEvent(new CustomEvent('rn:data-reset'));
      if (typeof window.load === 'function') window.load();
      if (typeof window.loadHazards === 'function') window.loadHazards(false);
      if (typeof window.fetchIncidents === 'function') window.fetchIncidents();
      if (typeof window.refresh === 'function') window.refresh();
      if (typeof window.triggerManualSync === 'function') window.triggerManualSync();
      if (typeof window.health === 'function') window.health();
      var stat = document.getElementById('liveStat');
      if (stat) stat.textContent = 'Live Sync · 0 active incident(s) across 4 portals.';
    } catch (e) {
      showGlobalToast('Could not reset server data');
    } finally {
      if (btn) btn.disabled = false;
    }
  };
})();
