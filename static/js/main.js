// static/js/main.js (updated)
(function () {
  const API = {
    start: '/api/start',
    stop: '/api/stop',
    setTracker: '/api/set_tracker',
    status: '/api/status',
    videoFeed: '/video_feed'
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  function showToast(msg, type = 'info', timeout = 3000) {
    const t = document.createElement('div');
    t.className = `toast align-items-center text-bg-${type} border-0 show`;
    t.setAttribute('role', 'alert');
    t.innerHTML = `<div class="d-flex"><div class="toast-body">${msg}</div><button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button></div>`;
    document.body.appendChild(t);
    setTimeout(() => {
      t.classList.remove('show');
      t.addEventListener('transitionend', () => t.remove(), { once: true });
    }, timeout);
  }

  async function apiPost(path, body = null) {
    const opts = { method: 'POST', headers: {} };
    if (body) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
    const res = await fetch(path, opts);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json().catch(() => ({}));
  }

  async function apiGet(path) {
    const res = await fetch(path);
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return res.json();
  }

  async function startCamera() {
    try {
      await apiPost(API.start);
      mountVideoStream();
      showToast('Camera started', 'success');
      await updateStatus();
    } catch (err) {
      console.error('startCamera error', err);
      showToast('Failed to start camera: ' + err.message, 'danger');
    }
  }

  async function stopCamera() {
    try {
      await apiPost(API.stop);
      unmountVideoStream();
      showToast('Camera stopped', 'warning');
      await updateStatus();
    } catch (err) {
      console.error('stopCamera error', err);
      showToast('Failed to stop camera: ' + err.message, 'danger');
    }
  }

  async function setTracker(type) {
    try {
      const body = { tracker: type };
      const res = await apiPost(API.setTracker, body);
      showToast(`Tracker set to ${res.tracker}`, 'success');
      await updateStatus();
    } catch (err) {
      console.error('setTracker error', err);
      showToast('Failed to set tracker: ' + err.message, 'danger');
    }
  }

  function mountVideoStream() {
    const img = $('#videoStream');
    if (!img) return;
    img.src = API.videoFeed;
    img.style.background = '#000';
  }

  function unmountVideoStream() {
    const img = $('#videoStream');
    if (!img) return;
    img.removeAttribute('src');
    img.style.background = 'linear-gradient(90deg,#0b1020,#071028)';
  }

  let statusInterval = null;
  async function updateStatus() {
    try {
      const data = await apiGet(API.status);
      const startBtn = $('#btnStart');
      const stopBtn = $('#btnStop');
      const trackerSelect = $('#trackerSelect');
      const statusBadge = $('#statusBadge');

      if (trackerSelect) trackerSelect.value = data.tracker_type || 'CSRT';
      if (startBtn && stopBtn) {
        if (data.camera_running) {
          startBtn.disabled = true;
          stopBtn.disabled = false;
        } else {
          startBtn.disabled = false;
          stopBtn.disabled = true;
        }
      }
      if (statusBadge) {
        statusBadge.textContent = data.camera_running ? 'Camera: On' : 'Camera: Off';
        statusBadge.className = data.camera_running ? 'badge bg-success' : 'badge bg-secondary';
      }
    } catch (err) {
      console.debug('status poll error', err.message || err);
    }
  }

  function initDashboardControls() {
    const startBtn = $('#btnStart');
    const stopBtn = $('#btnStop');
    const trackerSelect = $('#trackerSelect');

    if (startBtn) startBtn.addEventListener('click', (e) => { startCamera(); });
    if (stopBtn) stopBtn.addEventListener('click', (e) => { stopCamera(); });
    if (trackerSelect) {
      trackerSelect.addEventListener('change', (e) => {
        const val = trackerSelect.value;
        setTracker(val);
      });
    }

    mountVideoStream();
    if (!statusInterval) {
      updateStatus();
      statusInterval = setInterval(updateStatus, 2500);
    }
  }

  function revealFallback() {
    if ('IntersectionObserver' in window) return;
    $$('.reveal').forEach((el, i) => {
      el.style.opacity = 0;
      el.style.transform = 'translateY(10px)';
      setTimeout(() => {
        el.style.transition = 'opacity .6s ease, transform .6s ease';
        el.style.opacity = 1;
        el.style.transform = 'none';
      }, 120 * i);
    });
  }

  document.addEventListener('DOMContentLoaded', () => {
    initDashboardControls();
    revealFallback();
    document.addEventListener('keydown', (ev) => {
      if (ev.code === 'Space' && (ev.metaKey || ev.ctrlKey)) {
        ev.preventDefault();
        (async () => {
          try {
            const status = await apiGet(API.status);
            if (status.camera_running) await stopCamera();
            else await startCamera();
          } catch (err) { console.warn(err); }
        })();
      }
    });
  });

  // expose for console debugging
  window.ObjectFollower = { startCamera, stopCamera, setTracker, updateStatus };
})();
