// Vin-Musicator bottom player.
// Runs in the parent (main Streamlit) window realm, so the <audio> element and
// handlers survive Streamlit reruns that destroy the components.html iframe.
// PLAYER_VERSION is substituted by app.py before injection.
(function() {
  const doc = document;
  const win = window;
  const ACCENT = '#f25b73';

  // ── Tear down any older player ────────────────────────────────────────────
  ['vm-bottom-bar', 'vm-player-style', 'vm-live-style'].forEach((id) => {
    const el = doc.getElementById(id);
    if (el) el.remove();
  });
  if (win.__vmPlayer && win.__vmPlayer.audio) {
    try { win.__vmPlayer.audio.pause(); win.__vmPlayer.audio.src = ''; } catch (e) {}
  }
  if (win.__vmClickHandler) doc.removeEventListener('click', win.__vmClickHandler, true);

  const ICON = {
    play: '<svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M8 5.14v13.72a1 1 0 0 0 1.52.85l10.6-6.86a1 1 0 0 0 0-1.7L9.52 4.29A1 1 0 0 0 8 5.14z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M7 4h3.5a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H7a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zm6.5 0H17a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1h-3.5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"/></svg>',
    prev: '<svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M6 5a1 1 0 0 1 2 0v5.2l9.48-6.1A1 1 0 0 1 19 5v14a1 1 0 0 1-1.52.85L8 13.8V19a1 1 0 0 1-2 0V5z"/></svg>',
    next: '<svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M18 5a1 1 0 0 0-2 0v5.2L6.52 4.1A1 1 0 0 0 5 5v14a1 1 0 0 0 1.52.85L16 13.8V19a1 1 0 0 0 2 0V5z"/></svg>',
    repeat: '<svg viewBox="0 0 24 24" width="17" height="17"><path fill="currentColor" d="M7 7h10v2.6a.5.5 0 0 0 .85.36l3.3-3.25a.5.5 0 0 0 0-.71l-3.3-3.25a.5.5 0 0 0-.85.36V5.5H6.5A2.5 2.5 0 0 0 4 8v4a1 1 0 0 0 2 0V8a1 1 0 0 1 1-1zm10 10H7v-2.6a.5.5 0 0 0-.85-.36l-3.3 3.25a.5.5 0 0 0 0 .71l3.3 3.25a.5.5 0 0 0 .85-.36V18.5h10.5A2.5 2.5 0 0 0 20 16v-4a1 1 0 0 0-2 0v4a1 1 0 0 1-1 1z"/></svg>',
    vol: '<svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M4 9.5v5a1 1 0 0 0 1 1h3l4.3 3.6a1 1 0 0 0 1.7-.77V5.67a1 1 0 0 0-1.7-.77L8 8.5H5a1 1 0 0 0-1 1zm12.5-2.3a1 1 0 0 1 1.4.2 7.5 7.5 0 0 1 0 9.2 1 1 0 1 1-1.6-1.2 5.5 5.5 0 0 0 0-6.8 1 1 0 0 1 .2-1.4z"/></svg>',
    mute: '<svg viewBox="0 0 24 24" width="18" height="18"><path fill="currentColor" d="M4 9.5v5a1 1 0 0 0 1 1h3l4.3 3.6a1 1 0 0 0 1.7-.77V5.67a1 1 0 0 0-1.7-.77L8 8.5H5a1 1 0 0 0-1 1zm12.3.2a1 1 0 0 1 1.4 0l1.3 1.3 1.3-1.3a1 1 0 1 1 1.4 1.4L20.4 12.4l1.3 1.3a1 1 0 0 1-1.4 1.4L19 13.8l-1.3 1.3a1 1 0 0 1-1.4-1.4l1.3-1.3-1.3-1.3a1 1 0 0 1 0-1.4z"/></svg>',
  };

  // ── Styles ────────────────────────────────────────────────────────────────
  const style = doc.createElement('style');
  style.id = 'vm-player-style';
  style.textContent = `
    #vm-bottom-bar {
      position: fixed; bottom: 0; left: 0; right: 0; height: 80px; z-index: 1000000;
      background: rgba(12, 12, 16, 0.92); backdrop-filter: blur(20px) saturate(1.4);
      -webkit-backdrop-filter: blur(20px) saturate(1.4);
      border-top: 1px solid rgba(255,255,255,0.07);
      display: grid; grid-template-columns: minmax(200px, 1fr) minmax(320px, 2fr) minmax(200px, 1fr);
      align-items: center; padding: 0 20px; gap: 24px; color: #f4f4f5;
      font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif;
    }
    #vm-bottom-bar.vm-empty #vm-bar-info, #vm-bottom-bar.vm-empty #vm-bar-center { opacity: 0.55; }
    #vm-bar-info { display: flex; align-items: center; gap: 12px; min-width: 0; cursor: pointer; }
    #vm-bar-cover {
      width: 52px; height: 52px; border-radius: 8px; flex: 0 0 auto;
      background: rgba(255,255,255,0.08); box-shadow: 0 4px 14px rgba(0,0,0,0.4);
      display: flex; align-items: center; justify-content: center;
      font-weight: 800; font-size: 20px; color: rgba(255,255,255,0.9);
    }
    #vm-bar-text { min-width: 0; }
    #vm-bar-title { font-weight: 600; font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    #vm-bar-sub { font-size: 12px; color: #8b8b96; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: 2px; }
    #vm-bar-info:hover #vm-bar-title { text-decoration: underline; text-underline-offset: 3px; }
    #vm-bar-center { display: flex; flex-direction: column; align-items: center; gap: 6px; }
    #vm-bar-controls { display: flex; align-items: center; gap: 18px; }
    .vm-btn {
      background: transparent; border: none; color: #a1a1aa; cursor: pointer; padding: 6px;
      border-radius: 999px; display: flex; align-items: center; justify-content: center; transition: color .15s, transform .1s;
    }
    .vm-btn:hover { color: #ffffff; }
    .vm-btn:active { transform: scale(0.92); }
    #vm-play-btn { background: #f4f4f5; color: #0b0b0f; width: 38px; height: 38px; }
    #vm-play-btn:hover { background: #ffffff; color: #0b0b0f; transform: scale(1.05); }
    #vm-auto.on { color: ${ACCENT}; }
    #vm-seek-row { width: 100%; display: flex; align-items: center; gap: 10px; font-size: 11px; color: #8b8b96; font-variant-numeric: tabular-nums; }
    #vm-seek-row span { min-width: 34px; }
    #vm-cur { text-align: right; }
    #vm-bottom-bar input[type=range] {
      -webkit-appearance: none; appearance: none; height: 4px; border-radius: 999px; cursor: pointer; outline: none;
      background: linear-gradient(to right, #f4f4f5 var(--p, 0%), rgba(255,255,255,0.15) var(--p, 0%));
    }
    #vm-bottom-bar input[type=range]:hover {
      background: linear-gradient(to right, ${ACCENT} var(--p, 0%), rgba(255,255,255,0.15) var(--p, 0%));
    }
    #vm-bottom-bar input[type=range]::-webkit-slider-thumb {
      -webkit-appearance: none; width: 12px; height: 12px; border-radius: 50%; background: #fff; opacity: 0; transition: opacity .15s;
    }
    #vm-bottom-bar input[type=range]:hover::-webkit-slider-thumb { opacity: 1; }
    #vm-seek { flex: 1; }
    #vm-bar-right { display: flex; align-items: center; gap: 8px; justify-content: flex-end; }
    #vm-vol { width: 96px; }
  `;
  doc.head.appendChild(style);

  const live = doc.createElement('style');
  live.id = 'vm-live-style';
  doc.head.appendChild(live);

  // ── Markup ────────────────────────────────────────────────────────────────
  const bar = doc.createElement('div');
  bar.id = 'vm-bottom-bar';
  bar.className = 'vm-empty';
  bar.innerHTML = `
    <div id="vm-bar-info" title="Open Now Playing">
      <div id="vm-bar-cover">♪</div>
      <div id="vm-bar-text">
        <div id="vm-bar-title">Nothing playing</div>
        <div id="vm-bar-sub">Pick a song to start listening</div>
      </div>
    </div>
    <div id="vm-bar-center">
      <div id="vm-bar-controls">
        <button class="vm-btn on" id="vm-auto" title="Auto-play next: on">${ICON.repeat}</button>
        <button class="vm-btn" id="vm-prev-btn" title="Previous">${ICON.prev}</button>
        <button class="vm-btn" id="vm-play-btn" title="Play">${ICON.play}</button>
        <button class="vm-btn" id="vm-next-btn" title="Next">${ICON.next}</button>
        <span style="width:29px"></span>
      </div>
      <div id="vm-seek-row">
        <span id="vm-cur">0:00</span>
        <input type="range" id="vm-seek" min="0" max="1000" value="0" step="1" />
        <span id="vm-dur">0:00</span>
      </div>
    </div>
    <div id="vm-bar-right">
      <button class="vm-btn" id="vm-mute" title="Mute">${ICON.vol}</button>
      <input type="range" id="vm-vol" min="0" max="1" step="0.01" value="0.9" title="Volume" />
    </div>
  `;
  doc.body.appendChild(bar);
  const $ = (id) => doc.getElementById(id);

  // ── State ─────────────────────────────────────────────────────────────────
  const audio = new Audio();
  audio.preload = 'metadata';
  audio.volume = 0.9;
  const state = { queue: [], order: [], currentId: null, lastNonce: 0, skipNonce: false, autoNext: true, seeking: false };

  const fmt = (s) => {
    if (!isFinite(s) || s < 0) return '0:00';
    const m = Math.floor(s / 60);
    const sec = Math.floor(s % 60);
    return m + ':' + (sec < 10 ? '0' : '') + sec;
  };
  const setFill = (el, frac) => el.style.setProperty('--p', (Math.max(0, Math.min(1, frac)) * 100) + '%');

  const setPlayIcon = () => {
    const playing = !audio.paused;
    $('vm-play-btn').innerHTML = playing ? ICON.pause : ICON.play;
    $('vm-play-btn').title = playing ? 'Pause' : 'Play';
    updateLive();
  };

  // Highlight the playing song's rows / tiles anywhere in the app.
  const updateLive = () => {
    const id = state.currentId;
    if (!id) { live.textContent = ''; return; }
    const playing = !audio.paused;
    live.textContent = `
      [class*="st-key-row-${id}-"] { background: rgba(242,91,115,0.09) !important; }
      [class*="st-key-row-${id}-"] .vm-title { color: #ff8396 !important; }
      [class*="st-key-vmplay-${id}-"] button { color: #fff !important; box-shadow: inset 0 0 0 100px rgba(0,0,0,0.38) !important; }
      ${playing ? `[class*="st-key-vmplay-${id}-"] button [data-testid="stIconMaterial"] { font-size: 0 !important; }
      [class*="st-key-vmplay-${id}-"] button [data-testid="stIconMaterial"]::after {
        content: "pause"; font-size: 26px; font-family: inherit;
      }` : ''}
    `;
  };

  const safePlay = () => {
    audio.play().catch((err) => {
      if (err && err.name === 'AbortError') return;
      $('vm-bar-sub').textContent = 'Press play to start (' + (err && err.name ? err.name : 'blocked') + ')';
    });
  };

  const findTrack = (id) => state.queue.find((t) => t.id === id);

  const showTrack = (track) => {
    bar.classList.remove('vm-empty');
    $('vm-bar-title').textContent = track.title;
    $('vm-bar-sub').textContent = track.style || 'Vin-Musicator';
    $('vm-dur').textContent = track.duration;
    const cover = $('vm-bar-cover');
    cover.style.background = track.cover || 'rgba(255,255,255,0.08)';
    cover.textContent = (track.title || '♪').trim().charAt(0).toUpperCase();
  };

  // Tell the app which song the bar moved to (Next / Previous / auto-next), so
  // Now Playing follows it. Uses a hidden text field; Enter commits it.
  const reportNowPlaying = (id) => {
    const input = doc.querySelector('input[aria-label="vm-np-sync"]');
    if (!input) return;
    const setter = Object.getOwnPropertyDescriptor(win.HTMLInputElement.prototype, 'value').set;
    setter.call(input, id + '|' + Date.now());
    input.dispatchEvent(new win.Event('input', { bubbles: true }));
    input.dispatchEvent(new win.KeyboardEvent('keydown', { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true }));
  };

  const playTrack = (id, autoPlay) => {
    const track = findTrack(id) || state.queue[0];
    if (!track) return;
    if (state.currentId !== track.id) {
      state.currentId = track.id;
      audio.src = track.url;
      $('vm-cur').textContent = '0:00';
      setFill($('vm-seek'), 0);
      $('vm-seek').value = 0;
      showTrack(track);
      updateLive();
      if (track.id !== state.appRequested) {
        state.appRequested = track.id;
        reportNowPlaying(track.id);
      }
    }
    if (autoPlay) safePlay();
  };

  const playOrder = () => {
    const known = state.order.filter((id) => findTrack(id));
    return known.length ? known : state.queue.map((t) => t.id);
  };

  const playStep = (delta) => {
    const ids = playOrder();
    if (!ids.length) return;
    const idx = ids.indexOf(state.currentId);
    const nextIdx = idx === -1 ? 0 : (idx + delta + ids.length) % ids.length;
    playTrack(ids[nextIdx], true);
  };

  // ── Row play tiles: handle synchronously inside the click gesture ─────────
  // Keys look like `vmplay-<songid>-<ctx>`; Streamlit adds class `st-key-<key>`.
  win.__vmClickHandler = (e) => {
    const el = e.target && e.target.closest ? e.target.closest('[class*="st-key-vmplay-"]') : null;
    if (!el) return;
    const m = el.className.match(/st-key-vmplay-([0-9a-f]+)-/);
    if (!m) return;
    const id = m[1];
    if (!findTrack(id)) return;
    state.skipNonce = true;  // the rerun this click triggers must not re-toggle playback
    state.appRequested = id;  // the app already knows about this one
    if (state.currentId === id && !audio.paused) {
      audio.pause();
    } else {
      playTrack(id, true);
    }
  };
  doc.addEventListener('click', win.__vmClickHandler, true);

  // ── Controls ──────────────────────────────────────────────────────────────
  $('vm-play-btn').onclick = () => {
    if (!state.currentId) {
      const ids = playOrder();
      if (ids.length) playTrack(ids[0], true);
    } else if (audio.paused) {
      safePlay();
    } else {
      audio.pause();
    }
  };
  $('vm-prev-btn').onclick = () => {
    if (audio.currentTime > 3) { audio.currentTime = 0; return; }
    playStep(-1);
  };
  $('vm-next-btn').onclick = () => playStep(1);
  $('vm-auto').onclick = () => {
    state.autoNext = !state.autoNext;
    $('vm-auto').classList.toggle('on', state.autoNext);
    $('vm-auto').title = 'Auto-play next: ' + (state.autoNext ? 'on' : 'off');
  };

  const volEl = $('vm-vol');
  setFill(volEl, audio.volume);
  volEl.oninput = () => {
    audio.volume = parseFloat(volEl.value);
    audio.muted = false;
    setFill(volEl, audio.volume);
    $('vm-mute').innerHTML = audio.volume === 0 ? ICON.mute : ICON.vol;
  };
  $('vm-mute').onclick = () => {
    audio.muted = !audio.muted;
    $('vm-mute').innerHTML = audio.muted ? ICON.mute : ICON.vol;
    setFill(volEl, audio.muted ? 0 : audio.volume);
  };

  const seekEl = $('vm-seek');
  seekEl.onpointerdown = () => { state.seeking = true; };
  seekEl.onpointerup = () => { state.seeking = false; };
  seekEl.oninput = () => {
    const frac = parseFloat(seekEl.value) / 1000;
    setFill(seekEl, frac);
    if (isFinite(audio.duration) && audio.duration > 0) {
      audio.currentTime = frac * audio.duration;
      $('vm-cur').textContent = fmt(audio.currentTime);
    }
  };

  $('vm-bar-info').onclick = () => {
    const btn = doc.querySelector('[class*="st-key-nav-"][class*="now-playing"] button');
    if (btn) btn.click();
  };

  // Space bar toggles playback when not typing in a field.
  win.__vmKeyHandler && doc.removeEventListener('keydown', win.__vmKeyHandler);
  win.__vmKeyHandler = (e) => {
    if (e.code !== 'Space') return;
    const t = e.target;
    const tag = t && t.tagName ? t.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select' || tag === 'button' || (t && t.isContentEditable)) return;
    if (!state.currentId) return;
    e.preventDefault();
    $('vm-play-btn').click();
  };
  doc.addEventListener('keydown', win.__vmKeyHandler);

  // Streamlit only saves a text field when it loses focus. Save the Create form
  // shortly after typing stops, and before the page is reloaded or closed.
  const FORM_FIELDS = ['Song title', 'Style of music', 'Lyrics'];
  const isFormField = (t) => t && (t.tagName === 'TEXTAREA' || t.tagName === 'INPUT') &&
    FORM_FIELDS.includes(t.getAttribute('aria-label'));
  const commitField = (t) => {
    if (doc.activeElement !== t) return;
    const a = t.selectionStart, b = t.selectionEnd;
    t.blur();
    t.focus({ preventScroll: true });
    try { t.setSelectionRange(a, b); } catch (err) { /* not a text field */ }
  };
  win.__vmInputHandler && doc.removeEventListener('input', win.__vmInputHandler, true);
  win.__vmInputHandler = (e) => {
    if (!isFormField(e.target)) return;
    clearTimeout(win.__vmCommitTimer);
    win.__vmCommitTimer = setTimeout(() => commitField(e.target), 1200);
  };
  doc.addEventListener('input', win.__vmInputHandler, true);
  win.__vmUnloadHandler && win.removeEventListener('pagehide', win.__vmUnloadHandler);
  win.__vmUnloadHandler = () => { if (isFormField(doc.activeElement)) doc.activeElement.blur(); };
  win.addEventListener('pagehide', win.__vmUnloadHandler);

  // Only one thing plays at a time: a page audio element (e.g. the draft/studio
  // comparison) pauses the bar, and the bar pauses any page audio.
  win.__vmMediaHandler && doc.removeEventListener('play', win.__vmMediaHandler, true);
  win.__vmMediaHandler = (e) => {
    const el = e.target;
    if (!el || !el.tagName || el.tagName.toLowerCase() !== 'audio') return;
    if (el !== audio && !audio.paused) audio.pause();
  };
  doc.addEventListener('play', win.__vmMediaHandler, true);
  audio.addEventListener('play', () => {
    doc.querySelectorAll('audio').forEach((other) => { if (!other.paused) other.pause(); });
  });

  audio.onplay = setPlayIcon;
  audio.onpause = setPlayIcon;
  audio.ontimeupdate = () => {
    if (state.seeking) return;
    $('vm-cur').textContent = fmt(audio.currentTime);
    if (isFinite(audio.duration) && audio.duration > 0) {
      $('vm-dur').textContent = fmt(audio.duration);
      seekEl.value = (audio.currentTime / audio.duration) * 1000;
      setFill(seekEl, audio.currentTime / audio.duration);
    }
  };
  audio.onended = () => {
    if (state.autoNext) playStep(1);
  };
  audio.onerror = () => {
    if (!audio.src || audio.src === win.location.href) return;
    const code = audio.error ? audio.error.code : '?';
    $('vm-bar-sub').textContent = 'Could not load audio (error ' + code + ')';
  };

  // ── Lyrics follow the song on Now Playing ────────────────────────────────
  // Lines rendered with data-s / data-e (seconds) light up while sung; the box
  // scrolls along unless the user scrolled it in the last few seconds.
  if (win.__vmLyricsTimer) clearInterval(win.__vmLyricsTimer);
  const lyr = { box: null, lines: [], on: null, userAt: 0 };
  const noteUserScroll = () => { lyr.userAt = Date.now(); };
  const syncLyrics = () => {
    let box = doc.querySelector('.vm-lyrics.vm-timed');
    if (box && !box.isConnected) box = null;
    if (box !== lyr.box) {
      lyr.box = box;
      lyr.on = null;
      lyr.lines = box ? Array.from(box.querySelectorAll('.vm-ly')).map((el) => (
        { el, s: parseFloat(el.dataset.s), e: parseFloat(el.dataset.e) })) : [];
      if (box) ['wheel', 'touchmove', 'pointerdown', 'keydown'].forEach(
        (ev) => box.addEventListener(ev, noteUserScroll, { passive: true }));
    }
    if (!box) return;
    const live = box.dataset.song === state.currentId && (!audio.paused || audio.currentTime > 0);
    box.classList.toggle('vm-live', live);
    const t = audio.currentTime;
    let on = null;
    if (live) {
      for (const line of lyr.lines) {
        if (line.s > t) break;
        if (t < line.e) on = line;
      }
    }
    if (on === lyr.on) return;
    if (lyr.on) lyr.on.el.classList.remove('vm-on');
    lyr.on = on;
    if (!on) return;
    on.el.classList.add('vm-on');
    if (Date.now() - lyr.userAt > 4000) {
      const top = on.el.offsetTop - box.clientHeight * 0.35;
      box.scrollTo({ top: Math.max(top, 0), behavior: 'smooth' });
    }
  };
  win.__vmLyricsTimer = setInterval(syncLyrics, 250);

  // ── Called by every Streamlit rerun with the latest library state ─────────
  const update = (data) => {
    state.queue = data.queue || [];
    state.appRequested = data.requestedId;
    state.order = data.order || [];
    // Track metadata (title/style) may have changed; refresh the bar.
    const cur = state.currentId && findTrack(state.currentId);
    if (cur) showTrack(cur);

    const isNew = data.playNonce && data.playNonce !== state.lastNonce;
    if (isNew) state.lastNonce = data.playNonce;
    if (isNew && state.skipNonce) {
      state.skipNonce = false;  // already handled in the click gesture
    } else if (isNew && data.requestedId) {
      const alreadyPlaying = state.currentId === data.requestedId && !audio.paused;
      if (!alreadyPlaying) playTrack(data.requestedId, true);
    } else if (!state.currentId && data.requestedId) {
      playTrack(data.requestedId, false);
    }
    updateLive();
  };

  win.__vmPlayer = { version: PLAYER_VERSION, audio, state, playTrack, update };
})();
