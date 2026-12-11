/* Sim Jam DJ — Linear-Style Tactile SVG Hardware Controls + Vivid RGB Rekordbox Waveforms */

const CC14_MAP = {
  "channel_fader:A": [0xB0, 0x13, 0x33],
  "channel_fader:B": [0xB1, 0x13, 0x33],
  "eq_low:A": [0xB0, 0x0F, 0x2F],
  "eq_low:B": [0xB1, 0x0F, 0x2F],
  "eq_mid:A": [0xB0, 0x0B, 0x2B],
  "eq_mid:B": [0xB1, 0x0B, 0x2B],
  "eq_high:A": [0xB0, 0x07, 0x27],
  "eq_high:B": [0xB1, 0x07, 0x27],
  "trim:A": [0xB0, 0x04, 0x24],
  "trim:B": [0xB1, 0x04, 0x24],
  "crossfader:": [0xB6, 0x1F, 0x3F],
};

// Quiet grayscale tones for library FORM bar (non-waveform UI chrome stays quiet monochrome)
const QUIET_SECTION_TONES = {
  intro: "#2f2f37",
  body: "#545460",
  break: "#202026",
  outro: "#3b3b44",
};

// Zoom presets in beats (default index 1 = 4 beats = 1 measure)
const ZOOM_BEATS_PRESETS = [2, 4, 8, 16, 32];
let zoomPresetIndex = 1;
let wfColorMode = "3band"; // Original Rekordbox 3Band: Cobalt Blue (LOW), Warm Amber (MID), Ice White (HIGH)

let latestState = null;
let manualMode = true;
let ws = null;
let activeDragKey = null;

// Current raw 14-bit control cache for smooth SVG hardware drag interactions
const localControlRaw = {
  "trim:A": 8192, "eq_high:A": 8192, "eq_mid:A": 8192, "eq_low:A": 8192, "channel_fader:A": 16383,
  "trim:B": 8192, "eq_high:B": 8192, "eq_mid:B": 8192, "eq_low:B": 8192, "channel_fader:B": 0,
  "crossfader:": 8192,
};

const waveformCache = new Map();
const waveformInFlight = new Set();
const decksToPaint = new Set();
let deckFrame = null;

const deckClockAnchor = {
  A: { trackId: null, playheadSec: 0, perfMs: performance.now(), playing: false, rate: 1.0, duration: 0 },
  B: { trackId: null, playheadSec: 0, perfMs: performance.now(), playing: false, rate: 1.0, duration: 0 },
};

/* =====================================================================
   Linear-Style Tactile SVG Builders (Rotary Pots, Faders, Jog Wheels)
   ===================================================================== */

const SVG_NS = "http://www.w3.org/2000/svg";

function polar(cx, cy, r, deg) {
  const rad = ((deg - 90) * Math.PI) / 180;
  return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
}

function arcPath(cx, cy, r, a0, a1) {
  const [x0, y0] = polar(cx, cy, r, a0);
  const [x1, y1] = polar(cx, cy, r, a1);
  const large = Math.abs(a1 - a0) > 180 ? 1 : 0;
  const sweep = a1 >= a0 ? 1 : 0;
  return `M ${x0.toFixed(2)} ${y0.toFixed(2)} A ${r} ${r} 0 ${large} ${sweep} ${x1.toFixed(2)} ${y1.toFixed(2)}`;
}

function buildRotaryPotSvg(container) {
  const uid = container.id;
  // 11 subtle scale ticks from -135 deg to +135 deg
  let ticks = "";
  for (let i = 0; i <= 10; i++) {
    const ang = -135 + i * 27;
    const isCenter = i === 5;
    const r0 = isCenter ? 16.5 : 17.2;
    const r1 = 19.2;
    const [x0, y0] = polar(20, 20, r0, ang);
    const [x1, y1] = polar(20, 20, r1, ang);
    ticks += `<line x1="${x0.toFixed(2)}" y1="${y0.toFixed(2)}" x2="${x1.toFixed(2)}" y2="${y1.toFixed(2)}" stroke="rgba(255,255,255,${isCenter ? 0.38 : 0.14})" stroke-width="${isCenter ? 1.2 : 0.9}" stroke-linecap="round"/>`;
  }

  container.innerHTML = `
    <svg viewBox="0 0 40 40">
      <defs>
        <linearGradient id="${uid}_rim" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(255,255,255,0.28)"/>
          <stop offset="45%" stop-color="rgba(255,255,255,0.08)"/>
          <stop offset="100%" stop-color="rgba(255,255,255,0.02)"/>
        </linearGradient>
        <linearGradient id="${uid}_cap" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#222229"/>
          <stop offset="100%" stop-color="#0d0d11"/>
        </linearGradient>
        <filter id="${uid}_sh" x="-25%" y="-20%" width="150%" height="160%">
          <feDropShadow dx="0" dy="2" stdDeviation="1.8" flood-color="#000000" flood-opacity="0.9"/>
        </filter>
      </defs>
      ${ticks}
      <path d="${arcPath(20, 20, 15.2, -135, 135)}" fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="1.6" stroke-linecap="round"/>
      <path class="pot-arc" d="" fill="none" stroke="rgba(186,186,198,0.62)" stroke-width="1.6" stroke-linecap="round"/>
      <g filter="url(#${uid}_sh)">
        <circle cx="20" cy="20" r="12.4" fill="url(#${uid}_cap)" stroke="url(#${uid}_rim)" stroke-width="1"/>
        <circle cx="20" cy="20" r="9.6" fill="#101014" stroke="rgba(255,255,255,0.05)" stroke-width="0.7"/>
      </g>
      <g class="pot-rotor" transform="rotate(0 20 20)">
        <line x1="20" y1="10.2" x2="20" y2="15.5" stroke="#c8c8d4" stroke-width="1.7" stroke-linecap="round"/>
      </g>
    </svg>
  `;
}

function updateRotaryPotSvg(containerId, raw14) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const norm = Math.max(0, Math.min(1, raw14 / 16383));
  const deg = -135 + norm * 270;
  const rotor = el.querySelector(".pot-rotor");
  if (rotor) rotor.setAttribute("transform", `rotate(${deg.toFixed(2)} 20 20)`);
  const arc = el.querySelector(".pot-arc");
  if (arc) {
    // Draw quiet center-referenced arc from 12 o'clock (0 deg) to current angle
    if (Math.abs(deg) < 2) {
      arc.setAttribute("d", "");
    } else {
      arc.setAttribute("d", arcPath(20, 20, 15.2, Math.min(0, deg), Math.max(0, deg)));
    }
  }
}

function buildVerticalFaderSvg(container) {
  const uid = container.id;
  let ticks = "";
  for (let i = 0; i <= 10; i++) {
    const y = 10 + i * 7.8;
    const major = i === 0 || i === 5 || i === 10;
    const xLen = major ? 7 : 4.5;
    ticks += `<line x1="${12 - xLen}" y1="${y.toFixed(1)}" x2="12" y2="${y.toFixed(1)}" stroke="rgba(255,255,255,${major ? 0.25 : 0.11})" stroke-width="${major ? 1 : 0.7}"/>`;
    ticks += `<line x1="28" y1="${y.toFixed(1)}" x2="${28 + xLen}" y2="${y.toFixed(1)}" stroke="rgba(255,255,255,${major ? 0.25 : 0.11})" stroke-width="${major ? 1 : 0.7}"/>`;
  }

  container.innerHTML = `
    <svg viewBox="0 0 40 98">
      <defs>
        <linearGradient id="${uid}_cap" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#2b2b34"/>
          <stop offset="48%" stop-color="#18181e"/>
          <stop offset="52%" stop-color="#121217"/>
          <stop offset="100%" stop-color="#222229"/>
        </linearGradient>
        <linearGradient id="${uid}_rim" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(255,255,255,0.32)"/>
          <stop offset="100%" stop-color="rgba(255,255,255,0.05)"/>
        </linearGradient>
        <filter id="${uid}_sh" x="-30%" y="-30%" width="160%" height="180%">
          <feDropShadow dx="0" dy="2.5" stdDeviation="2" flood-color="#000000" flood-opacity="0.95"/>
        </filter>
      </defs>
      ${ticks}
      <rect x="18.2" y="8" width="3.6" height="82" rx="1.8" fill="#030305" stroke="rgba(255,255,255,0.08)" stroke-width="0.7"/>
      <g class="vfader-cap" transform="translate(0 0)" filter="url(#${uid}_sh)">
        <rect x="7" y="-7.5" width="26" height="15" rx="3" fill="url(#${uid}_cap)" stroke="url(#${uid}_rim)" stroke-width="0.9"/>
        <line x1="10" y1="0" x2="30" y2="0" stroke="#c8c8d4" stroke-width="1.3" stroke-linecap="round"/>
      </g>
    </svg>
  `;
}

function updateVerticalFaderSvg(containerId, raw14) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const norm = Math.max(0, Math.min(1, raw14 / 16383));
  // Top = 12 (16383), Bottom = 86 (0)
  const y = 86 - norm * 74;
  const cap = el.querySelector(".vfader-cap");
  if (cap) cap.setAttribute("transform", `translate(0 ${y.toFixed(2)})`);
}

function buildHorizontalCrossfaderSvg(container) {
  const uid = container.id;
  let ticks = "";
  for (let i = 0; i <= 10; i++) {
    const x = 14 + i * 27.2;
    const major = i === 0 || i === 5 || i === 10;
    ticks += `<line x1="${x.toFixed(1)}" y1="${major ? 1 : 3}" x2="${x.toFixed(1)}" y2="7" stroke="rgba(255,255,255,${major ? 0.3 : 0.11})" stroke-width="${major ? 1.1 : 0.7}"/>`;
    ticks += `<line x1="${x.toFixed(1)}" y1="15" x2="${x.toFixed(1)}" y2="${major ? 21 : 19}" stroke="rgba(255,255,255,${major ? 0.3 : 0.11})" stroke-width="${major ? 1.1 : 0.7}"/>`;
  }

  container.innerHTML = `
    <svg viewBox="0 0 300 22" preserveAspectRatio="none">
      <defs>
        <linearGradient id="${uid}_cap" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stop-color="#272730"/>
          <stop offset="48%" stop-color="#17171d"/>
          <stop offset="52%" stop-color="#121217"/>
          <stop offset="100%" stop-color="#24242c"/>
        </linearGradient>
        <linearGradient id="${uid}_rim" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(255,255,255,0.34)"/>
          <stop offset="100%" stop-color="rgba(255,255,255,0.06)"/>
        </linearGradient>
      </defs>
      ${ticks}
      <rect x="10" y="9.2" width="280" height="3.6" rx="1.8" fill="#030305" stroke="rgba(255,255,255,0.08)" stroke-width="0.7"/>
      <g class="hfader-cap" transform="translate(150 0)">
        <rect x="-8" y="2" width="16" height="18" rx="3" fill="url(#${uid}_cap)" stroke="url(#${uid}_rim)" stroke-width="0.9"/>
        <line x1="0" y1="4.5" x2="0" y2="17.5" stroke="#c8c8d4" stroke-width="1.3" stroke-linecap="round"/>
      </g>
    </svg>
  `;
}

function updateHorizontalCrossfaderSvg(containerId, raw14) {
  const el = document.getElementById(containerId);
  if (!el) return;
  const norm = Math.max(0, Math.min(1, raw14 / 16383));
  const x = 16 + norm * 268;
  const cap = el.querySelector(".hfader-cap");
  if (cap) cap.setAttribute("transform", `translate(${x.toFixed(2)} 0)`);
}

function buildJogWheelSvg(container, deckNum) {
  const uid = container.id;
  // Subtle machined outer knurl notches (36 ticks)
  let knurls = "";
  for (let i = 0; i < 36; i++) {
    const a = i * 10;
    const [x0, y0] = polar(74, 74, 65.5, a);
    const [x1, y1] = polar(74, 74, 69.5, a);
    knurls += `<line x1="${x0.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="rgba(255,255,255,${i % 3 === 0 ? 0.16 : 0.06})" stroke-width="1"/>`;
  }

  container.innerHTML = `
    <svg viewBox="0 0 148 148">
      <defs>
        <linearGradient id="${uid}_outerRim" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(255,255,255,0.22)"/>
          <stop offset="40%" stop-color="rgba(255,255,255,0.07)"/>
          <stop offset="100%" stop-color="rgba(255,255,255,0.02)"/>
        </linearGradient>
        <linearGradient id="${uid}_platter" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#191920"/>
          <stop offset="55%" stop-color="#0d0d11"/>
          <stop offset="100%" stop-color="#08080b"/>
        </linearGradient>
        <radialGradient id="${uid}_lcd" cx="50%" cy="35%" r="65%">
          <stop offset="0%" stop-color="#141419"/>
          <stop offset="100%" stop-color="#050507"/>
        </radialGradient>
        <filter id="${uid}_sh" x="-15%" y="-15%" width="130%" height="140%">
          <feDropShadow dx="0" dy="6" stdDeviation="4.5" flood-color="#000000" flood-opacity="0.95"/>
        </filter>
      </defs>

      <!-- Outer recessed housing -->
      <g filter="url(#${uid}_sh)">
        <circle cx="74" cy="74" r="71" fill="#070709" stroke="url(#${uid}_outerRim)" stroke-width="1.2"/>
        ${knurls}
        <!-- Touch-capacitive brushed top platter -->
        <circle cx="74" cy="74" r="61" fill="url(#${uid}_platter)" stroke="url(#${uid}_outerRim)" stroke-width="1"/>
        <circle cx="74" cy="74" r="53" fill="none" stroke="rgba(255,255,255,0.04)" stroke-width="0.8"/>
        <circle cx="74" cy="74" r="45" fill="none" stroke="rgba(255,255,255,0.04)" stroke-width="0.8"/>
      </g>

      <!-- Spinning vinyl position marker -->
      <g class="jog-rotor" transform="rotate(0 74 74)">
        <line x1="74" y1="16" x2="74" y2="30" stroke="rgba(216,216,226,0.78)" stroke-width="2.2" stroke-linecap="round"/>
        <circle cx="74" cy="19" r="1.4" fill="#d4d4dc"/>
        <line x1="74" y1="118" x2="74" y2="124" stroke="rgba(255,255,255,0.16)" stroke-width="1.2" stroke-linecap="round"/>
      </g>

      <!-- Center Jog LCD Ring -->
      <circle cx="74" cy="74" r="33" fill="url(#${uid}_lcd)" stroke="rgba(255,255,255,0.12)" stroke-width="1"/>
      <circle cx="74" cy="74" r="29.5" fill="none" stroke="rgba(255,255,255,0.06)" stroke-width="2"/>
      <path class="jog-phase-arc" d="" fill="none" stroke="rgba(180,180,192,0.55)" stroke-width="2" stroke-linecap="round"/>

      <text x="74" y="65" text-anchor="middle" fill="#6e6e78" font-family="ui-monospace, Menlo, monospace" font-size="8.5" font-weight="700">DECK ${deckNum}</text>
      <text class="jog-bpm" x="74" y="79" text-anchor="middle" fill="#c8c8cf" font-family="ui-monospace, Menlo, monospace" font-size="13" font-weight="700">--.-</text>
      <text class="jog-sub" x="74" y="91" text-anchor="middle" fill="#6e6e78" font-family="ui-monospace, Menlo, monospace" font-size="8">PAUSED</text>
    </svg>
  `;
}

function updateJogWheelFrame(deckId) {
  const wrap = document.getElementById(`jogWrap${deckId}`);
  if (!wrap || !latestState) return;
  const deck = latestState.decks[deckId];
  const playheadSec = getInterpolatedPlayhead(deckId);
  // 33.33 RPM = 1.8 sec per revolution = 200 deg/sec
  const deg = (playheadSec * 200.0) % 360;
  const rotor = wrap.querySelector(".jog-rotor");
  if (rotor) rotor.setAttribute("transform", `rotate(${deg.toFixed(1)} 74 74)`);

  const arc = wrap.querySelector(".jog-phase-arc");
  if (arc && deck && deck.loaded_track_id) {
    const nativeBpm = deck.native_bpm || 120.0;
    const beatDur = 60.0 / nativeBpm;
    const beatTotal = (playheadSec - (deck.first_downbeat_sec || 0)) / beatDur;
    const phase = ((beatTotal % 1) + 1) % 1;
    const sweepDeg = Math.max(2, phase * 359.5);
    arc.setAttribute("d", arcPath(74, 74, 29.5, 0, sweepDeg));
  } else if (arc) {
    arc.setAttribute("d", "");
  }
}

/* =====================================================================
   Camelot Key & Data Helpers
   ===================================================================== */

function parseCamelotCode(code) {
  if (!code) return null;
  const m = String(code).trim().toUpperCase().match(/^(\d{1,2})([AB])$/);
  if (!m) return null;
  const num = parseInt(m[1], 10);
  if (num < 1 || num > 12) return null;
  return { num, letter: m[2], code: `${num}${m[2]}` };
}

function camelotRelation(refCode, candCode) {
  const a = parseCamelotCode(refCode);
  const b = parseCamelotCode(candCode);
  if (!a || !b) return null;
  if (a.num === b.num && a.letter === b.letter) return { kind: "same", symbol: "=", title: "Exact Key Match" };
  if (a.num === b.num && a.letter !== b.letter) return { kind: "rel", symbol: "↔", title: "Relative Major/Minor" };
  if (a.letter === b.letter) {
    const up = (a.num % 12) + 1;
    const dn = ((a.num + 10) % 12) + 1;
    if (b.num === up) return { kind: "step", symbol: "↑", title: "+1 Camelot" };
    if (b.num === dn) return { kind: "step", symbol: "↓", title: "-1 Camelot" };
  }
  return null;
}

function camelotNeighborsLabel(refCode) {
  const a = parseCamelotCode(refCode);
  if (!a) return "";
  const dn = ((a.num + 10) % 12) + 1;
  const up = (a.num % 12) + 1;
  const other = a.letter === "A" ? "B" : "A";
  return `${dn}${a.letter} · ${a.num}${a.letter} · ${a.num}${other} · ${up}${a.letter}`;
}

function styleCamelotPill(el, camelotCode, musicalKey = "") {
  const p = parseCamelotCode(camelotCode);
  if (!p) { el.style.display = "none"; return; }
  el.style.display = "inline-flex";
  el.textContent = musicalKey ? `${p.code} ${musicalKey}` : p.code;
}

function camelotPillHtml(camelotCode, musicalKey = "") {
  const p = parseCamelotCode(camelotCode);
  if (!p) return `<span class="mono muted">—</span>`;
  const mk = musicalKey ? `<span style="opacity:.62;font-weight:500;">${musicalKey}</span>` : "";
  return `<span class="cam-pill">${p.code}${mk ? " " + mk : ""}</span>`;
}

function decodeB64Uint8(b64) {
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

async function ensureWaveformLoaded(trackId) {
  if (!trackId || waveformCache.has(trackId) || waveformInFlight.has(trackId)) return;
  waveformInFlight.add(trackId);
  try {
    const res = await fetch(`/library/${encodeURIComponent(trackId)}/waveform`);
    if (!res.ok) return;
    const raw = await res.json();
    waveformCache.set(trackId, {
      trackId: raw.track_id,
      durationSec: raw.duration_sec,
      detailFps: raw.detail_fps,
      detailLen: raw.detail_len,
      detailLow: decodeB64Uint8(raw.detail_low_b64),
      detailMid: decodeB64Uint8(raw.detail_mid_b64),
      detailHigh: decodeB64Uint8(raw.detail_high_b64),
      overviewLen: raw.overview_len,
      overviewLow: decodeB64Uint8(raw.overview_low_b64),
      overviewMid: decodeB64Uint8(raw.overview_mid_b64),
      overviewHigh: decodeB64Uint8(raw.overview_high_b64),
      phrases: raw.phrases || [],
      sections: raw.sections || [],
    });
    for (const id of ["A", "B"]) {
      if (latestState?.decks[id].loaded_track_id === trackId) requestDeckPaint(id);
    }
  } catch (e) {
    console.error("waveform fetch error", e);
  } finally {
    waveformInFlight.delete(trackId);
  }
}

function encodeCC14(ctrl, deck, raw14) {
  const [st, msbCc, lsbCc] = CC14_MAP[`${ctrl}:${deck || ""}`];
  const v = Math.max(0, Math.min(16383, Math.round(raw14)));
  return [[st, msbCc, (v >> 7) & 0x7F], [st, lsbCc, v & 0x7F]];
}

let lastManualSendMs = 0;
async function sendManualMidi(messages, throttle = false) {
  if (!manualMode || (latestState && latestState.judged_mode)) return;
  if (throttle) {
    const now = performance.now();
    if (now - lastManualSendMs < 18) return;
    lastManualSendMs = now;
  }
  try {
    const res = await fetch("/manual-midi", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      appendEventLog(`manual-midi rejected (${res.status}): ${err.detail || ""}`, true);
    }
  } catch (e) {
    console.error("manual-midi error", e);
  }
}

function dbToPercent(dbfs) {
  if (dbfs == null || dbfs <= -60) return 0;
  return Math.max(0, Math.min(100, ((dbfs + 60) / 60) * 100));
}

function fmtDb(dbfs) {
  if (dbfs == null || dbfs <= -110) return "-inf";
  return `${dbfs.toFixed(1)}`;
}

function fmtTime(sec) {
  const s = Math.max(0, sec || 0);
  const mins = Math.floor(s / 60);
  const rem = s - mins * 60;
  return `${String(mins).padStart(2, "0")}:${rem < 10 ? "0" : ""}${rem.toFixed(1)}`;
}

function fmtDurShort(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}

function appendEventLog(text, isWarn = false) {
  const log = document.getElementById("eventLog");
  const row = document.createElement("div");
  row.className = "event-row";
  row.innerHTML = isWarn ? `<span class="ev-warn">${text}</span>` : text;
  log.prepend(row);
  while (log.children.length > 100) log.removeChild(log.lastChild);
}

function getInterpolatedPlayhead(deckId) {
  const a = deckClockAnchor[deckId];
  if (!a || !a.duration) return 0;
  if (!a.playing) return a.playheadSec;
  return (a.playheadSec + ((performance.now() - a.perfMs) / 1000.0) * a.rate) % a.duration;
}

function updateClockAnchors(decks) {
  const now = performance.now();
  for (const id of ["A", "B"]) {
    const d = decks[id];
    if (!d) continue;
    deckClockAnchor[id] = {
      trackId: d.loaded_track_id,
      playheadSec: d.playhead_sec || 0,
      perfMs: now,
      playing: latestState.audio.enabled && d.playing,
      rate: d.playback_rate || 1.0,
      duration: d.duration_sec || 0,
    };
    if (d.loaded_track_id) ensureWaveformLoaded(d.loaded_track_id);
  }
}

/* =====================================================================
   Vivid Rekordbox Waveform Rendering (Rich RGB Reds/Oranges/Greens/Blues + Red Bar Markers)
   ===================================================================== */

function syncCanvasSize(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(100, Math.round(rect.width));
  const h = Math.max(36, Math.round(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function rgbModeColor(lo, mi, hi) {
  // Original clean Rekordbox RGB: Red/Orange = Low, Emerald/Yellow = Mid, Cyan/Blue = High
  const sum = lo + mi + hi + 0.001;
  const wl = lo / sum, wm = mi / sum, wh = hi / sum;
  const r = Math.min(255, Math.round(wl * 255 + wm * 70 + wh * 30));
  const g = Math.min(255, Math.round(wl * 48 + wm * 235 + wh * 175));
  const b = Math.min(255, Math.round(wl * 25 + wm * 70 + wh * 255));
  return `rgb(${r},${g},${b})`;
}

function drawRedPlayhead(ctx, x, h) {
  ctx.save();
  ctx.shadowColor = "rgba(239, 68, 68, 0.75)";
  ctx.shadowBlur = 5;
  ctx.strokeStyle = "#ef4444";
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x + 0.5, 0);
  ctx.lineTo(x + 0.5, h);
  ctx.stroke();
  ctx.restore();
}

function drawScrollingRekordboxLane(canvasId, deckId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !latestState) return;
  const { ctx, w, h } = syncCanvasSize(canvas);
  const deck = latestState.decks[deckId];

  ctx.fillStyle = "#020203";
  ctx.fillRect(0, 0, w, h);

  const midY = h * 0.53;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, midY);
  ctx.lineTo(w, midY);
  ctx.stroke();

  const playheadX = Math.round(w * 0.35);
  const visibleBeats = ZOOM_BEATS_PRESETS[zoomPresetIndex]; // Default: 4 beats (1 measure)
  const pxPerBeat = w / visibleBeats;

  const tid = deck && deck.loaded_track_id;
  const wf = tid ? waveformCache.get(tid) : null;
  if (!deck || !tid || !wf) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.2)";
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillText(tid ? "Loading waveform…" : "Empty", playheadX + 10, midY + 3);
    drawRedPlayhead(ctx, playheadX, h);
    return;
  }

  const playheadSec = getInterpolatedPlayhead(deckId);
  const beatDurSec = 60.0 / (deck.native_bpm || 120.0);
  const pxPerSec = pxPerBeat / beatDurSec;
  const maxAmpH = h * 0.41;
  const tLeft = playheadSec - playheadX / pxPerSec;
  const tRight = playheadSec + (w - playheadX) / pxPerSec;
  const bpb = deck.beats_per_bar || 4;
  const firstDownbeat = deck.first_downbeat_sec || 0.0;

  const firstBeatIdx = Math.floor((tLeft - firstDownbeat) / beatDurSec) - 1;
  const lastBeatIdx = Math.ceil((tRight - firstDownbeat) / beatDurSec) + 1;

  const sectionStartByBeat = new Map();
  (wf.sections || []).forEach((s) => sectionStartByBeat.set(s.start_beat, s));

  // 1. Beat grid with crisp Rekordbox red Bar-1 downbeats & colored section ticks
  for (let b = firstBeatIdx; b <= lastBeatIdx; b++) {
    const bt = firstDownbeat + b * beatDurSec;
    if (bt < 0 || bt > wf.durationSec) continue;
    const x = Math.round(playheadX + (bt - playheadSec) * pxPerSec) + 0.5;
    if (x < -10 || x > w + 10) continue;

    const isBar = ((b % bpb) + bpb) % bpb === 0;
    const secStart = sectionStartByBeat.get(b);

    ctx.strokeStyle = secStart
      ? secStart.color
      : (isBar ? "rgba(239, 68, 68, 0.85)" : "rgba(255, 255, 255, 0.14)");
    ctx.lineWidth = secStart ? 1.8 : (isBar ? 1.3 : 1);
    ctx.beginPath();
    ctx.moveTo(x, (isBar || secStart) ? 0 : 12);
    ctx.lineTo(x, h);
    ctx.stroke();

    if (isBar && b >= 0) {
      const barNum = Math.floor(b / bpb) + 1;
      ctx.fillStyle = secStart ? secStart.color : "#ef4444";
      ctx.beginPath();
      ctx.moveTo(x - 3.5, 0);
      ctx.lineTo(x + 3.5, 0);
      ctx.lineTo(x, 5);
      ctx.closePath();
      ctx.fill();

      ctx.fillStyle = secStart ? secStart.color : "rgba(248, 113, 113, 0.9)";
      ctx.font = "9px ui-monospace, Menlo, monospace";
      ctx.fillText(secStart ? `${barNum} · ${secStart.label}` : `${barNum}`, x + 4, 10);
    }
  }

  // 2. Full-color interpolated zoomed waveform
  const fps = wf.detailFps;
  const dLo = wf.detailLow, dMi = wf.detailMid, dHi = wf.detailHigh, dLen = wf.detailLen;
  const binsPerPx = Math.max(1, Math.ceil((1 / pxPerSec) * fps));

  const sampleBand = (arr, t) => {
    const fIdx = t * fps;
    if (fIdx < 0 || fIdx >= dLen - 1) return 0;
    if (binsPerPx <= 1) {
      const i0 = Math.floor(fIdx);
      const frac = fIdx - i0;
      return arr[i0] * (1 - frac) + arr[i0 + 1] * frac;
    }
    const b0 = Math.floor(fIdx);
    const b1 = Math.min(dLen, b0 + binsPerPx);
    let mx = 0;
    for (let i = b0; i < b1; i++) if (arr[i] > mx) mx = arr[i];
    return mx;
  };

  if (wfColorMode === "3band") {
    // Original Rekordbox 6/7 3Band layered waveform:
    // Layer 1: Deep Cobalt Blue (LOW), Layer 2: Warm Amber/Orange (MID), Layer 3: Ice White (HIGH)
    for (let x = 0; x < w; x++) {
      const t = playheadSec + (x - playheadX) / pxPerSec;
      if (t < 0 || t >= wf.durationSec) continue;
      const lo = sampleBand(dLo, t), mi = sampleBand(dMi, t), hi = sampleBand(dHi, t);
      const loH = (lo / 255) * maxAmpH;
      const miH = (mi / 255) * maxAmpH * 0.92;
      const hiH = (hi / 255) * maxAmpH * 0.85;
      if (loH > 0.6) {
        ctx.fillStyle = "rgba(26, 108, 255, 0.92)";
        ctx.fillRect(x, midY - loH, 1, loH * 2);
      }
      if (miH > 0.6) {
        ctx.fillStyle = "rgba(255, 152, 22, 0.78)";
        ctx.fillRect(x, midY - miH, 1, miH * 2);
      }
      if (hiH > 0.8) {
        ctx.fillStyle = "rgba(240, 248, 255, 0.86)";
        const cap = Math.max(1.2, hiH * 0.42);
        ctx.fillRect(x, midY - hiH, 1, cap);
        ctx.fillRect(x, midY + hiH - cap, 1, cap);
      }
    }
  } else if (wfColorMode === "rgb") {
    // Original clean single-pass Rekordbox RGB
    for (let x = 0; x < w; x++) {
      const t = playheadSec + (x - playheadX) / pxPerSec;
      if (t < 0 || t >= wf.durationSec) continue;
      const lo = sampleBand(dLo, t), mi = sampleBand(dMi, t), hi = sampleBand(dHi, t);
      const peak = Math.max(lo, mi, hi);
      if (peak < 2) continue;
      const barH = (peak / 255) * maxAmpH;
      ctx.fillStyle = rgbModeColor(lo, mi, hi);
      ctx.fillRect(x, midY - barH, 1, barH * 2);
    }
  } else {
    for (let x = 0; x < w; x++) {
      const t = playheadSec + (x - playheadX) / pxPerSec;
      if (t < 0 || t >= wf.durationSec) continue;
      const lo = sampleBand(dLo, t), mi = sampleBand(dMi, t), hi = sampleBand(dHi, t);
      const peak = Math.max(lo, mi, hi);
      if (peak < 2) continue;
      const barH = (peak / 255) * maxAmpH;
      const bright = Math.min(255, Math.round(130 + (hi / 255) * 125));
      ctx.fillStyle = `rgb(${Math.round(bright * 0.35)},${Math.round(bright * 0.78)},255)`;
      ctx.fillRect(x, midY - barH, 1, barH * 2);
    }
  }

  // Orange CUE hairline on waveform
  const cueX = Math.round(playheadX + ((deck.cue_sec || 0) - playheadSec) * pxPerSec) + 0.5;
  if (cueX >= 0 && cueX <= w) {
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(cueX, 0);
    ctx.lineTo(cueX, h);
    ctx.stroke();
  }

  ctx.fillStyle = "rgba(0, 0, 0, 0.25)";
  ctx.fillRect(0, 0, playheadX, h);
  drawRedPlayhead(ctx, playheadX, h);
}

function drawOverviewRekordbox(canvasId, deckId) {
  const canvas = document.getElementById(canvasId);
  if (!canvas || !latestState) return;
  const { ctx, w, h } = syncCanvasSize(canvas);
  const deck = latestState.decks[deckId];

  ctx.fillStyle = "#020203";
  ctx.fillRect(0, 0, w, h);

  const tid = deck && deck.loaded_track_id;
  const wf = tid ? waveformCache.get(tid) : null;
  if (!deck || !tid || !wf) {
    ctx.fillStyle = "rgba(255, 255, 255, 0.2)";
    ctx.font = "10px ui-monospace, Menlo, monospace";
    ctx.fillText(tid ? "Loading overview…" : "Empty — select track & LOAD", 10, h / 2 + 3);
    return;
  }

  const phraseBarH = 10;
  const waveTop = phraseBarH + 2;
  const waveH = h - waveTop - 1;
  const baseY = waveTop + waveH;
  const dur = Math.max(0.01, wf.durationSec);
  const playheadSec = getInterpolatedPlayhead(deckId);
  const playX = (playheadSec / dur) * w;

  // Vivid colored Intro / Body / Break / Outro section strip right on the overview waveform
  const beatDur = 60.0 / (deck.native_bpm || 120.0);
  const sections = wf.sections && wf.sections.length ? wf.sections : [];
  ctx.font = "bold 7.5px ui-monospace, Menlo, monospace";
  sections.forEach((sec) => {
    const x0 = Math.max(0, (sec.start_sec / dur) * w);
    const x1 = Math.min(w, (sec.end_sec / dur) * w);
    const segW = x1 - x0;
    if (segW > 0.5) {
      ctx.fillStyle = sec.color || "#64748b";
      ctx.globalAlpha = 0.82;
      ctx.fillRect(x0, 0, Math.max(1, segW - 1), phraseBarH);
      ctx.globalAlpha = 1.0;
      const shortLbl = sec.label === "INTRO" ? "IN" : sec.label === "BREAK" ? "BRK" : sec.label === "OUTRO" ? "OUT" : "BD";
      const txt = segW >= 34 ? sec.label : (segW >= 18 ? shortLbl : "");
      if (txt) {
        ctx.fillStyle = "#050507";
        const tw = ctx.measureText(txt).width;
        ctx.fillText(txt, x0 + (segW - tw) / 2, 7.8);
      }
    }
  });

  // Vivid full-song RGB / 3Band / Blue overview waveform
  const oLen = wf.overviewLen, oLo = wf.overviewLow, oMi = wf.overviewMid, oHi = wf.overviewHigh;
  const colW = w / oLen;
  for (let i = 0; i < oLen; i++) {
    const x = i * colW, cw = Math.max(1, colW);
    const lo = oLo[i], mi = oMi[i], hi = oHi[i];
    if (wfColorMode === "3band") {
      const loH = (lo / 255) * waveH, miH = (mi / 255) * waveH * 0.90, hiH = (hi / 255) * waveH * 0.82;
      if (loH > 0.5) { ctx.fillStyle = "#1a6cff"; ctx.fillRect(x, baseY - loH, cw, loH); }
      if (miH > 0.5) { ctx.fillStyle = "rgba(255,152,22,0.8)"; ctx.fillRect(x, baseY - miH, cw, miH); }
      if (hiH > 0.8) { ctx.fillStyle = "rgba(240,248,255,0.86)"; ctx.fillRect(x, baseY - hiH, cw, Math.max(1, hiH * 0.25)); }
    } else if (wfColorMode === "rgb") {
      const peak = Math.max(lo, mi, hi);
      if (peak > 1) {
        const bh = (peak / 255) * waveH;
        ctx.fillStyle = rgbModeColor(lo, mi, hi);
        ctx.fillRect(x, baseY - bh, cw, bh);
      }
    } else {
      const peak = Math.max(lo, mi, hi);
      if (peak > 1) { ctx.fillStyle = "#38bdf8"; ctx.fillRect(x, baseY - (peak / 255) * waveH, cw, (peak / 255) * waveH); }
    }
  }

  ctx.fillStyle = "rgba(0, 0, 0, 0.48)";
  ctx.fillRect(0, waveTop, playX, waveH + 1);

  const visibleSec = ZOOM_BEATS_PRESETS[zoomPresetIndex] * beatDur;
  const winLeftX = Math.max(0, ((playheadSec - visibleSec * 0.35) / dur) * w);
  const winRightX = Math.min(w, ((playheadSec + visibleSec * 0.65) / dur) * w);
  ctx.strokeStyle = "rgba(220, 220, 230, 0.48)";
  ctx.lineWidth = 1;
  ctx.strokeRect(winLeftX, waveTop, Math.max(3, winRightX - winLeftX), waveH);

  // Orange CUE triangle + crisp playhead needle
  const cueX = ((deck.cue_sec || 0) / dur) * w;
  ctx.fillStyle = "#f59e0b";
  ctx.beginPath();
  ctx.moveTo(cueX - 3, h);
  ctx.lineTo(cueX + 3, h);
  ctx.lineTo(cueX, h - 5);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = "#ef4444";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(playX, phraseBarH);
  ctx.lineTo(playX, h);
  ctx.stroke();

  const p = `deck${deckId}`;
  document.getElementById(`${p}Elapsed`).textContent = fmtTime(playheadSec);
  document.getElementById(`${p}Remain`).textContent = `-${fmtTime(Math.max(0, dur - playheadSec))}`;
}

function updatePhaseStrip() {
  if (!latestState) return;
  const dA = latestState.decks.A, dB = latestState.decks.B;
  const paintBoxes = (containerId, deck, cls) => {
    const boxes = document.querySelectorAll(`#${containerId} .rb-beat-box`);
    const beat = deck && deck.loaded_track_id ? deck.beat : 0;
    boxes.forEach((box, idx) => {
      box.className = "rb-beat-box";
      if (beat > 0 && idx + 1 === beat) box.classList.add(beat === 1 ? "downbeat" : cls);
    });
  };
  paintBoxes("rbBeatsA", dA, "on-a");
  paintBoxes("rbBeatsB", dB, "on-b");

  let offset = 0;
  if (dA.playing && dB.playing) offset = dB.phase_offset_beats - dA.phase_offset_beats;
  else if (dB.playing) offset = dB.phase_offset_beats;
  else if (dA.playing) offset = dA.phase_offset_beats;

  const clamped = Math.max(-0.5, Math.min(0.5, offset));
  const needle = document.getElementById("rbPhaseNeedle");
  needle.style.left = `${50 + clamped * 92}%`;
}

function requestDeckPaint(...ids) {
  for (const id of ids) decksToPaint.add(id);
  if (!document.hidden && deckFrame === null) deckFrame = requestAnimationFrame(paintDecks);
}

function paintDecks() {
  deckFrame = null;
  if (!latestState || document.hidden) return;
  for (const id of ["A", "B"]) {
    if (!decksToPaint.has(id) && !deckClockAnchor[id].playing) continue;
    drawScrollingRekordboxLane(`rbScroll${id}`, id);
    drawOverviewRekordbox(`deck${id}Overview`, id);
    updateJogWheelFrame(id);
  }
  decksToPaint.clear();
  if (deckClockAnchor.A.playing || deckClockAnchor.B.playing) requestDeckPaint();
}

/* =====================================================================
   DOM State Rendering
   ===================================================================== */

function getActiveHarmonicRef(state) {
  if (!state) return null;
  const dA = state.decks.A, dB = state.decks.B;
  if (dA.playing && dA.loaded_track_camelot) return { deck: "1", code: dA.loaded_track_camelot };
  if (dB.playing && dB.loaded_track_camelot) return { deck: "2", code: dB.loaded_track_camelot };
  if (dA.loaded_track_camelot) return { deck: "1", code: dA.loaded_track_camelot };
  if (dB.loaded_track_camelot) return { deck: "2", code: dB.loaded_track_camelot };
  return null;
}

function renderDeck(id, deckState) {
  const p = `deck${id}`;
  document.getElementById(`${p}Title`).textContent = deckState.loaded_track_title || "Empty";
  document.getElementById(`${p}Artist`).textContent = deckState.loaded_track_artist
    ? `— ${deckState.loaded_track_artist}`
    : "";

  styleCamelotPill(document.getElementById(`${p}KeyPill`), deckState.loaded_track_camelot, deckState.loaded_track_key);

  const secPill = document.getElementById(`${p}SecPill`);
  const cs = deckState.current_section;
  if (cs) { secPill.style.display = "inline-flex"; secPill.textContent = cs.label; }
  else { secPill.style.display = "none"; }

  const trBadge = document.getElementById(`${p}Transport`);
  trBadge.textContent = (deckState.transport || "empty").toUpperCase();
  trBadge.className = "badge" + (deckState.playing ? " active-state" : "");

  const protBadge = document.getElementById(`${p}LoadProt`);
  if (deckState.load_rejected_count > 0) {
    protBadge.style.display = "inline-flex";
    protBadge.textContent = `LOCK×${deckState.load_rejected_count}`;
  } else {
    protBadge.style.display = "none";
  }

  const playBtn = document.getElementById(`${p}PlayBtn`);
  playBtn.classList.toggle("playing", deckState.playing || deckState.armed);
  playBtn.textContent = deckState.playing ? "PAUSE" : (deckState.armed ? "ARM" : "PLAY");

  document.getElementById(`${p}PBB`).textContent = `P${deckState.phrase}·B${deckState.bar_in_phrase}·b${deckState.beat}`;
  document.getElementById(`${p}Bpm`).textContent = deckState.effective_bpm
    ? `${deckState.effective_bpm.toFixed(1)} BPM`
    : "-- BPM";
  document.getElementById(`${p}CueInfo`).textContent = `Cue ${deckState.cue_sec.toFixed(2)}s`;
  document.getElementById(`${p}Pos`).textContent =
    `Cue ${deckState.cue_sec.toFixed(2)}s · φ ${(deckState.beat_phase || 0).toFixed(2)}`;

  const ns = deckState.next_section;
  document.getElementById(`${p}NextPhrase`).textContent = ns
    ? `Next ${ns.label} B${ns.start_bar}`
    : "Next --";

  const m = deckState.last_start_metrics;
  document.getElementById(`${p}Onset`).textContent = m ? `Δ${m.onset_error_ms.toFixed(1)}ms` : "";

  // Update center Jog LCD readout
  const jog = document.getElementById(`jogWrap${id}`);
  if (jog) {
    const bpmEl = jog.querySelector(".jog-bpm");
    const subEl = jog.querySelector(".jog-sub");
    if (bpmEl) bpmEl.textContent = deckState.effective_bpm ? deckState.effective_bpm.toFixed(1) : "--.-";
    if (subEl) subEl.textContent = deckState.playing ? `B${deckState.bar_in_phrase}·b${deckState.beat}` : (deckState.transport || "empty").toUpperCase();
  }
}

function renderMixer(measured, applied, meters) {
  for (const [key, suffix] of [["deck_a", "A"], ["deck_b", "B"]]) {
    const mm = measured[key], ap = applied[key], mt = meters[key];
    const controls = [
      ["trim", mm.trim.raw],
      ["eq_high", mm.eq_high.raw],
      ["eq_mid", mm.eq_mid.raw],
      ["eq_low", mm.eq_low.raw],
    ];
    for (const [ctrl, raw] of controls) {
      const mapKey = `${ctrl}:${suffix}`;
      if (activeDragKey !== mapKey) {
        localControlRaw[mapKey] = raw;
        updateRotaryPotSvg(`pot_${ctrl}_${suffix}`, raw);
      }
    }
    const trimValEl = document.getElementById(`val_trim_${suffix}`);
    if (trimValEl) {
      const db = ap.trim_gain <= 0.001 ? "-∞" : `${(20 * Math.log10(ap.trim_gain)).toFixed(0)}dB`;
      trimValEl.textContent = db === "-0dB" ? "0dB" : db;
    }

    const fKey = `channel_fader:${suffix}`;
    if (activeDragKey !== fKey) {
      localControlRaw[fKey] = mm.channel_fader.raw;
      updateVerticalFaderSvg(`vfader_${suffix}`, mm.channel_fader.raw);
    }
    document.getElementById(`valFader${suffix}`).textContent =
      `${mm.channel_fader.raw}${mm.channel_fader.from_midi ? "·" : ""}`;
    document.getElementById(`ch${suffix}PostMeter`).style.height = `${dbToPercent(mt.post_fader_rms_dbfs)}%`;
  }

  if (activeDragKey !== "crossfader:") {
    localControlRaw["crossfader:"] = measured.crossfader.raw;
    updateHorizontalCrossfaderSvg("hfader_xfad", measured.crossfader.raw);
  }

  const m = meters.master;
  document.getElementById("masterMeter").style.height = `${dbToPercent(m.rms_dbfs)}%`;
  document.getElementById("masterMeterText").textContent = `${fmtDb(m.rms_dbfs)}`;
}

function renderPlaylists(library) {
  const playlists = library.playlists || [];
  const activeId = library.active_playlist_id || "all";
  const activePl = playlists.find((p) => p.id === activeId);

  document.getElementById("activePlaylistTitle").textContent =
    (activePl ? activePl.name : library.active_playlist_name || "All Tracks").toUpperCase();

  const sortMode = activePl ? activePl.sort_mode : "camelot";
  const canChangeSort = activePl && activePl.id !== "all" && !(latestState && latestState.judged_mode);
  document.querySelectorAll("#plSortButtons button").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.sortMode === sortMode);
    btn.disabled = !canChangeSort;
  });

  const listEl = document.getElementById("playlistList");
  listEl.innerHTML = "";
  playlists.forEach((pl) => {
    const row = document.createElement("div");
    row.className = "pl-item" + (pl.id === activeId ? " active" : "");
    row.title = `${pl.name} (${pl.track_count} tracks · ${pl.sort_mode})`;

    const actions = !pl.is_system
      ? `<button class="pl-act-btn" data-pl-rename="${pl.id}" title="Rename">✎</button><button class="pl-act-btn" data-pl-del="${pl.id}" title="Delete">×</button>`
      : "";

    row.innerHTML = `
      <span class="pl-item-name">${pl.name}</span>
      <span class="pl-item-right">${actions}<span class="pl-count">${pl.track_count}</span></span>
    `;

    row.addEventListener("click", async (evt) => {
      if (evt.target.tagName === "BUTTON") return;
      if (pl.id === activeId) return;
      const res = await fetch(`/playlists/${encodeURIComponent(pl.id)}/select`, { method: "POST" });
      if (res.ok) await refreshFullState();
    });

    listEl.appendChild(row);
  });

  listEl.querySelectorAll("button[data-pl-rename]").forEach((btn) => {
    btn.addEventListener("click", async (evt) => {
      evt.stopPropagation();
      const pid = btn.getAttribute("data-pl-rename");
      const pl = playlists.find((x) => x.id === pid);
      const nextName = prompt("Rename playlist:", pl ? pl.name : "");
      if (!nextName || !nextName.trim()) return;
      const res = await fetch(`/playlists/${encodeURIComponent(pid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: nextName.trim() }),
      });
      if (res.ok) await refreshFullState();
    });
  });

  listEl.querySelectorAll("button[data-pl-del]").forEach((btn) => {
    btn.addEventListener("click", async (evt) => {
      evt.stopPropagation();
      const pid = btn.getAttribute("data-pl-del");
      const pl = playlists.find((x) => x.id === pid);
      if (!confirm(`Delete playlist "${pl ? pl.name : pid}"?`)) return;
      const res = await fetch(`/playlists/${encodeURIComponent(pid)}`, { method: "DELETE" });
      if (res.ok) await refreshFullState();
    });
  });
}

function renderLibrary(library) {
  renderPlaylists(library);
  const tracks = library.tracks || [];
  const playlists = library.playlists || [];
  const activeId = library.active_playlist_id || "all";
  const activePl = playlists.find((p) => p.id === activeId);
  const canEditTracks = activePl && activePl.id !== "all" && !activePl.is_system;
  const isManualSort = canEditTracks && activePl.sort_mode === "manual";

  document.getElementById("libraryCount").textContent = String(tracks.length);

  const ref = getActiveHarmonicRef(latestState);
  const hint = document.getElementById("harmonicHint");
  if (ref) {
    hint.style.display = "inline-flex";
    hint.textContent = `Deck ${ref.deck} (${ref.code}) → ${camelotNeighborsLabel(ref.code)}`;
  } else {
    hint.style.display = "none";
  }

  const tbody = document.getElementById("libraryBody");
  tbody.innerHTML = "";

  tracks.forEach((t, idx) => {
    const tr = document.createElement("tr");
    const rel = ref ? camelotRelation(ref.code, t.camelot) : null;
    if (t.id === library.highlighted_track_id) tr.classList.add("highlighted");
    if (rel && !t.is_builtin) tr.classList.add("harmonic-row");

    const matchBadge = rel ? `<span class="cam-match-tag" title="${rel.title}">${rel.symbol}</span>` : "";
    const demoTag = t.is_builtin ? `<span class="demo-tag">DEMO</span>` : "";
    const secs = t.sections || [];
    const secTip = secs.map((s) => `${s.label}(${s.start_bar}-${s.end_bar})`).join(" → ");
    const secBarHtml = secs.length
      ? `<div class="sec-minibar" title="${secTip}">${secs
          .map((s) => `<span style="flex:${s.bars || 1} 0 0;background:${QUIET_SECTION_TONES[s.type] || "#383842"};"></span>`)
          .join("")}</div>`
      : `<span class="mono muted">—</span>`;

    const moveBtns = isManualSort
      ? `<button data-move-up="${t.id}" title="Move up">↑</button><button data-move-dn="${t.id}" title="Move down">↓</button>`
      : "";
    const remBtn = canEditTracks
      ? `<button data-pl-rem="${t.id}" title="Remove from playlist">−</button>`
      : "";

    tr.innerHTML = `
      <td>${camelotPillHtml(t.camelot, t.key)}${matchBadge}</td>
      <td class="mono muted">${t.bpm.toFixed(1)}</td>
      <td class="track-cell" title="${t.artist} — ${t.title} [${t.id}]"><strong>${t.title}</strong><span class="art">${t.artist}</span>${demoTag}</td>
      <td>${secBarHtml}</td>
      <td class="mono muted">${fmtDurShort(t.duration_sec)}</td>
      <td class="mono muted">${t.entry_cue_sec.toFixed(2)}s</td>
      <td><span class="row-acts">${moveBtns}<button data-pl-add="${t.id}" title="Add to playlist">+</button>${remBtn}<button data-edit-id="${t.id}" title="Edit Key / BPM / Downbeat / Cue">✎</button></span></td>
    `;

    tr.addEventListener("click", (evt) => {
      if (evt.target.tagName === "BUTTON") return;
      if (!manualMode || (latestState && latestState.judged_mode)) return;
      const curIdx = latestState ? latestState.library.highlighted_index : 0;
      const delta = idx - curIdx;
      if (delta === 0) return;
      const stepByte = delta > 0 ? 0x01 : 0x7F;
      const msgs = [];
      for (let k = 0; k < Math.abs(delta); k++) msgs.push([0xB6, 0x40, stepByte]);
      sendManualMidi(msgs);
    });

    tbody.appendChild(tr);
  });

  tbody.querySelectorAll("button[data-pl-add]").forEach((btn) => {
    btn.addEventListener("click", async (evt) => {
      evt.stopPropagation();
      const tid = btn.getAttribute("data-pl-add");
      const customPls = playlists.filter((p) => !p.is_system);
      const choices = customPls.map((p, i) => `${i + 1}: ${p.name}`).join("\n");
      const ans = prompt(`Add track to playlist (number or new name):\n${choices}`, "1");
      if (!ans || !ans.trim()) return;
      const num = parseInt(ans.trim(), 10);
      if (!Number.isNaN(num) && num >= 1 && num <= customPls.length) {
        const res = await fetch(`/playlists/${encodeURIComponent(customPls[num - 1].id)}/tracks`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ track_id: tid }),
        });
        if (res.ok) await refreshFullState();
      } else {
        const res = await fetch("/playlists", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: ans.trim(), track_ids: [tid], sort_mode: "camelot" }),
        });
        if (res.ok) await refreshFullState();
      }
    });
  });

  tbody.querySelectorAll("button[data-pl-rem]").forEach((btn) => {
    btn.addEventListener("click", async (evt) => {
      evt.stopPropagation();
      const tid = btn.getAttribute("data-pl-rem");
      const res = await fetch(`/playlists/${encodeURIComponent(activeId)}/tracks/${encodeURIComponent(tid)}`, {
        method: "DELETE",
      });
      if (res.ok) await refreshFullState();
    });
  });

  const reorderTrack = async (tid, dir) => {
    const ids = tracks.map((x) => x.id);
    const i = ids.indexOf(tid), j = i + dir;
    if (i < 0 || j < 0 || j >= ids.length) return;
    [ids[i], ids[j]] = [ids[j], ids[i]];
    const res = await fetch(`/playlists/${encodeURIComponent(activeId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ track_ids: ids }),
    });
    if (res.ok) await refreshFullState();
  };
  tbody.querySelectorAll("button[data-move-up]").forEach((btn) => {
    btn.addEventListener("click", (evt) => { evt.stopPropagation(); reorderTrack(btn.getAttribute("data-move-up"), -1); });
  });
  tbody.querySelectorAll("button[data-move-dn]").forEach((btn) => {
    btn.addEventListener("click", (evt) => { evt.stopPropagation(); reorderTrack(btn.getAttribute("data-move-dn"), +1); });
  });

  tbody.querySelectorAll("button[data-edit-id]").forEach((btn) => {
    btn.addEventListener("click", async (evt) => {
      evt.stopPropagation();
      const tid = btn.getAttribute("data-edit-id");
      const track = tracks.find((x) => x.id === tid);
      if (!track) return;
      const key = prompt(`Edit Key / Camelot for "${track.title}" (e.g. 8A or Am):`, track.camelot || track.key);
      if (key === null) return;
      const bpm = prompt(`Edit BPM for "${track.title}":`, track.bpm);
      if (bpm === null) return;
      const downbeat = prompt(`First Downbeat (s):`, track.first_downbeat_sec);
      if (downbeat === null) return;
      const cue = prompt(`Entry Cue (s):`, track.entry_cue_sec);
      if (cue === null) return;
      const res = await fetch(`/library/${encodeURIComponent(tid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          key: key.trim() || undefined,
          bpm: parseFloat(bpm),
          first_downbeat_sec: parseFloat(downbeat),
          entry_cue_sec: parseFloat(cue),
        }),
      });
      if (res.ok) {
        waveformCache.delete(tid);
        appendEventLog(`Updated ${tid}: key=${key}, BPM=${bpm}`);
        await refreshFullState();
      }
    });
  });
}

function renderTopStatus(state) {
  const midi = state.midi;
  const midiBadge = document.getElementById("midiStatusBadge");
  midiBadge.textContent = midi.connected ? `MIDI: ${midi.selected_port}` : `MIDI: ${midi.status}`;
  midiBadge.className = "badge" + (midi.connected ? " active-state" : "");

  const portSel = document.getElementById("midiPortSelect");
  const curPorts = (midi.available_ports || []).map((p) => p.name);
  const optionNames = ["", ...new Set([...curPorts, ...(midi.selected_port ? [midi.selected_port] : [])])];
  const serialized = optionNames.join("|");
  if (portSel.dataset.options !== serialized) {
    portSel.dataset.options = serialized;
    portSel.innerHTML = "";
    optionNames.forEach((name) => {
      const opt = document.createElement("option");
      opt.value = name;
      opt.textContent = name || "(No MIDI)";
      portSel.appendChild(opt);
    });
  }
  portSel.value = midi.selected_port || "";

  const aud = state.audio;
  const audBadge = document.getElementById("audioStatusBadge");
  audBadge.textContent = aud.enabled ? "AUDIO: ON" : "AUDIO: OFF";
  audBadge.className = "badge" + (aud.enabled ? " active-state" : "");

  const enableBtn = document.getElementById("enableAudioBtn");
  enableBtn.textContent = aud.enabled ? "Disable Audio" : "Enable Audio";
  enableBtn.className = aud.enabled ? "" : "primary";

  const outSel = document.getElementById("audioOutputSelect");
  const outSer = (aud.available_outputs || []).map((d) => `${d.id}:${d.name}`).join("|");
  if (outSel.dataset.options !== outSer) {
    outSel.dataset.options = outSer;
    outSel.innerHTML = "";
    (aud.available_outputs || []).forEach((d) => {
      const opt = document.createElement("option");
      opt.value = String(d.id);
      opt.textContent = d.name;
      outSel.appendChild(opt);
    });
  }
  if (aud.output_device_id != null) outSel.value = String(aud.output_device_id);

  document.getElementById("syncStatusBadge").textContent = `SYNC ${state.sync.master_bpm.toFixed(1)}`;
  document.getElementById("judgedBadge").style.display = state.judged_mode ? "inline-flex" : "none";
  updateManualControlsDisabled(state.judged_mode);

  const rec = aud.recording;
  const recBtn = document.getElementById("recordWavBtn");
  recBtn.textContent = rec.active ? `■ ${rec.duration_sec.toFixed(0)}s` : "WAV";
  recBtn.className = rec.active ? "recording" : "";

  const cap = state.capture || {};
  const capBtn = document.getElementById("captureJsonBtn");
  capBtn.textContent = cap.active ? `■ JSON (${cap.move_count})` : "JSON";
  capBtn.className = cap.active ? "recording" : "";
  const bounceBtn = document.getElementById("bounceJsonBtn");
  bounceBtn.disabled = !!cap.active;

  const lm = midi.last_midi_event;
  if (lm) {
    const valStr = lm.kind === "cc14" ? `${lm.raw_value}` : (lm.kind === "relative" ? `${lm.delta > 0 ? "+" : ""}${lm.delta}` : lm.edge);
    document.getElementById("lastMidiReadout").textContent = `${lm.qualified_name}=${valStr}`;
  }

  document.getElementById("clockCompactBadge").textContent = `${state.clock.audio_time_sec.toFixed(1)}s`;
}

function updateManualControlsDisabled(judgedMode) {
  const enabled = manualMode && !judgedMode;
  document.querySelectorAll(".manual-ctrl").forEach((el) => { el.disabled = !enabled; });
  document.querySelectorAll(".pot-svg-wrap, .vfader-svg-wrap, .hfader-svg-wrap").forEach((el) => {
    el.classList.toggle("disabled", !enabled);
  });
  const btn = document.getElementById("manualModeBtn");
  btn.textContent = judgedMode ? "MIDI Only" : (manualMode ? "Manual" : "Manual OFF");
  btn.className = enabled ? "active-toggle" : "";
  btn.disabled = !!judgedMode;
}

function updateZoomLabel() {
  const beats = ZOOM_BEATS_PRESETS[zoomPresetIndex];
  document.getElementById("wfZoomLabel").textContent = beats >= 4 ? `${beats / 4}B` : `${beats}b`;
}

function applyFullState(state) {
  latestState = state;
  updateClockAnchors(state.decks);
  if (document.hidden) return;
  renderTopStatus(state);
  renderDeck("A", state.decks.A);
  renderDeck("B", state.decks.B);
  renderMixer(state.measured_midi, state.applied_mixer, state.meters);
  renderLibrary(state.library);
  updatePhaseStrip();
  requestDeckPaint("A", "B");
}

async function refreshFullState() {
  const res = await fetch("/state");
  applyFullState(await res.json());
}

function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  ws = new WebSocket(`${proto}//${location.host}/events?telemetry=1&telemetry_hz=15`);
  const statusEl = document.getElementById("wsStatus");
  statusEl.textContent = "…";
  ws.onopen = () => { statusEl.textContent = "LIVE"; };

  ws.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "snapshot") {
      applyFullState(msg.state);
      appendEventLog(`<span class="ev-type">snapshot</span> #${msg.seq}`);
      return;
    }
    if (msg.type === "telemetry" && latestState) {
      const previousDecks = latestState.decks;
      const previousMeters = latestState.meters;
      const previousCapture = latestState.capture;
      latestState.clock = { ...latestState.clock, ...msg.data.clock };
      latestState.sync = msg.data.sync;
      latestState.decks = msg.data.decks;
      latestState.meters = msg.data.meters;
      latestState.audio.recording = msg.data.recording;
      if (msg.data.capture) latestState.capture = msg.data.capture;
      updateClockAnchors(latestState.decks);
      if (document.hidden) return;

      let updatePhase = false;
      for (const id of ["A", "B"]) {
        const before = previousDecks[id];
        const deck = latestState.decks[id];
        if (deckClockAnchor[id].playing || before.transport !== deck.transport ||
            before.playhead_sec !== deck.playhead_sec || before.loaded_track_id !== deck.loaded_track_id) {
          renderDeck(id, deck);
          requestDeckPaint(id);
          updatePhase = true;
        }
      }
      if (updatePhase) updatePhaseStrip();

      const meters = latestState.meters;
      if (meters.deck_a.post_fader_rms_dbfs !== previousMeters.deck_a.post_fader_rms_dbfs ||
          meters.deck_b.post_fader_rms_dbfs !== previousMeters.deck_b.post_fader_rms_dbfs ||
          meters.master.rms_dbfs !== previousMeters.master.rms_dbfs) {
        renderMixer(latestState.measured_midi, latestState.applied_mixer, meters);
      }
      const cap = latestState.capture;
      if (cap && (cap.active !== previousCapture?.active || cap.move_count !== previousCapture?.move_count)) {
        const capBtn = document.getElementById("captureJsonBtn");
        capBtn.textContent = cap.active ? `■ JSON (${cap.move_count})` : "JSON";
        capBtn.className = cap.active ? "recording" : "";
      }
      if (updatePhase || latestState.audio.recording.active || cap?.active) {
        const clock = document.getElementById("clockCompactBadge");
        const label = `${latestState.clock.audio_time_sec.toFixed(1)}s`;
        if (clock.textContent !== label) clock.textContent = label;
      }
      return;
    }
    if (msg.type !== "beat_tick") {
      const warn = msg.type === "load_rejected";
      appendEventLog(
        `#${msg.seq} <span class="${warn ? "ev-warn" : "ev-type"}">${msg.type}</span> ${JSON.stringify(msg.data).slice(0, 82)}`,
        warn
      );
      refreshStateLight();
    }
  };
  ws.onclose = () => {
    statusEl.textContent = "RECONN";
    for (const id of ["A", "B"]) deckClockAnchor[id].playing = false;
    requestDeckPaint("A", "B");
    setTimeout(connectWebSocket, 1000);
  };
}

let lightRefreshPending = false;
let lightRefreshQueued = false;
async function refreshStateLight() {
  if (lightRefreshPending) {
    lightRefreshQueued = true;
    return;
  }
  lightRefreshPending = true;
  try {
    const res = await fetch("/state");
    applyFullState(await res.json());
  } finally {
    lightRefreshPending = false;
    if (lightRefreshQueued) {
      lightRefreshQueued = false;
      refreshStateLight();
    }
  }
}

/* =====================================================================
   Interactive Tactile Wiring for SVG Pots, Faders & Jog Wheels
   ===================================================================== */

function initHardwareSvgs() {
  // Build Jog Wheels
  buildJogWheelSvg(document.getElementById("jogWrapA"), 1);
  buildJogWheelSvg(document.getElementById("jogWrapB"), 2);

  // Build Rotary Pots (vertical drag + scroll wheel + double-click reset to 8192)
  document.querySelectorAll(".pot-svg-wrap").forEach((el) => {
    buildRotaryPotSvg(el);
    const ctrl = el.dataset.ctrl;
    const deck = el.dataset.deck;
    const mapKey = `${ctrl}:${deck}`;
    const defVal = parseInt(el.dataset.default || "8192", 10);
    updateRotaryPotSvg(el.id, localControlRaw[mapKey] ?? defVal);

    let dragging = false;
    let startY = 0;
    let startVal = defVal;

    el.addEventListener("pointerdown", (e) => {
      if (!manualMode || (latestState && latestState.judged_mode)) return;
      dragging = true;
      activeDragKey = mapKey;
      startY = e.clientY;
      startVal = localControlRaw[mapKey] ?? defVal;
      el.setPointerCapture(e.pointerId);
    });
    el.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const dy = startY - e.clientY; // drag up increases value
      const next = Math.max(0, Math.min(16383, Math.round(startVal + dy * 115)));
      localControlRaw[mapKey] = next;
      updateRotaryPotSvg(el.id, next);
      sendManualMidi(encodeCC14(ctrl, deck, next), true);
    });
    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      activeDragKey = null;
      sendManualMidi(encodeCC14(ctrl, deck, localControlRaw[mapKey]), false);
    };
    el.addEventListener("pointerup", endDrag);
    el.addEventListener("pointercancel", endDrag);
    el.addEventListener("dblclick", () => {
      if (!manualMode || (latestState && latestState.judged_mode)) return;
      localControlRaw[mapKey] = defVal;
      updateRotaryPotSvg(el.id, defVal);
      sendManualMidi(encodeCC14(ctrl, deck, defVal), false);
    });
    el.addEventListener("wheel", (e) => {
      if (!manualMode || (latestState && latestState.judged_mode)) return;
      e.preventDefault();
      const cur = localControlRaw[mapKey] ?? defVal;
      const next = Math.max(0, Math.min(16383, cur + (e.deltaY < 0 ? 512 : -512)));
      localControlRaw[mapKey] = next;
      updateRotaryPotSvg(el.id, next);
      sendManualMidi(encodeCC14(ctrl, deck, next), true);
    }, { passive: false });
  });

  // Build Vertical Hardware Channel Faders
  document.querySelectorAll(".vfader-svg-wrap").forEach((el) => {
    buildVerticalFaderSvg(el);
    const ctrl = el.dataset.ctrl;
    const deck = el.dataset.deck;
    const mapKey = `${ctrl}:${deck}`;
    updateVerticalFaderSvg(el.id, localControlRaw[mapKey] ?? 0);

    let dragging = false;
    const setFromPointer = (e, throttle) => {
      const rect = el.getBoundingClientRect();
      const pad = rect.height * 0.12;
      const frac = 1 - Math.max(0, Math.min(1, (e.clientY - rect.top - pad) / (rect.height - pad * 2)));
      const next = Math.round(frac * 16383);
      localControlRaw[mapKey] = next;
      updateVerticalFaderSvg(el.id, next);
      sendManualMidi(encodeCC14(ctrl, deck, next), throttle);
    };
    el.addEventListener("pointerdown", (e) => {
      if (!manualMode || (latestState && latestState.judged_mode)) return;
      dragging = true;
      activeDragKey = mapKey;
      el.setPointerCapture(e.pointerId);
      setFromPointer(e, false);
    });
    el.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      setFromPointer(e, true);
    });
    const endDrag = () => {
      if (!dragging) return;
      dragging = false;
      activeDragKey = null;
      sendManualMidi(encodeCC14(ctrl, deck, localControlRaw[mapKey]), false);
    };
    el.addEventListener("pointerup", endDrag);
    el.addEventListener("pointercancel", endDrag);
  });

  // Build Horizontal Hardware Crossfader
  const xfEl = document.getElementById("hfader_xfad");
  buildHorizontalCrossfaderSvg(xfEl);
  updateHorizontalCrossfaderSvg("hfader_xfad", 8192);
  let xfDrag = false;
  const setXfFromPointer = (e, throttle) => {
    const rect = xfEl.getBoundingClientRect();
    const pad = rect.width * 0.05;
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left - pad) / (rect.width - pad * 2)));
    const next = Math.round(frac * 16383);
    localControlRaw["crossfader:"] = next;
    updateHorizontalCrossfaderSvg("hfader_xfad", next);
    sendManualMidi(encodeCC14("crossfader", "", next), throttle);
  };
  xfEl.addEventListener("pointerdown", (e) => {
    if (!manualMode || (latestState && latestState.judged_mode)) return;
    xfDrag = true;
    activeDragKey = "crossfader:";
    xfEl.setPointerCapture(e.pointerId);
    setXfFromPointer(e, false);
  });
  xfEl.addEventListener("pointermove", (e) => { if (xfDrag) setXfFromPointer(e, true); });
  const endXf = () => {
    if (!xfDrag) return;
    xfDrag = false;
    activeDragKey = null;
    sendManualMidi(encodeCC14("crossfader", "", localControlRaw["crossfader:"]), false);
  };
  xfEl.addEventListener("pointerup", endXf);
  xfEl.addEventListener("pointercancel", endXf);
  xfEl.addEventListener("dblclick", () => {
    if (!manualMode || (latestState && latestState.judged_mode)) return;
    localControlRaw["crossfader:"] = 8192;
    updateHorizontalCrossfaderSvg("hfader_xfad", 8192);
    sendManualMidi(encodeCC14("crossfader", "", 8192), false);
  });

  // Interactive Jog Wheel Scrubbing (manual mode)
  for (const deckId of ["A", "B"]) {
    const jog = document.getElementById(`jogWrap${deckId}`);
    let scrubbing = false;
    let startX = 0;
    let basePos = 0;
    let lastSeekMs = 0;

    jog.addEventListener("pointerdown", (e) => {
      if (!manualMode || !latestState || latestState.judged_mode) return;
      const deck = latestState.decks[deckId];
      if (!deck || !deck.loaded_track_id) return;
      scrubbing = true;
      startX = e.clientX;
      basePos = getInterpolatedPlayhead(deckId);
      jog.setPointerCapture(e.pointerId);
    });
    jog.addEventListener("pointermove", async (e) => {
      if (!scrubbing) return;
      const now = performance.now();
      if (now - lastSeekMs < 35) return;
      lastSeekMs = now;
      const deck = latestState.decks[deckId];
      if (!deck || !deck.duration_sec) return;
      const dx = e.clientX - startX;
      const target = Math.max(0, Math.min(deck.duration_sec - 0.05, basePos + dx * 0.025));
      await fetch(`/decks/${deckId}/seek`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ position_sec: target }),
      });
    });
    const endScrub = () => { scrubbing = false; };
    jog.addEventListener("pointerup", endScrub);
    jog.addEventListener("pointercancel", endScrub);
  }
}

function wireControls() {
  initHardwareSvgs();

  document.querySelectorAll("#wfModeButtons button").forEach((btn) => {
    btn.addEventListener("click", () => {
      wfColorMode = btn.dataset.wfMode;
      document.querySelectorAll("#wfModeButtons button").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      requestDeckPaint("A", "B");
    });
  });

  const changeZoom = (dir) => {
    zoomPresetIndex = Math.max(0, Math.min(ZOOM_BEATS_PRESETS.length - 1, zoomPresetIndex + dir));
    updateZoomLabel();
    requestDeckPaint("A", "B");
  };
  document.getElementById("wfZoomInBtn").addEventListener("click", () => changeZoom(-1));
  document.getElementById("wfZoomOutBtn").addEventListener("click", () => changeZoom(+1));
  document.getElementById("playingWfRow").addEventListener("wheel", (e) => {
    e.preventDefault();
    changeZoom(e.deltaY > 0 ? +1 : -1);
  }, { passive: false });

  for (const [canvasId, deckId] of [["deckAOverview", "A"], ["deckBOverview", "B"]]) {
    document.getElementById(canvasId).addEventListener("click", async (e) => {
      if (!manualMode || !latestState || latestState.judged_mode) return;
      const deck = latestState.decks[deckId];
      if (!deck || !deck.loaded_track_id || !deck.duration_sec) return;
      const rect = e.currentTarget.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      await fetch(`/decks/${deckId}/seek`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ position_sec: frac * deck.duration_sec }),
      });
      await refreshStateLight();
    });
  }

  document.getElementById("midiPortSelect").addEventListener("change", async (e) => {
    await fetch("/midi/select", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ port_name: e.target.value || null }),
    });
    await refreshStateLight();
  });
  document.getElementById("midiReconnectBtn").addEventListener("click", async () => {
    await fetch("/midi/reconnect", { method: "POST" });
    await refreshStateLight();
  });
  document.getElementById("audioOutputSelect").addEventListener("change", async (e) => {
    await fetch("/audio/output", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ device_id: parseInt(e.target.value, 10) }),
    });
    await refreshStateLight();
  });
  document.getElementById("enableAudioBtn").addEventListener("click", async () => {
    if (latestState && latestState.audio.enabled) {
      await fetch("/audio/disable", { method: "POST" });
    } else {
      const devId = parseInt(document.getElementById("audioOutputSelect").value, 10);
      await fetch("/audio/enable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ device_id: Number.isNaN(devId) ? null : devId }),
      });
    }
    await refreshStateLight();
  });
  document.getElementById("recordWavBtn").addEventListener("click", async () => {
    if (latestState && latestState.audio.recording.active) {
      const info = await (await fetch("/recording/stop", { method: "POST" })).json();
      appendEventLog(`Saved WAV (${info.duration_sec}s)`);
    } else {
      await fetch("/recording/start", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      appendEventLog("WAV recording started");
    }
    await refreshStateLight();
  });

  document.getElementById("captureJsonBtn").addEventListener("click", async () => {
    const active = latestState && latestState.capture && latestState.capture.active;
    if (active) {
      const info = await (await fetch("/capture/stop", { method: "POST" })).json();
      appendEventLog(`Captured ${info.move_count} moves (${info.duration_sec}s) → ${info.saved_path}`);
    } else {
      const info = await (await fetch("/capture/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ include_unchanged: false }),
      })).json();
      appendEventLog(`Capturing moves → ${info.path}`);
    }
    await refreshStateLight();
  });

  document.getElementById("bounceJsonBtn").addEventListener("click", async () => {
    const btn = document.getElementById("bounceJsonBtn");
    const listRes = await (await fetch("/capture/list")).json();
    const caps = listRes.captures || [];
    if (!caps.length) {
      appendEventLog("No captured JSON yet — click JSON to record moves first", true);
      return;
    }
    let chosenPath = caps[0].path;
    if (caps.length > 1) {
      const menu = caps.slice(0, 8).map((c, i) => `${i + 1}: ${c.name} (${c.move_count} moves, ${c.duration_sec.toFixed(1)}s)`).join("\n");
      const pick = prompt(`Select capture JSON to bounce:\n${menu}`, "1");
      if (!pick) return;
      const idx = parseInt(pick.trim(), 10) - 1;
      if (!Number.isNaN(idx) && idx >= 0 && idx < caps.length) chosenPath = caps[idx].path;
    }
    btn.disabled = true;
    btn.textContent = "Exporting…";
    try {
      const res = await fetch("/capture/bounce", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ capture_path: chosenPath, tail_sec: 0.5 }),
      });
      const out = await res.json();
      if (res.ok) {
        appendEventLog(
          `Exported ${out.duration_sec.toFixed(1)}s MP3 (${out.beat_count} beats, ${out.track_count} tracks, ${out.speedup_x}x) → ${out.export_dir}`
        );
      } else {
        appendEventLog(`Export error: ${out.detail || res.status}`, true);
      }
    } finally {
      btn.textContent = "Export";
      btn.disabled = false;
    }
  });
  document.getElementById("manualModeBtn").addEventListener("click", () => {
    manualMode = !manualMode;
    updateManualControlsDisabled(latestState ? latestState.judged_mode : false);
  });
  document.getElementById("resetBtn").addEventListener("click", async () => {
    await fetch("/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ preset: "standalone", judged_mode: false }),
    });
    await refreshFullState();
  });
  document.getElementById("clearLogBtn").addEventListener("click", () => {
    document.getElementById("eventLog").innerHTML = "";
  });

  document.getElementById("newPlaylistBtn").addEventListener("click", async () => {
    const name = prompt("New playlist name:");
    if (!name || !name.trim()) return;
    const res = await fetch("/playlists", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim(), track_ids: [], sort_mode: "camelot" }),
    });
    if (res.ok) {
      const pl = await res.json();
      await fetch(`/playlists/${encodeURIComponent(pl.id)}/select`, { method: "POST" });
      await refreshFullState();
    }
  });

  document.querySelectorAll("#plSortButtons button").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!latestState) return;
      const pid = latestState.library.active_playlist_id;
      if (!pid || pid === "all") return;
      const res = await fetch(`/playlists/${encodeURIComponent(pid)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sort_mode: btn.dataset.sortMode }),
      });
      if (res.ok) await refreshFullState();
    });
  });

  const bindButton = (elId, status, note) => {
    document.getElementById(elId).addEventListener("click", () => {
      sendManualMidi([[status, note, 0x7F], [status, note, 0x00]]);
    });
  };
  bindButton("deckALoadBtn", 0x96, 0x46);
  bindButton("deckBLoadBtn", 0x96, 0x47);
  bindButton("deckAPlayBtn", 0x90, 0x0B);
  bindButton("deckBPlayBtn", 0x91, 0x0B);
  bindButton("deckACueBtn", 0x90, 0x0C);
  bindButton("deckBCueBtn", 0x91, 0x0C);

  document.getElementById("browseUpBtn").addEventListener("click", () => sendManualMidi([[0xB6, 0x40, 0x7F]]));
  document.getElementById("browseDownBtn").addEventListener("click", () => sendManualMidi([[0xB6, 0x40, 0x01]]));

  document.querySelectorAll("button[data-set]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const ctrl = btn.dataset.set;
      const deck = btn.dataset.deck;
      const val = parseInt(btn.dataset.val, 10);
      const mapKey = `${ctrl}:${deck}`;
      localControlRaw[mapKey] = val;
      if (ctrl === "crossfader") updateHorizontalCrossfaderSvg("hfader_xfad", val);
      else if (ctrl === "channel_fader") updateVerticalFaderSvg(`vfader_${deck}`, val);
      else updateRotaryPotSvg(`pot_${ctrl}_${deck}`, val);
      sendManualMidi(encodeCC14(ctrl, deck, val), false);
    });
  });

  document.getElementById("importForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("importFile");
    if (!fileInput.files.length) return;
    const status = document.getElementById("importStatus");
    status.textContent = "Importing…";
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("bpm", document.getElementById("importBpm").value || "120");
    fd.append("first_downbeat_sec", document.getElementById("importDownbeat").value || "0");
    fd.append("entry_cue_sec", document.getElementById("importCue").value || "0");
    const res = await fetch("/library/import", { method: "POST", body: fd });
    if (res.ok) {
      const track = await res.json();
      status.textContent = `${track.camelot} ${track.title}`;
      fileInput.value = "";
      await refreshFullState();
    } else {
      const err = await res.json().catch(() => ({}));
      status.textContent = `Err: ${err.detail || res.status}`;
    }
  });
}

window.addEventListener("DOMContentLoaded", async () => {
  wireControls();
  updateZoomLabel();
  await refreshFullState();
  connectWebSocket();
  const sizes = new ResizeObserver(() => requestDeckPaint("A", "B"));
  for (const id of ["rbScrollA", "rbScrollB", "deckAOverview", "deckBOverview"]) {
    sizes.observe(document.getElementById(id));
  }
  window.addEventListener("resize", () => requestDeckPaint("A", "B"));
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      if (deckFrame !== null) cancelAnimationFrame(deckFrame);
      deckFrame = null;
    } else if (latestState) {
      applyFullState(latestState);
    }
  });
});
