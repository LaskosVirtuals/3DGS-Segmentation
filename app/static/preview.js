// 3D preview panes of the setup page: the splat as points and the cameras a run will use.
// Orthographic WebGL views in the splat's frame (COLMAP style: -Y is up). No library.
// Virtual camera positions can be dragged: a drag moves a position within the plane of the
// view it is made in, never along the viewing direction (top view: over the ground, height
// kept; side view: along the side and up or down). A click selects a position; the Delete key
// (or the page's button) then deletes it. Real cameras are locked: a click picks one, nothing moves.
// The "Camera" view shows a picture instead (what the selected camera sees: rendered by the server,
// or the photo a real camera took) with arrows to step through the views of a position and through the positions.
import { t } from '/static/i18n.js';

const VS = `attribute vec3 p; attribute vec3 c; uniform mat4 m; uniform float size; varying vec3 v;
void main() { gl_Position = m * vec4(p, 1.0); gl_PointSize = size; v = c; }`;
// fade: the points' colour mixed toward the background (1 = as they are; the cameras always 1)
const FS = `precision mediump float; varying vec3 v; uniform float round; uniform float fade; uniform vec3 bg;
void main() { if (round > 0.5 && length(gl_PointCoord - 0.5) > 0.5) discard; gl_FragColor = vec4(mix(bg, v, fade), 1.0); }`;
const BG = [0.066, 0.094, 0.106];

export const VIEWS = [['left', t('Left')], ['top', t('Top')], ['right', t('Right')], ['front', t('Front')], ['back', t('Back')], ['3d', '3D'], ['camera', t('Camera')]];
const UP = [0, -1, 0];
// forward (viewing direction) of the fixed views; right = forward x up, top is special (forward = down)
const FORWARD = { left: [1, 0, 0], right: [-1, 0, 0], front: [0, 0, 1], back: [0, 0, -1] };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(x => x / n); };
const CAM = [0.88, 0.38, 0.62], INK = [0.07, 0.1, 0.11], MOVED = [1.0, 0.86, 0.35], PICKED = [1, 1, 1];
const GRAB = 11;  // px: how near a camera dot a press must be to take hold of it

// 2nd..98th percentile box of the points: a few far floaters must not shrink the view
export function boxOf(xyz) {
  const n = xyz.length / 3, step = Math.max(1, Math.floor(n / 20000)), lo = [], hi = [];
  for (let k = 0; k < 3; k++) {
    const a = [];
    for (let i = k; i < xyz.length; i += 3 * step) a.push(xyz[i]);
    a.sort((x, y) => x - y);
    lo.push(a[Math.floor(a.length * 0.02)] ?? 0); hi.push(a[Math.floor(a.length * 0.98)] ?? 1);
  }
  return { lo, hi };
}

export class Pane {
  constructor(host, view) {
    this.host = host; this.view = view; this.yaw = -2.3; this.pitch = 0.6;
    this.c = [0, 0, 0]; this.hh = 50; this.depth = 1000; this.n = 0; this.box = null; this.camBox = null;
    this.cams = new Float32Array(0); this.lines = new Float32Array(0); this.fixed = new Float32Array(0);
    this.pos = new Float32Array(0); this.camPos = null; this.moved = new Set(); this.len = 1; this.locked = false;
    this.onDrag = null;    // (k, [x, y, z]) while a position is dragged
    this.onMove = null;    // (k, [dx, dy, dz]) when it is let go; without it nothing can be dragged
    this.onSelect = null;  // (k or null) a position was clicked, or the empty view
    this.onDelete = null;  // () the Delete key, with a position selected
    this.onView = null;    // (pane) another view was chosen from the list
    this.onNav = null;     // ('left' | 'right' | 'up' | 'down') an arrow of the camera view
    this.selected = null; this.active = null;
    const CAMERA = '<svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 7A1.5 1.5 0 0 1 4 5.5h2.2l1.2-2h5.2l1.2 2H16A1.5 1.5 0 0 1 17.5 7v7.5A1.5 1.5 0 0 1 16 16H4a1.5 1.5 0 0 1-1.5-1.5z"/><circle cx="10" cy="10.6" r="3"/></svg>';
    const tools = host.dataset.camtoggle ? `<button class="camtoggle" aria-pressed="false" title="${t('Camera view: what the selected camera sees')}" aria-label="${t('Camera view')}">${CAMERA}</button>` : '';
    this.home = view;  // the view the camera button goes back to
    host.innerHTML = `<canvas tabindex="0" aria-label="${t('3D preview')}"></canvas>${tools}<div class="camview" tabindex="0" hidden><div class="camzoom" title="${t('Scroll to zoom, drag to move, double-click for the whole picture')}"><img class="camimg" alt="${t('What the selected camera sees')}"><img class="detimg" alt="" hidden></div><div class="detleg" hidden></div><div class="cammsg"></div><div class="camcap"></div>
      <button class="cnav n" data-nav="up" title="${t('Previous camera position (arrow up)')}" aria-label="${t('Previous camera position')}">▲</button>
      <button class="cnav s" data-nav="down" title="${t('Next camera position (arrow down)')}" aria-label="${t('Next camera position')}">▼</button>
      <button class="cnav w" data-nav="left" title="${t('Previous view from this position (arrow left)')}" aria-label="${t('Previous view from this position')}">◀</button>
      <button class="cnav e" data-nav="right" title="${t('Next view from this position (arrow right)')}" aria-label="${t('Next view from this position')}">▶</button></div>
      <div class="pvload" hidden><span class="spin"></span><span class="pvload-t"></span></div><select class="pvview" title="${t('View direction')}">${VIEWS.map(([k, t]) => `<option value="${k}" ${k === view ? 'selected' : ''}>${t}</option>`).join('')}</select>`;
    this.cv = host.querySelector('canvas');
    const gl = this.gl = this.cv.getContext('webgl', { antialias: true });
    if (!gl) { host.innerHTML = `<div class="note pvmsg">${t('WebGL is not available in this browser.')}</div>`; return; }
    const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
    const pr = this.pr = gl.createProgram();
    gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); gl.linkProgram(pr); gl.useProgram(pr);
    this.loc = { p: gl.getAttribLocation(pr, 'p'), c: gl.getAttribLocation(pr, 'c'), m: gl.getUniformLocation(pr, 'm'),
      size: gl.getUniformLocation(pr, 'size'), round: gl.getUniformLocation(pr, 'round'),
      fade: gl.getUniformLocation(pr, 'fade'), bg: gl.getUniformLocation(pr, 'bg') };
    this.buf = { xyz: gl.createBuffer(), rgb: gl.createBuffer(), lines: gl.createBuffer(), fixed: gl.createBuffer(), pos: gl.createBuffer(), moved: gl.createBuffer(), picked: gl.createBuffer(), active: gl.createBuffer() };
    this.camEl = host.querySelector('.camview');
    host.querySelector('select').onchange = e => { this.setView(e.target.value); if (this.onView) this.onView(this); };
    const toggle = host.querySelector('.camtoggle');  // the camera view on and off
    if (toggle) toggle.onclick = () => { this.setView(this.view === 'camera' ? this.home : 'camera'); if (this.onView) this.onView(this); };
    this.camEl.querySelectorAll('[data-nav]').forEach(b => b.onclick = () => { if (this.onNav) this.onNav(b.dataset.nav); this.camEl.focus({ preventScroll: true }); });
    this.zoomEvents();
    this.events();
    this.ro = new ResizeObserver(() => this.draw()); this.ro.observe(host);
  }

  dispose() {
    if (this.ro) this.ro.disconnect();
    const ext = this.gl && this.gl.getExtension('WEBGL_lose_context');
    if (ext) ext.loseContext();
  }

  // the camera view covers the 3D view with a picture
  setView(view) {
    this.view = view;
    const cam = view === 'camera', toggle = this.host.querySelector('.camtoggle');
    if (!cam) this.home = view;
    this.host.querySelector('select').value = view;
    if (toggle) toggle.setAttribute('aria-pressed', String(cam));
    this.camEl.hidden = !cam;
    this.cv.style.visibility = cam ? 'hidden' : '';
    if (cam) this.camEl.focus({ preventScroll: true }); else this.fit();
  }

  // Zoom in the camera view: the wheel zooms about the cursor (up to 8x), a drag moves the zoomed
  // picture, a double-click shows the whole picture again. The picture and the detection colours
  // over it are one layer (.camzoom), so they stay together. Another view starts unzoomed.
  zoomEvents() {
    const el = this.camEl, layer = el.querySelector('.camzoom');
    this.zoom = { s: 1, x: 0, y: 0 };
    const apply = () => {
      const z = this.zoom;
      z.x = Math.min(0, Math.max(el.clientWidth * (1 - z.s), z.x));  // the picture always fills the view
      z.y = Math.min(0, Math.max(el.clientHeight * (1 - z.s), z.y));
      layer.style.transform = z.s === 1 ? '' : `translate(${z.x}px, ${z.y}px) scale(${z.s})`;
      layer.classList.toggle('zoomed', z.s > 1);
    };
    this.unzoom = () => { this.zoom = { s: 1, x: 0, y: 0 }; apply(); };
    el.addEventListener('wheel', e => {
      e.preventDefault();
      const r = el.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top, z = this.zoom;
      const s = Math.min(8, Math.max(1, z.s * Math.exp(-Math.sign(e.deltaY) * 0.2)));
      z.x = px - (px - z.x) * s / z.s; z.y = py - (py - z.y) * s / z.s; z.s = s;
      apply();
    }, { passive: false });
    let drag = null;
    layer.addEventListener('pointerdown', e => {
      if (e.button !== 0 || this.zoom.s === 1) return;
      drag = { x: e.clientX - this.zoom.x, y: e.clientY - this.zoom.y };
      layer.setPointerCapture(e.pointerId); layer.classList.add('panning'); e.preventDefault();
    });
    layer.addEventListener('pointermove', e => { if (drag) { this.zoom.x = e.clientX - drag.x; this.zoom.y = e.clientY - drag.y; apply(); } });
    const end = () => { drag = null; layer.classList.remove('panning'); };
    layer.addEventListener('pointerup', end); layer.addEventListener('pointercancel', end);
    layer.addEventListener('dblclick', () => this.unzoom());
  }

  // the camera view's picture (url), the line under it, or a message when there is nothing to show
  setCam({ url = null, caption = '', msg = '' }) {
    if (caption !== this.lastCaption) { this.lastCaption = caption; if (this.unzoom) this.unzoom(); }  // another view
    const img = this.camEl.querySelector('.camimg');
    if (url) img.src = url;
    img.hidden = !url && !img.src ? true : !!msg;
    this.camEl.querySelector('.cammsg').textContent = msg;
    this.camEl.querySelector('.camcap').textContent = caption;
  }

  // the detection colours over the camera view's picture: url of the colour picture (null: none shown),
  // legend [{name, color [r, g, b], text}], note: a line under them (or alone)
  setDet({ url = null, legend = [], note = '' }) {
    const img = this.camEl.querySelector('.detimg'), leg = this.camEl.querySelector('.detleg');
    if (url && img.getAttribute('src') !== url) img.src = url;
    img.hidden = !url;
    leg.hidden = !url && !note;
    leg.innerHTML = url || note ? legend.map(c => `<span><i style="background:rgb(${c.color.join(',')})"></i>${c.name} <b>${c.text}</b></span>`).join('')
      + (note ? `<span class="detnote">${note}</span>` : '') : '';
  }

  // single: one view per position (photos taken one per spot): only the left and right arrows,
  // and they step from camera to camera; otherwise left / right = views, up / down = positions
  setNav(single) {
    const q = d => this.camEl.querySelector(`[data-nav="${d}"]`);
    q('up').hidden = q('down').hidden = single;
    const tip = (b, title, label) => { b.title = title; b.setAttribute('aria-label', label); };
    if (single) {
      tip(q('left'), t('Previous camera (arrow left)'), t('Previous camera'));
      tip(q('right'), t('Next camera (arrow right)'), t('Next camera'));
    } else {
      tip(q('left'), t('Previous view from this position (arrow left)'), t('Previous view from this position'));
      tip(q('right'), t('Next view from this position (arrow right)'), t('Next view from this position'));
    }
  }

  // mark the view (its place in the cams list) the camera view shows: its tick is drawn long and white
  setActive(j) {
    if (!this.gl) return;
    this.active = j != null && 6 * j + 5 < this.cams.length ? j : null;
    this.upload(); this.draw();
  }

  basis() {
    if (this.view === 'top') return { r: [1, 0, 0], u: [0, 0, 1], f: [0, 1, 0] };
    const f = this.view === '3d' ? [Math.cos(this.pitch) * Math.cos(this.yaw), Math.sin(this.pitch), Math.cos(this.pitch) * Math.sin(this.yaw)] : FORWARD[this.view];
    const r = unit(cross(f, UP));
    return { r, u: cross(r, f), f };
  }

  setPoints(xyz, rgb, box) {
    const gl = this.gl; if (!gl) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.xyz); gl.bufferData(gl.ARRAY_BUFFER, xyz, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.rgb); gl.bufferData(gl.ARRAY_BUFFER, rgb, gl.STATIC_DRAW);
    this.n = xyz.length / 3; this.box = box; this.fit();
  }

  // new colours for the same points (one rgb per point), the view stays where it is
  setColors(rgb) {
    const gl = this.gl; if (!gl || rgb.length !== 3 * this.n) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.rgb); gl.bufferData(gl.ARRAY_BUFFER, rgb, gl.STATIC_DRAW);
    this.draw();
  }

  // cams: [cx, cy, cz, fx, fy, fz] per view. centers: [x, y, z] per position that stays put.
  // rig (virtual cameras): pos = [x, y, z] per position that can be dragged, camPos = the position
  // of each view (-1: none), moved = the positions already moved by hand. refit: frame them too.
  // locked (real cameras): the positions can be picked, not dragged or deleted.
  setCams(cams, centers, refit, rig = {}) {
    if (!this.gl) return;
    const b = this.box, extent = b ? Math.max(b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], b.hi[2] - b.lo[2]) : 100;
    this.len = Math.max(0.5, 0.03 * extent);
    this.cams = cams; this.fixed = new Float32Array(centers);
    this.pos = new Float32Array(rig.pos || []); this.camPos = rig.camPos || null; this.moved = new Set(rig.moved || []);
    this.locked = !!rig.locked;
    if (this.selected != null && 3 * this.selected + 2 >= this.pos.length) this.selected = null;
    this.lines = new Float32Array(cams.length);
    for (let i = 0; i < cams.length; i += 6) this.tick(i);
    this.upload();
    this.camBox = null;
    const all = [...this.fixed, ...this.pos];
    if (all.length) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < all.length; i++) { lo[i % 3] = Math.min(lo[i % 3], all[i]); hi[i % 3] = Math.max(hi[i % 3], all[i]); }
      this.camBox = { lo, hi };
    }
    if (refit) this.fit(); else this.draw();
  }

  // the tick of the view whose data starts at i: from its centre along its viewing direction
  tick(i) {
    const c = this.cams, l = this.lines;
    for (let k = 0; k < 3; k++) { l[i + k] = c[i + k]; l[i + 3 + k] = c[i + k] + this.len * c[i + 3 + k]; }
  }

  upload() {
    const gl = this.gl, put = (buf, data) => { gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW); };
    const moved = [];
    for (const k of this.moved) if (3 * k + 2 < this.pos.length) moved.push(this.pos[3 * k], this.pos[3 * k + 1], this.pos[3 * k + 2]);
    put(this.buf.lines, this.lines); put(this.buf.fixed, this.fixed); put(this.buf.pos, this.pos); put(this.buf.moved, new Float32Array(moved));
    this.nMoved = moved.length / 3;
    const k = this.selected;
    put(this.buf.picked, k == null ? new Float32Array(0) : this.pos.slice(3 * k, 3 * k + 3));
    const a = this.active != null && 6 * this.active + 5 < this.cams.length ? 6 * this.active : -1, c = this.cams;
    put(this.buf.active, a < 0 ? new Float32Array(0) : new Float32Array([c[a], c[a + 1], c[a + 2],
      c[a] + 3 * this.len * c[a + 3], c[a + 1] + 3 * this.len * c[a + 4], c[a + 2] + 3 * this.len * c[a + 5]]));
    this.hasActive = a >= 0;
  }

  // mark position k as the selected one (null: none)
  select(k) {
    if (!this.gl) return;
    this.selected = k != null && 3 * k + 2 < this.pos.length ? k : null;
    this.upload(); this.draw();
  }

  // cover the view with a spinner and a line of text while it loads (null: done)
  loading(text) {
    const el = this.host.querySelector('.pvload');
    if (!el) return;
    el.hidden = !text;
    el.querySelector('.pvload-t').textContent = text || '';
  }

  // put position k (and its views) at xyz
  movePos(k, xyz) {
    if (!this.gl || 3 * k + 2 >= this.pos.length) return;
    this.pos.set(xyz, 3 * k);
    if (this.camPos) for (let j = 0; j < this.camPos.length; j++) if (this.camPos[j] === k) { this.cams.set(xyz, 6 * j); this.tick(6 * j); }
    this.moved.add(k);
    this.upload(); this.draw();
  }

  // the position under the pointer (one that can be picked or dragged), or -1
  hit(e) {
    if (!(this.onMove || this.onSelect) || !this.pos.length) return -1;
    const rect = this.cv.getBoundingClientRect(), { r, u } = this.basis(), a = rect.width / rect.height;
    let best = -1, bestD = GRAB;
    for (let k = 0; k < this.pos.length / 3; k++) {
      const d = [this.pos[3 * k] - this.c[0], this.pos[3 * k + 1] - this.c[1], this.pos[3 * k + 2] - this.c[2]];
      const x = (dot(d, r) / (this.hh * a) + 1) / 2 * rect.width, y = (1 - dot(d, u) / this.hh) / 2 * rect.height;
      const dist = Math.hypot(x - (e.clientX - rect.left), y - (e.clientY - rect.top));
      if (dist < bestD) { best = k; bestD = dist; }
    }
    return best;
  }

  fit() {
    if (!this.box || this.view === 'camera') return this.draw();
    const lo = this.box.lo.slice(), hi = this.box.hi.slice();
    if (this.camBox) for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], this.camBox.lo[k]); hi[k] = Math.max(hi[k], this.camBox.hi[k]); }
    this.c = lo.map((x, k) => (x + hi[k]) / 2);
    const { r, u } = this.basis(), aspect = this.aspect();
    let wr = 0, wu = 0;
    for (let i = 0; i < 8; i++) {
      const d = [0, 1, 2].map(k => ((i >> k) & 1 ? hi[k] : lo[k]) - this.c[k]);
      wr = Math.max(wr, Math.abs(dot(d, r))); wu = Math.max(wu, Math.abs(dot(d, u)));
    }
    this.hh = 1.08 * Math.max(wu, wr / aspect, 1);
    this.depth = 4 * Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 10);
    this.draw();
  }

  aspect() { return Math.max(this.host.clientWidth, 1) / Math.max(this.host.clientHeight, 1); }

  events() {
    const cv = this.cv;
    let drag = null;
    cv.onpointerdown = e => {
      const k = e.button === 0 ? this.hit(e) : -1;
      drag = k >= 0 && this.onMove && !this.locked ? { x: e.clientX, y: e.clientY, far: 0, cam: k, from: [...this.pos.subarray(3 * k, 3 * k + 3)] }
        : { x: e.clientX, y: e.clientY, far: 0, turn: this.view === '3d' && !e.shiftKey && e.button === 0, pick: k >= 0 ? k : null };
      cv.setPointerCapture(e.pointerId);
      cv.focus({ preventScroll: true });
    };
    cv.onpointercancel = () => { drag = null; };
    cv.onpointerup = e => {
      if (!drag) return;
      const d = drag; drag = null;
      if (d.cam != null && d.far >= 3) {
        const now = this.pos.subarray(3 * d.cam, 3 * d.cam + 3);
        this.onMove(d.cam, d.from.map((x, i) => now[i] - x));
      } else if (d.far < 3 && e.button === 0 && this.onSelect) this.onSelect(d.cam ?? d.pick ?? null);  // a click
    };
    cv.onkeydown = e => {
      if ((e.key === 'Delete' || e.key === 'Backspace') && this.selected != null && this.onDelete && !this.locked) { e.preventDefault(); this.onDelete(); }
    };
    cv.onpointermove = e => {
      if (!drag) { cv.style.cursor = this.hit(e) >= 0 ? (this.locked || !this.onMove ? 'pointer' : 'move') : ''; return; }
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
      drag.far += Math.abs(dx) + Math.abs(dy);
      const k = 2 * this.hh / Math.max(this.host.clientHeight, 1), { r, u } = this.basis();
      if (drag.cam != null) {  // within the plane of this view: along its right and up, never its depth
        drag.px = (drag.px || 0) + dx; drag.py = (drag.py || 0) + dy;
        if (drag.far < 3) return;  // a click, not a drag yet
        const xyz = [0, 1, 2].map(i => drag.from[i] + r[i] * drag.px * k - u[i] * drag.py * k);
        this.movePos(drag.cam, xyz);
        if (this.onDrag) this.onDrag(drag.cam, xyz);
      } else if (drag.turn) {
        this.yaw += dx * 0.008; this.pitch = Math.min(1.55, Math.max(-0.3, this.pitch + dy * 0.008));
        this.draw();
      } else {
        this.c = this.c.map((x, i) => x - r[i] * dx * k + u[i] * dy * k);
        this.draw();
      }
    };
    cv.oncontextmenu = e => e.preventDefault();
    cv.ondblclick = e => { if (this.hit(e) < 0) this.fit(); };
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      const rect = cv.getBoundingClientRect(), s = Math.exp(Math.sign(e.deltaY) * 0.18), { r, u } = this.basis();
      // keep the point under the cursor where it is
      const px = ((e.clientX - rect.left) / rect.width * 2 - 1) * this.hh * this.aspect(), py = (1 - (e.clientY - rect.top) / rect.height * 2) * this.hh;
      this.c = this.c.map((x, i) => x + (r[i] * px + u[i] * py) * (1 - s));
      this.hh = Math.min(1e5, Math.max(0.5, this.hh * s));
      this.draw();
    }, { passive: false });
  }

  // how bright the points are drawn: 1 = their own colours, lower = toward the background
  setFade(f) { this.fade = f; this.draw(); }

  draw() {
    const gl = this.gl; if (!gl || this.view === 'camera') return;
    const dpr = window.devicePixelRatio || 1, w = Math.round(this.host.clientWidth * dpr), h = Math.round(this.host.clientHeight * dpr);
    if (!w || !h) return;
    if (this.cv.width !== w || this.cv.height !== h) { this.cv.width = w; this.cv.height = h; }
    gl.viewport(0, 0, w, h);
    gl.clearColor(...BG, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniform3f(this.loc.bg, ...BG);
    const { r, u, f } = this.basis(), a = w / h, sx = 1 / (this.hh * a), sy = 1 / this.hh, sz = 1 / this.depth, c = this.c;
    gl.uniformMatrix4fv(this.loc.m, false, new Float32Array([
      r[0] * sx, u[0] * sy, f[0] * sz, 0, r[1] * sx, u[1] * sy, f[1] * sz, 0, r[2] * sx, u[2] * sy, f[2] * sz, 0,
      -dot(c, r) * sx, -dot(c, u) * sy, -dot(c, f) * sz, 1]));
    const L = this.loc;
    gl.enableVertexAttribArray(L.p);
    if (this.n) {
      gl.enable(gl.DEPTH_TEST);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.xyz); gl.vertexAttribPointer(L.p, 3, gl.FLOAT, false, 0, 0);
      gl.enableVertexAttribArray(L.c);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.rgb); gl.vertexAttribPointer(L.c, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.uniform1f(L.size, 1.6 * dpr); gl.uniform1f(L.round, 0); gl.uniform1f(L.fade, this.fade ?? 1);
      gl.drawArrays(gl.POINTS, 0, this.n);
    }
    gl.uniform1f(L.fade, 1);
    gl.disable(gl.DEPTH_TEST); gl.disableVertexAttribArray(L.c);  // cameras always on top, in one colour
    if (this.lines.length) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.lines); gl.vertexAttribPointer(L.p, 3, gl.FLOAT, false, 0, 0);
      gl.uniform1f(L.round, 0);
      gl.vertexAttrib3f(L.c, ...CAM); gl.drawArrays(gl.LINES, 0, this.lines.length / 3);
    }
    const dots = (buf, n, color, size) => {
      if (!n) return;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf); gl.vertexAttribPointer(L.p, 3, gl.FLOAT, false, 0, 0);
      gl.uniform1f(L.round, 1);
      gl.vertexAttrib3f(L.c, ...INK); gl.uniform1f(L.size, (size + 2.5) * dpr); gl.drawArrays(gl.POINTS, 0, n);
      gl.vertexAttrib3f(L.c, ...color); gl.uniform1f(L.size, size * dpr); gl.drawArrays(gl.POINTS, 0, n);
    };
    dots(this.buf.fixed, this.fixed.length / 3, CAM, 5.5);
    dots(this.buf.pos, this.pos.length / 3, CAM, this.onMove && !this.locked ? 7 : 5.5);
    dots(this.buf.moved, this.nMoved, MOVED, 7);  // moved by hand
    dots(this.buf.picked, this.selected == null ? 0 : 1, PICKED, 10);  // selected
    if (this.hasActive) {  // the view the camera view shows
      gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.active); gl.vertexAttribPointer(L.p, 3, gl.FLOAT, false, 0, 0);
      gl.uniform1f(L.round, 0); gl.vertexAttrib3f(L.c, ...PICKED); gl.drawArrays(gl.LINES, 0, 2);
    }
  }
}
