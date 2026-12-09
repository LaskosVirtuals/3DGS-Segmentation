// Class-layer splat viewer: one gsplat entity per class (real colours) plus one per class
// in class colours; the checkboxes toggle entity.enabled. Data: data/layers.json + *.sog.
import * as pc from 'playcanvas';
import { CameraControls } from './lib/camera-controls.mjs';

const canvas = document.getElementById('c');
const device = await pc.createGraphicsDevice(canvas, { deviceTypes: ['webgl2'], antialias: false });
device.maxPixelRatio = Math.min(window.devicePixelRatio, 2);

const opts = new pc.AppOptions();
opts.graphicsDevice = device;
opts.componentSystems = [pc.CameraComponentSystem, pc.ScriptComponentSystem, pc.GSplatComponentSystem];
opts.resourceHandlers = [pc.TextureHandler, pc.GSplatHandler];  // SOG data is stored as WebP textures
const app = new pc.AppBase(canvas);
app.init(opts);
app.setCanvasFillMode(pc.FILLMODE_FILL_WINDOW);
app.setCanvasResolution(pc.RESOLUTION_AUTO);
window.addEventListener('resize', () => app.resizeCanvas());
app.start();

const meta = await (await fetch('data/layers.json')).json();
document.getElementById('title').textContent = meta.title;
document.getElementById('subtitle').textContent = meta.subtitle;

// Panel language: ?lang=fi in the address (the pipeline UI opens the viewer in its own language), else
// layers.json "lang" (scripts/make_compare_viewer.py --lang fi), else English.
const LANG = new URLSearchParams(location.search).get('lang') || meta.lang || 'en';
const STR = {
    fi: {
        output: 'Vaihtoehto', counted: 'Lasketut kohteet', boxes: 'Näytä laatikot', colour: 'Väritä luokittain',
        cams: 'Näytä kamerat', camSize: 'Kameroiden koko', speed: 'Liikenopeus', all: 'Kaikki päälle', none: 'Kaikki pois',
        home: 'Alkunäkymä', controls: 'Ohjaimet', menuHide: 'Piilota', menuShow: 'Valikko', loading: 'ladataan', loadingRun: 'Ladataan', loadFailed: 'Lataus ei onnistunut. Lataa sivu uudelleen.', mb: 'Mt', hide: 'Piilota', prev: 'edellinen kohde', next: 'seuraava kohde',
        keys: '<dt>W A S D, Q E</dt><dd>liiku</dd><dt>Rulla</dt><dd>eteen / taakse</dd><dt>Oikea painike + rulla</dt><dd>liikenopeus</dd><dt>Shift / Ctrl</dt><dd>nopea / hidas</dd>' +
            '<dt>Veto</dt><dd>kierrä kiertopisteen ympäri</dd><dt>Oikea kaksoisnapsautus</dt><dd>aseta kiertopiste</dd><dt>Oikea veto</dt><dd>katso ympärille</dd>' +
            '<dt>Shift + veto, keskipainike</dt><dd>siirrä</dd><dt>Alt + rulla</dt><dd>zoomaa</dd><dt>M</dt><dd>piilota / näytä valikko</dd><dt>1–9</dt><dd>vaihda vaihtoehtoa</dd>',
    },
};
const CLASS_NAMES = {
    fi: { unknown: 'tuntematon', vegetation: 'kasvillisuus', vehicle: 'ajoneuvo', sky: 'taivas', ground: 'maa', building: 'rakennus',
          road: 'tie', water: 'vesi', person: 'ihminen', other: 'muu' },
};
const T = (key, en) => (STR[LANG] && STR[LANG][key]) || en;
const className = n => (CLASS_NAMES[LANG] && CLASS_NAMES[LANG][n]) || n.replaceAll('_', ' ');
const num = n => n.toLocaleString(LANG === 'fi' ? 'fi-FI' : undefined);
document.documentElement.lang = LANG;
for (const el of document.querySelectorAll('[data-t]')) el.textContent = T(el.dataset.t, el.textContent);
if (STR[LANG] && STR[LANG].keys) document.getElementById('keys').innerHTML = STR[LANG].keys;

// The menu folds to its title row (button or M). It starts folded on a phone, where it covers half the screen.
const panel = document.getElementById('panel');
const menuToggle = document.getElementById('menuToggle');
const menuKey = 'viewer-menu-closed';
function setMenu(closed, remember = true) {
    panel.classList.toggle('closed', closed);
    menuToggle.textContent = closed ? T('menuShow', 'Menu') : T('menuHide', 'Hide');
    menuToggle.setAttribute('aria-expanded', String(!closed));
    if (remember) try { localStorage.setItem(menuKey, closed ? '1' : '0'); } catch (e) { /* storage blocked */ }
}
let menuClosed = matchMedia('(max-width: 600px)').matches;
try { const m = localStorage.getItem(menuKey); if (m) menuClosed = m === '1'; } catch (e) { /* storage blocked */ }
setMenu(menuClosed, false);
menuToggle.addEventListener('click', () => setMenu(!panel.classList.contains('closed')));
window.addEventListener('keydown', ev => {
    if (ev.key.toLowerCase() !== 'm' || ev.ctrlKey || ev.metaKey || ev.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(ev.target.tagName) && ev.target.type !== 'checkbox' && ev.target.type !== 'range') return;
    setMenu(!panel.classList.contains('closed'));
});

// COLMAP frame is y-down; rotate the whole scene 180 deg about Z to make it y-up.
const scene = new pc.Entity('scene');
scene.setLocalEulerAngles(0, 0, 180);
app.root.addChild(scene);
const toViewer = p => new pc.Vec3(-p[0], -p[1], p[2]);

const camera = new pc.Entity('camera');
camera.addComponent('camera', { fov: 75, nearClip: 0.05, farClip: 2000, clearColor: new pc.Color(0.06, 0.07, 0.08) });
camera.addComponent('script');
app.root.addChild(camera);
const start = toViewer(meta.start.position);
const focus = toViewer(meta.start.focus);
camera.setPosition(start);
const controls = camera.script.create(CameraControls, { properties: { focusPoint: focus } });

// WASD speed: slider (log scale), or the wheel with the right mouse button held; shift = 3x, ctrl = 1/4.
// The wheel alone moves the camera forward and back, a step that follows the speed. Alt + wheel zooms.
// Default from the start view's distance to its focus, so big scenes start fast.
const SPEED_MIN = 0.5, SPEED_MAX = 500;
const speedKey = `viewer-speed:${meta.title}`;
const slider = document.getElementById('speed');
const speedOut = document.getElementById('speedValue');
let speed = Math.min(SPEED_MAX, Math.max(SPEED_MIN, start.distance(focus) / 3));
try { const s = parseFloat(localStorage.getItem(speedKey)); if (s > 0) speed = s; } catch (e) { /* storage blocked */ }
const toSlider = s => Math.log(s / SPEED_MIN) / Math.log(SPEED_MAX / SPEED_MIN);
function setSpeed(s) {
    speed = Math.min(SPEED_MAX, Math.max(SPEED_MIN, s));
    controls.moveSpeed = speed; controls.moveFastSpeed = speed * 3; controls.moveSlowSpeed = speed / 4;
    slider.value = toSlider(speed);
    speedOut.textContent = speed < 10 ? speed.toFixed(1) : Math.round(speed);
    try { localStorage.setItem(speedKey, String(speed)); } catch (e) { /* storage blocked */ }
}
slider.addEventListener('input', () => setSpeed(SPEED_MIN * (SPEED_MAX / SPEED_MIN) ** slider.value));
window.addEventListener('wheel', ev => {
    if (ev.target !== canvas || ev.altKey) return;  // alt + wheel: the controls zoom as before
    ev.preventDefault(); ev.stopPropagation();
    const notch = -Math.sign(ev.deltaY);
    if (ev.buttons & 2) setSpeed(speed * 1.2 ** notch);
    else { travel += notch * speed * 0.35 * (ev.shiftKey ? 3 : ev.ctrlKey ? 0.25 : 1); pivotStale = true; }
}, { capture: true, passive: false });
// wheel travel is eased over a few frames; the focus point moves along, so the view direction stays
let travel = 0;
const step = new pc.Vec3();
app.on('update', dt => {
    if (Math.abs(travel) < 1e-3) { travel = 0; return; }
    const d = travel * (1 - Math.exp(-dt * 14));
    travel -= d;
    const reach = Math.max(1, camera.getPosition().distance(controls.focusPoint));
    const pos = camera.getPosition().clone().add(step.copy(camera.forward).mulScalar(d));
    camera.setPosition(pos);
    controls.focusPoint = pos.clone().add(step.copy(camera.forward).mulScalar(reach));
});
setSpeed(speed);

// One run (layers.json: layers + counts), or several outputs of the same splat to compare
// (layers.json: runs = [{label, info, dir, layers, counts}], scripts/make_compare_viewer.py).
// Classes are toggled by name, so a class stays hidden when switching to another output.
const runs = meta.runs || [{ label: '', info: '', dir: '', layers: meta.layers, counts: meta.counts || {} }];
const compare = runs.length > 1;
let active = 0;
let colorMode = false;  // real colours first; "Colour by class" shows the labels
document.getElementById('colorMode').checked = colorMode;

// Files are downloaded here (not by the engine) so the progress bar can count the bytes.
// Hosted copies may split files over the host's size limit (scripts/publish_viewer.py: layers.json
// "parts" = {path: count}); <path>.part0..n are joined into one blob. dl = this file's byte counter.
const parts = meta.parts || {};
async function download(url, dl) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: ${res.status}`);
    const len = Number(res.headers.get('Content-Length'));
    if (len) dl.want += len; else dl.known = false;
    if (!res.body) {
        const buf = await res.arrayBuffer();
        dl.got += buf.byteLength; showProgress();
        return buf;
    }
    const reader = res.body.getReader(), chunks = [];
    for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        dl.got += value.length; showProgress();
    }
    return new Blob(chunks);
}
async function source(url, dl) {
    const n = parts[url];
    const blobs = await Promise.all(n ? Array.from({ length: n }, (_, i) => download(`${url}.part${i}`, dl)) : [download(url, dl)]);
    return { url: URL.createObjectURL(new Blob(blobs)), filename: url.split('/').pop() };
}

async function load(url, name, dl) {
    const file = await source(url, dl);
    return new Promise((resolve, reject) => {
        const asset = new pc.Asset(name, 'gsplat', file);
        asset.once('load', () => {
            URL.revokeObjectURL(file.url);
            const e = new pc.Entity(name);
            e.centres = (asset.resource && asset.resource.centers) || null;  // splat centres, for picking the orbit point
            e.addComponent('gsplat', { asset });
            e.enabled = false;
            scene.addChild(e);
            resolve(e);
        });
        asset.once('error', reject);
        app.assets.add(asset);
        app.assets.load(asset);
    });
}

// class rows: one per class name over all runs, in the first run's order
const list = document.getElementById('layers');
const classes = [];
for (const r of runs) {
    for (const L of r.layers) {
        if (classes.some(c => c.name === L.name)) continue;
        const row = document.createElement('label');
        row.className = 'row';
        row.innerHTML = `<input type="checkbox" checked><span class="sw" style="background:${L.color}"></span>` +
            `<span class="name">${className(L.name)}</span><span class="count"></span><span class="state"></span>`;
        list.appendChild(row);
        const c = { name: L.name, checkbox: row.querySelector('input'), count: row.querySelector('.count'), state: row.querySelector('.state') };
        c.checkbox.addEventListener('change', apply);
        classes.push(c);
    }
}
const classOf = name => classes.find(c => c.name === name);
for (const r of runs) r.layers = r.layers.map(L => ({ ...L, cls: classOf(L.name) }));

function apply() {
    runs.forEach((r, k) => {
        for (const l of r.layers) {
            const on = k === active && l.cls.checkbox.checked;
            if (l.rgb) l.rgb.enabled = on && !colorMode;
            if (l.col) l.col.enabled = on && colorMode;
        }
    });
}

function showRunState() {
    const r = runs[active];
    for (const c of classes) {
        const l = r.layers.find(x => x.cls === c);
        c.count.textContent = l ? num(l.count) : '0';
        c.state.textContent = l && !(colorMode ? l.col : l.rgb) ? T('loading', 'loading') : '';
    }
    runs.forEach((x, k) => { if (x.row) x.row.classList.toggle('on', k === active); });
    showProgress();
}

// Progress of the output on screen, in the colours shown: layers done, plus the bytes of those arriving.
const loader = document.getElementById('loader');
let failed = false, loadNow = () => {};  // loadNow: set where loading starts, at the end
function showProgress() {
    if (failed) return;
    const r = runs[active], pass = colorMode ? 'col' : 'rgb';
    const done = r.layers.filter(l => l[pass]).length, total = r.layers.length;
    loader.hidden = done === total;
    if (loader.hidden) return;
    let frac = done, got = 0;
    for (const l of r.layers) {
        const d = l.dl && l.dl[pass];
        if (d) got += d.got;
        if (l[pass] || !d) continue;
        if (d.known && d.want) frac += Math.min(1, d.got / d.want) * 0.9;  // the rest is unpacking
    }
    document.getElementById('loaderBar').style.width = `${frac / total * 100}%`;
    document.getElementById('loaderText').textContent = [
        `${T('loadingRun', 'Loading')}${r.label ? ' ' + r.label : ''}`, `${done} / ${total}`,
        ...(got ? [`${num(Math.round(got / 1e6))} ${T('mb', 'MB')}`] : []),
    ].join(' · ');
}

// output switcher (compare viewers only): click or keys 1..n
if (compare) {
    document.getElementById('runsBox').hidden = false;
    runs.forEach((r, k) => {
        const row = document.createElement('button');
        row.className = 'rrow';
        row.innerHTML = `<span class="key">${k + 1}</span><span><b>${r.label}</b><small>${r.info || ''}</small></span>`;
        row.onclick = () => setRun(k);
        document.getElementById('runs').appendChild(row);
        r.row = row;
    });
    window.addEventListener('keydown', ev => {
        if (ev.target.tagName === 'INPUT' && ev.target.type !== 'checkbox' && ev.target.type !== 'range') return;
        const k = parseInt(ev.key, 10) - 1;
        if (k >= 0 && k < runs.length) setRun(k);
    });
}

function setRun(k) {
    active = k;
    loadNow(); apply(); showRunState(); renderCounts(); setupStrip(); camsInfo();
}

// classes marked `strip` in the run's class table (layers.json from older runs: vegetation + vehicle)
const isStrip = l => l.strip ?? (l.name === 'vegetation' || l.name === 'vehicle');
const stripBtn = document.getElementById('noVeg');
const setAll = pred => { for (const c of classes) c.checkbox.checked = pred(c); apply(); };
function setupStrip() {
    const stripped = new Set(runs[active].layers.filter(isStrip).map(l => l.name));
    stripBtn.hidden = !stripped.size;
    stripBtn.textContent = `${T('hide', 'Hide')} ${[...stripped].map(className).join(' + ')}`;
    stripBtn.onclick = () => setAll(c => !stripped.has(c.name));
}
document.getElementById('colorMode').addEventListener('change', (ev) => { colorMode = ev.target.checked; loadNow(); apply(); showRunState(); });
document.getElementById('all').onclick = () => setAll(() => true);
document.getElementById('none').onclick = () => setAll(() => false);
document.getElementById('home').onclick = () => { camera.setPosition(start); controls.focusPoint = focus; pivotStale = true; };

// Orbit point. A left drag orbits about a point on the view's centre line, as far ahead as it last
// was. After moving away (keys, wheel, looking around) that can be a point close to the camera, and
// orbiting about it looks like turning on the spot. The start view has the same trouble: its point
// is a fixed distance ahead, in the air. So when a left drag starts at the start view or after a
// move, the point is first put on the surface the centre of the view looks at (the view itself stays).
// A right double-click puts it on the surface under the cursor: the view turns to face that point.
// Picking is done here, on a thinned copy of each layer's splat centres: the nearest depth along
// the ray where several centres lie close together within a narrow cone (not a lone floater).
const PICK_MAX = 500000;  // centres kept per layer
let pivotStale = true;    // the orbit point is not on a surface: at the start (a fixed distance ahead), after a move
let mark = null;          // {p, until}: the orbit point just set, shown for a moment
function pickPoints(entity) {
    const c = entity.centres;
    if (!c) return null;
    const n = c.length / 3, every = Math.max(1, Math.ceil(n / PICK_MAX));
    if (every === 1) return c;
    const out = new Float32Array(Math.ceil(n / every) * 3);
    for (let i = 0, j = 0; i < n; i += every, j += 3) { out[j] = c[3 * i]; out[j + 1] = c[3 * i + 1]; out[j + 2] = c[3 * i + 2]; }
    return out;
}
// distance along the ray (world origin and unit direction) to the surface, or null; px = cone radius in pixels
function pick(origin, dir, px) {
    // the ray in the scene's frame (the scene entity is turned 180 degrees about Z: x and y flip)
    const ox = -origin.x, oy = -origin.y, oz = origin.z, dx = -dir.x, dy = -dir.y, dz = dir.z;
    const perPx = Math.tan(camera.camera.fov * Math.PI / 360) / (canvas.clientHeight / 2);
    const WIDEN = [1, 2, 4], widest = (px * WIDEN[2] * perPx) ** 2;
    const ts = [], rs = [];
    for (const l of runs[active].layers) {
        const p = l.pts;
        if (!p || !l.cls.checkbox.checked) continue;  // hidden classes are not in the way
        for (let i = 0; i < p.length; i += 3) {
            const vx = p[i] - ox, vy = p[i + 1] - oy, vz = p[i + 2] - oz, t = vx * dx + vy * dy + vz * dz;
            if (t < 0.2) continue;
            const q = (vx * vx + vy * vy + vz * vz - t * t) / (t * t);  // tan^2 of the angle off the ray
            if (q < widest) { ts.push(t); rs.push(q); }
        }
    }
    for (const w of WIDEN) {  // a narrow cone first; wider only where it finds too little
        const lim = (px * w * perPx) ** 2;
        const near = ts.filter((t, i) => rs[i] < lim).sort((a, b) => a - b);
        const need = Math.min(6, Math.max(3, near.length >> 3));
        for (let i = 0; i + need <= near.length; i++) {
            if (near[i + need - 1] <= near[i] * 1.04 + 0.3) return near[i + (need >> 1)];
        }
    }
    return null;
}
const pointAt = (origin, dir, t) => origin.clone().add(dir.clone().mulScalar(t));
function orbitPointUnder(ev) {
    const rect = canvas.getBoundingClientRect(), eye = camera.getPosition().clone();
    const far = camera.camera.screenToWorld(ev.clientX - rect.left, ev.clientY - rect.top, 100, new pc.Vec3());
    const dir = far.sub(eye).normalize(), t = pick(eye, dir, 5);
    return t == null ? null : pointAt(eye, dir, t);
}
let lastRight = null, picked = null;
canvas.addEventListener('pointerdown', ev => {
    if (ev.pointerType !== 'mouse') return;
    if (ev.button === 0 && pivotStale && !ev.shiftKey) {
        const eye = camera.getPosition().clone(), dir = camera.forward.clone(), t = pick(eye, dir, 8);
        if (t != null) { controls.focusPoint = pointAt(eye, dir, t); pivotStale = false; }  // nothing there (sky, still loading): try at the next drag
    } else if (ev.button === 2) {
        pivotStale = true;  // a right drag looks around
        const now = performance.now();
        const again = lastRight && now - lastRight.t < 450 && Math.hypot(ev.clientX - lastRight.x, ev.clientY - lastRight.y) < 10;
        lastRight = again ? null : { t: now, x: ev.clientX, y: ev.clientY };
        if (again) picked = orbitPointUnder(ev);
    }
});
canvas.addEventListener('pointerup', ev => {
    if (ev.button !== 2 || !picked) return;
    const p = picked; picked = null;
    let frames = 2;  // once the controls have seen the button go up: a press would end the turn at once
    const go = () => {
        if (--frames) return;
        app.off('update', go);
        controls.look(p);
        pivotStale = false;
        mark = { p, until: performance.now() + 2500 };
    };
    app.on('update', go);
});
const MARK = new pc.Color(1, 1, 1);
app.on('update', () => {
    if (!mark) return;
    if (performance.now() > mark.until) { mark = null; return; }
    const s = Math.max(0.05, camera.getPosition().distance(mark.p) * 0.025), pts = [];
    for (const [x, y, z] of [[1, 0, 0], [0, 1, 0], [0, 0, 1]]) {
        pts.push(new pc.Vec3(mark.p.x - x * s, mark.p.y - y * s, mark.p.z - z * s), new pc.Vec3(mark.p.x + x * s, mark.p.y + y * s, mark.p.z + z * s));
    }
    app.drawLines(pts, pts.map(() => MARK), false);
});
// Moving with the keys: the orbit point is out of date. And a key held when the window loses focus
// never gets its key-up: let go of the movement keys then, or the camera drifts and every drag looks around.
const MOVE_KEYS = ['KeyW', 'KeyA', 'KeyS', 'KeyD', 'KeyQ', 'KeyE', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];
window.addEventListener('keydown', ev => { if (MOVE_KEYS.includes(ev.code)) pivotStale = true; });
window.addEventListener('blur', () => {
    for (const code of [...MOVE_KEYS, 'ShiftLeft', 'ShiftRight', 'ControlLeft', 'ControlRight']) window.dispatchEvent(new KeyboardEvent('keyup', { code }));
});

// Object counts (scripts/count_objects.py): count per class, boxes, fly from object to object.
// Box = [cx, cy, cz, sx, sy, sz, estimate] in the splat's frame (estimate > 1: touching
// objects counted from their footprint). Boxes are drawn on top, in the class colour.
let countRows = [];
const EDGES = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]];
const showBoxes = document.getElementById('showBoxes');
let current = null;  // {r, i}: the object flown to, drawn in magenta
const toColor = css => { const m = /rgb\((\d+),(\d+),(\d+)\)/.exec(css || ''); return m ? new pc.Color(m[1] / 255, m[2] / 255, m[3] / 255) : new pc.Color(1, 1, 1); };

function renderCounts() {
    const box = document.getElementById('counts');
    box.innerHTML = ''; countRows = []; current = null;
    for (const [name, c] of Object.entries(runs[active].counts || {})) {
        const layer = runs[active].layers.find(l => l.name === name);
        const row = document.createElement('div');
        row.className = 'crow';
        row.innerHTML = `<span class="sw" style="background:${layer ? layer.color : '#888'}"></span><span class="name">${className(name)}</span>` +
            `<span class="n">${num(c.count)}</span><span class="at"></span><button title="${T('prev', 'previous object')}">◀</button><button title="${T('next', 'next object')}">▶</button>`;
        box.appendChild(row);
        const r = { name, c, row, col: toColor(layer && layer.color), cls: classOf(name), at: -1, label: row.querySelector('.at') };
        const [prev, next] = row.querySelectorAll('button');
        prev.onclick = () => flyTo(r, r.at <= 0 ? c.boxes.length - 1 : r.at - 1);
        next.onclick = () => flyTo(r, (r.at + 1) % c.boxes.length);
        if (!c.boxes.length) { prev.disabled = next.disabled = true; }
        countRows.push(r);
    }
    document.getElementById('countsBox').hidden = !countRows.length;
}

function flyTo(r, i) {
    r.at = i; current = { r, i };
    const b = r.c.boxes[i];
    // a box that holds several touching objects (estimate > 1) says so: "7 / 93 ×2"
    for (const o of countRows) o.label.textContent = o === r ? `${i + 1} / ${o.c.boxes.length}${b[6] > 1 ? ' ×' + b[6] : ''}` : '';
    const centre = toViewer(b);
    const span = Math.max(b[3], b[4], b[5], 4);
    // keep the current horizontal viewing direction, look down at ~45 degrees from 2.5x the object size
    const dir = camera.getPosition().clone().sub(centre); dir.y = 0;
    if (dir.length() < 1e-3) dir.set(0, 0, 1);
    dir.normalize().mulScalar(span * 2.5); dir.y = span * 2.5;
    camera.setPosition(centre.clone().add(dir));
    controls.focusPoint = centre;
    pivotStale = false;
    showBoxes.checked = true;
}

const corner = new pc.Vec3();
const worldOf = (b, k) => { corner.set(b[0] + (k & 1 ? 0.5 : -0.5) * b[3], b[1] + (k & 2 ? 0.5 : -0.5) * b[4], b[2] + (k & 4 ? 0.5 : -0.5) * b[5]);
    return toViewer([corner.x, corner.y, corner.z]); };
const CURRENT = new pc.Color(0.88, 0.38, 0.62);  // magenta, the viewer's accent
app.on('update', () => {
    if (!showBoxes.checked) return;
    const pos = [], cols = [];
    for (const r of countRows) {
        if (r.cls && !r.cls.checkbox.checked) continue;  // boxes follow the class toggles
        r.c.boxes.forEach((b, i) => {
            const cs = Array.from({ length: 8 }, (_, k) => worldOf(b, k));
            const c = current && current.r === r && current.i === i ? CURRENT : r.col;
            for (const [p, q] of EDGES) { pos.push(cs[p], cs[q]); cols.push(c, c); }
        });
    }
    if (pos.length) app.drawLines(pos, cols, false);
});

// Cameras the active output was labelled from (scripts/make_compare_viewer.py): a frustum per
// camera (centre + 4 image corners) and, for real poses, the flight route in name order. Frusta
// keep about the same size on screen (world size grows with the distance from the eye, never
// below 0.5 m), and the route is drawn 3 lines wide, so both read from near and far.
const showCams = document.getElementById('showCams');
const camSize = document.getElementById('camSize');
const FRUSTUM = new pc.Color(1.0, 0.84, 0.1), ROUTE = new pc.Color(1.0, 0.93, 0.5);
const EDGES5 = [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]];
function camGeo(r) {
    if (r.camGeo) return r.camGeo;
    const depth = r.cameras.depth || 4;
    const cams = [], segs = [];
    for (const set of r.cameras.sets) {
        const f = set.frusta;
        for (let i = 0; i < f.length; i += 15) {
            const c = toViewer(f.slice(i, i + 3));
            const dirs = [1, 2, 3, 4].map(k => toViewer(f.slice(i + 3 * k, i + 3 * k + 3)).sub(c).mulScalar(1 / depth));
            cams.push({ c, dirs, pts: [c, ...dirs.map(() => new pc.Vec3())] });
        }
        for (const route of set.routes) {
            for (let i = 3; i < route.length; i += 3) {
                segs.push({ a: toViewer(route.slice(i - 3, i)), b: toViewer(route.slice(i, i + 3)), pts: [0, 1, 2, 3].map(() => new pc.Vec3()) });
            }
        }
    }
    const pos = [], cols = [];
    for (const k of cams) for (const [p, q] of EDGES5) { pos.push(k.pts[p], k.pts[q]); cols.push(FRUSTUM, FRUSTUM); }
    for (const sg of segs) { pos.push(sg.a, sg.b, sg.pts[0], sg.pts[1], sg.pts[2], sg.pts[3]); for (let j = 0; j < 6; j++) cols.push(ROUTE); }
    return (r.camGeo = { cams, segs, pos, cols });
}
function camsInfo() {
    const cams = runs[active].cameras;
    document.getElementById('camsRow').hidden = !cams;
    document.getElementById('camSizeRow').hidden = !cams || !showCams.checked;
    if (cams) document.getElementById('camsCount').textContent = num(cams.sets.reduce((n, s) => n + s.frusta.length / 15, 0));
}
showCams.addEventListener('change', camsInfo);
const eye = new pc.Vec3(), along = new pc.Vec3(), side = new pc.Vec3();
app.on('update', () => {
    const r = runs[active];
    if (!showCams.checked || !r.cameras) return;
    const g = camGeo(r);
    eye.copy(camera.getPosition());
    const k = 0.03 * 4 ** (camSize.value * 2 - 1);  // slider: 1/4x .. 4x; middle = 3 % of the distance
    for (const c of g.cams) {
        const s = Math.max(0.5, c.c.distance(eye) * k);
        for (let j = 0; j < 4; j++) c.pts[j + 1].copy(c.dirs[j]).mulScalar(s).add(c.c);
    }
    for (const sg of g.segs) {
        // two extra lines beside the segment, offset across it by ~1.5 px at the segment's distance
        along.sub2(sg.b, sg.a); side.sub2(sg.a, eye); side.cross(along, side).normalize();
        const w = sg.a.distance(eye) * 0.0018;
        sg.pts[0].copy(side).mulScalar(w).add(sg.a); sg.pts[1].copy(side).mulScalar(w).add(sg.b);
        sg.pts[2].copy(side).mulScalar(-w).add(sg.a); sg.pts[3].copy(side).mulScalar(-w).add(sg.b);
    }
    if (g.pos.length) app.drawLines(g.pos, g.cols, false);
});

setupStrip(); renderCounts(); showRunState(); camsInfo();
window.viewer = { app, camera, scene, runs, classes };  // for debugging from the browser console

// Loading: all layers of one output in one colour mode are fetched at the same time. The output on
// screen in the colours shown goes first, then the other outputs, then the other colours. Switching
// output or colours mid-load starts that group at once, next to the one already arriving.
function fail(err) {
    console.error(err);
    failed = true;
    loader.hidden = false;
    loader.classList.add('failed');
    document.getElementById('loaderText').textContent = T('loadFailed', 'Loading failed. Reload the page.');
}
function loadGroup(k, pass) {
    const r = runs[k];
    return Promise.all(r.layers.filter(l => !(l.dl && l.dl[pass])).map(async l => {
        const d = (l.dl ||= {})[pass] = { got: 0, want: 0, known: true };
        l[pass] = await load(r.dir + 'data/' + (pass === 'rgb' ? l.file : l.color_file), `${r.dir}${l.name} ${pass}`, d);
        if (!l.pts) l.pts = pickPoints(l[pass]);
        apply(); showRunState();
    }));
}
function nextGroup() {
    for (const pass of colorMode ? ['col', 'rgb'] : ['rgb', 'col']) {
        for (const k of [active, ...runs.keys()]) {
            if (runs[k].layers.some(l => !(l.dl && l.dl[pass]))) return [k, pass];
        }
    }
    return null;
}
loadNow = () => { if (!failed) loadGroup(active, colorMode ? 'col' : 'rgb').catch(fail); };
try {
    for (let g; (g = nextGroup());) await loadGroup(...g);
} catch (err) {
    fail(err);
}
