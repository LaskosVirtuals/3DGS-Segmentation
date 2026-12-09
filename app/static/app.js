// Pipeline UI: projects, setup (inputs, mask capture, classes), run (job queue, export, live log), results.
import { Pane, boxOf } from '/static/preview.js';
import { drawRig } from '/static/rigview.js';
import { t, tn, num, dec, getLang, setLang, translatePage, LANGS } from '/static/i18n.js';

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const hex = c => '#' + c.map(x => Math.round(x * 255).toString(16).padStart(2, '0')).join('');
const rgb = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16) / 255);
const base = p => String(p).split(/[\\/]/).pop();
const dirname = p => String(p).replace(/[\\/][^\\/]*$/, '');
const clean = s => s.trim().replace(/^"|"$/g, '');
const SPLAT = /\.(ply|sog)$/i;  // splats the pipeline takes: 3DGS .ply, or PlayCanvas .sog (unpacked to a .ply)

// The server is on this PC. When it does not answer (stopped, or being restarted), the top bar says
// so and requests fail with that message, not with the browser's "Failed to fetch".
const NO_SERVER = t('the app on this PC is not answering');
function setOffline(off) {
  const el = $('#offline'); if (el) el.hidden = !off;
}

async function api(path, method = 'GET', body) {
  let r;
  try { r = await fetch(path, { method, headers: body ? { 'Content-Type': 'application/json' } : {}, body: body ? JSON.stringify(body) : undefined }); }
  catch (e) { setOffline(true); throw new Error(NO_SERVER); }
  setOffline(false);
  const d = await r.json().catch(() => ({ error: r.statusText }));
  // a request the server does not know: the page is newer than the server that was started
  if (r.status === 404 && d.error === 'not found') throw new Error(t('The app running on this PC is older than this page: start it again (app\\start.bat).'));
  if (!r.ok) throw new Error(d.error || r.statusText);
  return d;
}

// S.ply: which splat of the project's queue the class band, the preview and the results show
const S = { state: null, proj: null, tab: 'setup', ply: 0, checks: null, job: null, jobSince: 0, log: [], results: null, saveTimer: null, err: '' };
// What runs follows from the inputs given (pipeline.mode_of on the server).
const IMAGE_EXT = ['.jpg', '.jpeg', '.png', '.tif', '.tiff'];
const isCsv = p => /\.csv$/i.test(p || '');
const isImage = n => IMAGE_EXT.some(e => n.toLowerCase().endsWith(e));
const RUNNABLE = ['photos_rs', 'photos_colmap', 'campath_colmap', 'ply'];
// ---------------------------------------------------------------------------------------- state
async function refresh() {
  S.state = await api('/api/state');
  renderSide(); renderGpu();
  const active = S.proj && S.state.jobs.find(j => j.project === S.proj.id && ['queued', 'running'].includes(j.status));
  if (active && (!S.job || S.job.id !== active.id)) { S.job = active; S.jobSince = 0; S.log = []; pollJob(); }
}

function renderGpu() {
  const g = S.state.gpu, el = $('#gpu');
  el.innerHTML = g ? `<span>${esc(g.name.replace('NVIDIA GeForce ', ''))}</span><span>${dec(g.used_gb, 1)} / ${g.total_gb.toFixed(0)} ${t('GB')}</span><span>${t('{n} % busy', { n: g.util })}</span>` : t('GPU: nvidia-smi not found');
  el.title = t('GPU memory in use by all programs (the GPU is shared with other tools)');
}

// The side panel is the queue: every project with an indicator of where it stands.
const STATUS = { empty: t('no splat yet'), new: t('not run yet'), done: t('done'), error: t('the last run failed'), queued: t('waiting to run'), running: t('running') };
const statusOf = p => {
  const j = S.state.jobs.find(j => j.project === p.id && ['queued', 'running'].includes(j.status));
  return j ? j.status : p.status;
};

function renderSide() {
  const el = $('#projects'), list = S.state.projects;
  const sig = JSON.stringify([S.proj && S.proj.id, list.map(p => [p.id, p.name, p.where, statusOf(p), p.missing])]);
  if (sig !== S.sideSig) {  // redrawn only when something changed: the list is refreshed every few seconds
    S.sideSig = sig;
    const top = el.scrollTop;
    el.innerHTML = list.length ? '' : `<div class="muted note">${t('No projects yet.')}</div>`;
    for (const p of list) {
      const d = document.createElement('div'), st = statusOf(p);
      d.className = 'pitem' + (S.proj && S.proj.id === p.id ? ' on' : '');
      d.innerHTML = `<span class="pdot s-${st}" role="img" title="${STATUS[st]}" aria-label="${STATUS[st]}"></span>
        <div class="ptext"><div class="pname">${esc(p.name)}${p.missing ? ' <span class="err">' + t('(folder missing)') + '</span>' : ''}</div>
        <div class="small" title="${esc(p.where || p.folder)}">${st === 'running' || st === 'queued' || st === 'error' ? `<b class="s-${st}">${STATUS[st]}</b> · ` : ''}${esc(p.where || p.folder)}</div></div>`;
      d.onclick = () => openProject(p.id);
      el.appendChild(d);
    }
    el.scrollTop = top;
  }
  const n = list.filter(p => statusOf(p) === 'new').length, b = $('#runQueue');
  b.disabled = !n; b.textContent = n ? t('Run queue ({n})', { n }) : t('Run queue');
  b.title = n ? tn(n, 'Run the project not run yet', 'Run the {n} projects not run yet, one after the other, top to bottom')
    : t('Every project with a splat has run (or its last run failed: open it to run it again)');
}

async function runQueue() {
  const note = $('#queueNote');
  if (S.saveTimer) await saveNow();
  try {
    const r = await api('/api/queue/run', 'POST', {});
    note.textContent = [r.started.length ? tn(r.started.length, 'Queued 1 project.', 'Queued {n} projects.') : t('Nothing to run.'),
      ...r.skipped.map(s => t('Not run, {name}: {why}.', { name: s.name, why: s.why }))].join(' ');
  } catch (e) { note.textContent = e.message; }
  refresh();
}

async function openProject(id) {
  if (S.proj && S.saveTimer) await saveNow();
  S.proj = await api(`/api/projects/${id}`);
  S.ply = 0; S.checks = null; S.results = null; S.job = null; S.log = []; S.err = '';
  try { localStorage.setItem('seg-ui:last', id); } catch (e) { /* storage blocked */ }
  await refresh();
  showSettings(false);  // a project opened from the list is shown
  render();
}

// The page keeps editing one project object: a save takes over only what the server works out
// (the handlers of the page hold on to the object and its classes).
// Saves go to the server one after the other (several parts of the page ask for one at the same
// moment), each with the project as it is when its turn comes.
let saving = Promise.resolve();
function saveNow() {
  clearTimeout(S.saveTimer); S.saveTimer = null;
  const p = S.proj;
  if (!p) return Promise.resolve();
  saving = saving.then(async () => {
    try {
      const d = await api(`/api/projects/${p.id}`, 'PUT', p);
      p.mode = d.mode; p.slots = d.slots; p.updated = d.updated;
      S.err = '';
    } catch (e) { S.err = e.message; }
    const el = $('#saveErr'); if (el && S.proj === p) el.textContent = S.err;
  });
  return saving;
}

function save() {
  clearTimeout(S.saveTimer);
  S.saveTimer = setTimeout(saveNow, 400);
  pvDetShow();  // a test detection is of the settings it was made with
}

// ---------------------------------------------------------------------------------------- main view
function render() {
  const p = S.proj, m = $('#main');
  if (!p) return;
  pvDispose();
  const tabs = [['setup', t('Setup')], ['run', t('Process')], ['results', t('Results')]];
  m.innerHTML = `<div class="main-inner">
    <div class="tabbar"><div class="tabbar-in">
      <div class="tabs">${tabs.map(([k, t], i) => `<button class="tab${S.tab === k ? ' on' : ''}" data-tab="${k}"><span class="n">${i + 1}</span>${t}</button>`).join('')}</div>
      <button id="forget" class="ghost quiet" title="${t('Remove from this list; the folder and its files stay')}">${t('Remove from list')}</button>
    </div></div>
    <div id="saveErr" class="err">${esc(S.err)}</div>
    <div id="tab"></div></div>`;
  m.querySelectorAll('.tab').forEach(b => b.onclick = () => goTab(b.dataset.tab));
  showName();
  $('#pname').onchange = async ev => { p.name = ev.target.value.trim() || p.name; ev.target.value = p.name; await saveNow(); refresh(); };
  $('#forget').onclick = async () => {
    if (!confirm(t('Remove "{name}" from the list? Its folder and files are not deleted.', { name: p.name }))) return;
    await api(`/api/projects/${p.id}/forget`, 'POST', {}); S.proj = null; showName();
    $('#main').innerHTML = `<div class="empty"><h2>${t('No project open')}</h2><p class="muted">${t('Pick a project on the left or create a new one.')}</p></div>`; refresh();
  };
  ({ setup: renderSetup, run: renderRun, results: renderResults })[S.tab]($('#tab'));
}

// where a project's files are: next to its splats
const whereOf = p => p.inputs.plys[0] ? dirname(p.inputs.plys[0]) : t('no splat yet');

// the open project's name in the top bar (click to rename); where its files are is its tooltip
function showName() {
  const n = $('#pname'), p = S.proj;
  n.hidden = !p;
  if (!p) return;
  if (document.activeElement !== n) n.value = p.name;
  n.title = `${t('Project name (click to rename)')}\n${whereOf(p)}`;
}

// add splats to the queue; the first one names a new project (which has that name in either language)
function addPlys(paths) {
  const p = S.proj, i = p.inputs;
  const fresh = paths.map(clean).filter(x => x && !i.plys.includes(x));
  if (!fresh.length) return;
  i.plys.push(...fresh);
  if (['New project', 'Uusi projekti'].includes(p.name)) { p.name = base(fresh[0]).replace(SPLAT, ''); $('#pname').value = p.name; }
  inputsChanged();
}

async function goTab(tab) {
  if (S.saveTimer) await saveNow();
  S.tab = tab; render();
  $('#main').scrollTop = 0;
}

function modeOf(p) {  // same rule as pipeline.mode_of
  const { photos, cameras } = p.inputs;
  if (photos && cameras) return isCsv(cameras) ? 'photos_rs' : 'photos_colmap';
  if (photos) return 'photos_no_cameras';
  if (cameras) return isCsv(cameras) ? 'campath_rs' : 'campath_colmap';
  return 'ply';
}

// ---------------------------------------------------------------------------------------- setup
function renderSetup(el) {
  el.innerHTML = `
    <section id="inputsBox"></section>
    <h3>${t('Segmentations')}</h3>
    <section id="classesBox"></section>
    <h3>${t('Camera placements')}</h3>
    <section class="card fullwide" id="captureBox"></section>
    <div class="nextrow"><span class="note" id="nextNote"></span><button class="primary" id="next">${t('Next: Process')}</button></div>`;
  renderInputs(); renderCapture(); renderClasses($('#classesBox'));
  $('#next').onclick = () => goTab('run');
  autoCheck();
}

const DROP_ICON = '<svg class="dropicon" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M24 6v23"/><path d="M14.5 20.5 24 30l9.5-9.5"/><path d="M7 31v7a3 3 0 0 0 3 3h28a3 3 0 0 0 3-3v-7"/></svg>';
const FOLDER_ICON = '<svg viewBox="0 0 20 20" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true"><path d="M2.5 6v8.5A1.5 1.5 0 0 0 4 16h12a1.5 1.5 0 0 0 1.5-1.5v-6A1.5 1.5 0 0 0 16 7h-6L8 4.5H4A1.5 1.5 0 0 0 2.5 6z"/></svg>';

function renderInputs() {
  const el = $('#inputsBox'), p = S.proj, i = p.inputs;
  if (!el) return;
  const clear = k => i[k] ? `<button data-clear="${k}" class="ghost danger" title="${t('Clear')}">✕</button>` : '';
  el.innerHTML = `
    <div class="inputs2">
      <div class="drop big${i.plys.length ? ' filled' : ''}" data-drop="ply">
        <div class="row"><span class="ttl">${t('Splats (.ply, .sog)')}</span><span class="spacer"></span><button data-pick="ply">${t('Add files…')}</button></div>
        <ol class="files">${i.plys.map((f, k) => `<li><div class="frow"><span class="fname" title="${esc(f)}">${esc(base(f))}</span>
          <button class="ghost danger" data-rm="${k}" title="${t('Take out of the queue (the file stays where it is)')}">✕</button></div><div class="msg" data-msg="ply:${k}"></div></li>`).join('')}</ol>
        <div class="dropzone">${DROP_ICON}
          <div class="dz-t">${t('Drop .ply or .sog files here')}</div>
          <div class="note">${t('Drag them from File Explorer. Several files make a queue: they run one after the other with the same settings.')}</div>
          <input type="text" data-add="ply" placeholder="${t('or paste a path and press Enter')}">
        </div>
        <div class="msg" data-msg="plys"></div><div class="note" data-up="ply"></div>
      </div>
      <div class="stackcol">
        <div class="drop${i.cameras ? ' filled' : ''}" data-drop="cameras">
          <div class="row"><span class="ttl">${t('Camera path')}</span><span class="note">${t('optional')}</span><span class="spacer"></span><button data-pick="cameras">${t('Choose file…')}</button></div>
          <div class="note">${t('RealityScan .csv, or COLMAP cameras + images (.bin or .txt)')}</div>
          <div class="pathrow"><input type="text" data-in="cameras" value="${esc(i.cameras || '')}" placeholder="${t('drop the file or the COLMAP folder here, or paste a path')}">${clear('cameras')}</div>
          <div class="msg" data-msg="cameras"></div>
          ${isCsv(i.cameras) ? `<div class="sub">
            <div class="row"><span class="ttl2">${t('Sparse point cloud (.ply)')}</span><span class="spacer"></span><button data-pick="rs_sparse">${t('Choose file…')}</button></div>
            <div class="note">${t('Needed with a RealityScan CSV: its sparse cloud export, which lines the cameras up with the splat.')}</div>
            <div class="pathrow"><input type="text" data-in="rs_sparse" value="${esc(i.rs_sparse || '')}" placeholder="${t('drop it here with the CSV, or paste a path')}"></div>
            <div class="msg" data-msg="rs_sparse"></div></div>` : ''}
          <div class="note" data-up="cameras"></div>
        </div>
        <div class="drop${i.photos ? ' filled' : ''}" data-drop="photos">
          <div class="row"><span class="ttl">${t('Original images')}</span><span class="note">${t('optional')}</span><span class="spacer"></span><button data-pick="photos">${t('Choose folder…')}</button></div>
          <div class="note">${t('The photos the splat was made from (a folder), used with the camera path. SAM 3 then labels the real photos: about 10 points more accurate than from the splat alone.')}</div>
          <div class="pathrow"><input type="text" data-in="photos" value="${esc(i.photos || '')}" placeholder="${t('drop the folder here, or paste a path')}">${clear('photos')}</div>
          <div class="msg" data-msg="photos"></div><div class="note" data-up="photos"></div>
        </div>
      </div>
    </div>
    <div class="checkrow"><span class="note" id="checkSum"></span><div class="msg" data-msg="mode"></div><div class="msg" data-msg="sam3_checkpoint"></div><div class="msg" data-msg="folder"></div></div>`;

  el.querySelectorAll('[data-in]').forEach(inp => inp.onchange = () => { i[inp.dataset.in] = clean(inp.value); inputsChanged(); });
  const add = $('[data-add]', el);
  add.onchange = () => addPlys([add.value]);
  el.querySelectorAll('[data-rm]').forEach(b => b.onclick = () => {
    i.plys.splice(+b.dataset.rm, 1);
    if (S.ply >= i.plys.length) S.ply = 0;
    S.results = null; inputsChanged();
  });
  el.querySelectorAll('[data-clear]').forEach(b => b.onclick = () => { i[b.dataset.clear] = ''; inputsChanged(); });
  el.querySelectorAll('[data-pick]').forEach(b => b.onclick = async () => {
    const k = b.dataset.pick, start = i[k] || i.cameras || i.photos || i.plys[i.plys.length - 1] || '';
    if (k === 'ply') {
      const got = await pick('files', t('Choose the splats (.ply or .sog)'), i.plys[i.plys.length - 1] || '', '.ply,.sog');
      if (got && got.length) addPlys(got);
      return;
    }
    const got = k === 'photos' ? await pick('dir', t('Choose the folder of the original images'), start)
      : k === 'cameras' ? await pick('file', t('Choose the camera path: RealityScan CSV or COLMAP cameras file'), start, '.csv,.bin,.txt')
      : await pick('file', t('Choose the RealityScan sparse point cloud'), start, '.ply');
    if (got) { i[k] = got; inputsChanged(); }
  });
  el.querySelectorAll('[data-drop]').forEach(zone => {
    zone.ondragover = ev => { ev.preventDefault(); zone.classList.add('over'); };
    zone.ondragleave = () => zone.classList.remove('over');
    zone.ondrop = async ev => {
      ev.preventDefault(); zone.classList.remove('over');
      const key = zone.dataset.drop, status = () => $(`[data-up="${key}"]`);
      const say = t => { const s = status(); if (s) s.textContent = t; };
      try { await dropInto(key, ev.dataTransfer, say); } catch (e) { say(t('Drop failed: {msg}', { msg: e.message })); }
    };
  });
  if (S.checks) showChecks();
}

// An input changed: what runs, the adjustments and the preview follow, and the inputs are checked again.
function inputsChanged() {
  S.checks = null;
  showName();
  renderInputs(); renderAdjust(); autoCheck().then(refresh); pvRefresh(true);
}

// Windows file/folder dialog, opened by the server on this PC (a browser cannot give file paths).
async function pick(kind, title, start = '', ext = '') {
  document.body.classList.add('picking');
  try { return (await api('/api/pick', 'POST', { kind, title, start, ext })).path; }
  catch (e) { alert(e.message); return null; }
  finally { document.body.classList.remove('picking'); }
}

// Dropped files and folders are used where they are. The browser gives a dropped item's name, size
// and date but not its place on disk, so the server finds it (pipeline.locate).
// What was dropped, as the server needs it to find it on this PC: [{name, dir, size, mtime, sample}].
// The entries must be taken from the drop before anything is awaited.
function droppedItems(dt) {
  const entries = [...dt.items].map(it => it.webkitGetAsEntry && it.webkitGetAsEntry()).filter(Boolean);
  const plain = entries.length ? [] : [...dt.files];  // drops without directory entries: plain files only
  const fileOf = e => new Promise((ok, bad) => e.file(ok, bad));
  return (async () => {
    const items = [];
    for (const e of entries) {
      if (e.isFile) { const f = await fileOf(e); items.push({ name: f.name, size: f.size, mtime: f.lastModified, dir: false }); }
      else if (e.isDirectory) {  // a folder: a few of its files tell it apart from other folders of that name
        const batch = await new Promise((ok, bad) => e.createReader().readEntries(ok, bad)), sample = [];
        for (const c of batch.filter(c => c.isFile).slice(0, 5)) sample.push({ rel: c.name, size: (await fileOf(c)).size });
        items.push({ name: e.name, dir: true, sample });
      }
    }
    for (const f of plain) items.push({ name: f.name, size: f.size, mtime: f.lastModified, dir: false });
    return items;
  })();
}
const lostNames = lost => lost.map(it => '"' + it.name + '"').join(', ');
const NOT_FOUND = lost => t('Could not find {names} on this PC (the browser does not say where a dropped file is). Drag it from a File Explorer window, or use the Add files… button.', { names: lostNames(lost) });

// Splats dropped on the queue: a project for each, named after its file.
async function dropOnQueue(dt) {
  const note = $('#queueNote'), wait = droppedItems(dt);
  note.textContent = t('Finding the dropped files on this PC…');
  try {
    const use = (await wait).filter(it => !it.dir && SPLAT.test(it.name));
    if (!use.length) { note.textContent = t('Drop .ply or .sog files here: a project is made for each.'); return; }
    const { paths } = await api('/api/locate', 'POST', { items: use, near: S.proj ? S.proj.inputs.plys : [] });
    const found = paths.filter(Boolean), lost = use.filter((it, k) => !paths[k]);
    if (S.saveTimer) await saveNow();
    let first = null;
    for (const ply of found) { const p = await api('/api/projects', 'POST', { ply }); first = first || p.id; }
    note.textContent = [found.length ? tn(found.length, 'Added 1 project.', 'Added {n} projects.') : '', lost.length ? NOT_FOUND(lost) : ''].filter(Boolean).join(' ');
    if (first) { S.tab = 'setup'; await openProject(first); } else refresh();
  } catch (e) { note.textContent = t('Drop failed: {msg}', { msg: e.message }); }
}

async function dropInto(key, dt, say) {
  const wait = droppedItems(dt);  // before any await
  const p = S.proj, i = p.inputs;
  say(t('Finding the dropped files on this PC…'));
  const items = await wait;
  const [want, expected] = {
    ply: [it => !it.dir && SPLAT.test(it.name), t('.ply or .sog files')],
    cameras: [it => it.dir || /\.(csv|bin|txt|ply)$/i.test(it.name), t('a RealityScan .csv (and its sparse .ply), or a COLMAP folder or its cameras file')],
    photos: [it => it.dir || isImage(it.name), t('the folder of photos')],
  }[key];
  const use = items.filter(want);
  if (!use.length) { say(t('Nothing to use in the drop: expected {what}.', { what: expected })); return; }
  const { paths } = await api('/api/locate', 'POST', { items: use, near: [...i.plys, i.cameras, i.photos].filter(Boolean) });
  if (S.proj !== p) return;
  use.forEach((it, k) => { it.path = paths[k]; });
  const found = use.filter(it => it.path), lost = use.filter(it => !it.path);
  const first = re => found.find(it => !it.dir && re.test(it.name));
  if (key === 'ply') addPlys(found.map(it => it.path));
  else {
    const dir = found.find(it => it.dir);
    if (key === 'cameras') {
      const cam = first(/\.csv$/i) || first(/^cameras\.(bin|txt)$/i) || first(/^(images|points3D)\.(bin|txt)$/i) || dir, sparse = first(/\.ply$/i);
      if (cam) i.cameras = cam.path;
      if (sparse && isCsv(i.cameras)) i.rs_sparse = sparse.path;
    } else if (dir) i.photos = dir.path;
    else if (found.length) i.photos = dirname(found[0].path);
    if (found.length) inputsChanged();
  }
  say(lost.length ? t('Could not find {names} on this PC (the browser does not say where a dropped file is). Drag it from a File Explorer window, or use the button above.', { names: lostNames(lost) }) : '');
}

// The inputs are checked whenever they change (and when the page opens): no button.
let checkSeq = 0;
async function autoCheck() {
  const p = S.proj, seq = ++checkSeq;
  const sum = $('#checkSum'); if (sum) { sum.textContent = t('checking the inputs…'); sum.className = 'note'; }
  await saveNow();
  try {
    const c = await api(`/api/projects/${p.id}/check`, 'POST', {});
    if (S.proj !== p || seq !== checkSeq) return;
    S.checks = c;
  } catch (e) { if (sum && seq === checkSeq) sum.textContent = t('check failed: {msg}', { msg: e.message }); return; }
  showChecks();
}

function showChecks() {
  if (!S.checks) return;
  document.querySelectorAll('[data-msg]').forEach(m => { m.textContent = ''; m.className = 'msg'; });
  for (const c of S.checks) {
    if (c.ok && ['mode', 'sam3_checkpoint', 'folder'].includes(c.field)) continue;  // only problems: what runs is under the project's title
    const m = document.querySelector(`[data-msg="${c.field === 'ply' ? 'ply:' + c.index : c.field}"]`);
    if (!m) continue;
    m.textContent = (m.textContent ? m.textContent + '; ' : '') + c.msg;
    if (!m.classList.contains('bad')) m.className = 'msg ' + (c.ok ? 'ok' : 'bad');
  }
  const bad = S.checks.filter(c => !c.ok).length;
  for (const id of ['#checkSum', '#nextNote']) {
    const el = $(id); if (!el) continue;
    el.textContent = bad ? tn(bad, '1 problem to fix in the inputs', '{n} problems to fix in the inputs') : '';
    el.className = 'note ' + (bad ? 'bad' : 'ok');
  }
}

// ---------------------------------------------------------------------------------------- camera placements
// Presets: where SAM 3 looks from and how votes are decided. Aerial is the default.
const PRESETS = {
  aerial: { title: t('Aerial') },
  street: { title: t('Street level') },
};
const MAX_TIP = t('The most camera positions to place. Positions are spread over the scene, at least the distance apart, until the scene is covered or this many are placed. More positions: more views for SAM 3, and a longer run.');
// drag: what one step of dragging the field sideways changes (finer than the arrows' step)
const ADJUST = {
  aerial: [
    { k: 'height', label: t('Height above ground'), unit: 'm', min: 10, max: 400, step: 5, drag: 1, tip: t('How high above the ground the cameras are.') },
    { k: 'spacing', label: t('Distance between positions'), unit: 'm', min: 5, max: 300, step: 5, drag: 1, tip: t('The least distance between two camera positions. Smaller: more positions, up to the maximum.') },
    { k: 'max_pos', label: t('Maximum positions'), unit: '', min: 1, max: 400, step: 1, drag: 1, tip: MAX_TIP },
    { k: 'down', label: t('Tilt below the horizon'), unit: '°', min: 5, max: 85, step: 5, drag: 1, tip: t('How far down the 8 side views of each position look.') },
    { k: 'horizon_deg', label: t('Horizon tilt'), unit: '°', min: 0, max: 30, step: 1, drag: 1, tip: t('Each position also has 8 views that look almost level, so the sky and the distant trees are seen: this is how far below the horizon they look. The views tilted down never reach the horizon.') },
  ],
  street: [
    { k: 'eye', label: t('Camera height'), unit: 'm', min: 0.5, max: 10, step: 0.1, drag: 0.05, tip: t('How high above the ground the cameras are.') },
    { k: 'street_spacing', label: t('Distance between positions'), unit: 'm', min: 1, max: 50, step: 0.5, drag: 0.1, tip: t('The least distance between two camera positions. Smaller: more positions, up to the maximum.') },
    { k: 'street_max_pos', label: t('Maximum positions'), unit: '', min: 1, max: 400, step: 1, drag: 1, tip: MAX_TIP },
  ],
};

// Number fields change by dragging: hold the left button on the field or its label and drag
// left or right. One step per SCRUB_PX pixels, Shift = five times slower; a plain click still
// puts the cursor in the field for typing.
const SCRUB_PX = 6;
function scrub(input, handle, step) {
  const dec = (String(step).split('.')[1] || '').length;
  for (const el of [input, handle]) {
    if (!el) continue;
    el.classList.add('scrub');
    el.addEventListener('pointerdown', e => {
      if (e.button !== 0) return;
      const v0 = +input.value || 0, min = input.min === '' ? -Infinity : +input.min, max = input.max === '' ? Infinity : +input.max;
      let on = false, travel = 0, last = e.clientX;
      const move = ev => {
        travel += (ev.clientX - last) * (ev.shiftKey ? 0.2 : 1); last = ev.clientX;
        if (!on && Math.abs(travel) < 4) return;
        if (!on) { on = true; document.body.classList.add('scrubbing'); input.blur(); const sel = getSelection(); if (sel) sel.removeAllRanges(); }
        const text = Math.min(max, Math.max(min, v0 + Math.round(travel / SCRUB_PX) * step)).toFixed(dec);
        if (text !== input.value) { input.value = text; input.dispatchEvent(new Event('input', { bubbles: true })); }
      };
      const up = () => {
        for (const t of ['pointermove', 'pointerup', 'pointercancel']) window.removeEventListener(t, t === 'pointermove' ? move : up);
        document.body.classList.remove('scrubbing');
        if (on) input.dispatchEvent(new Event('change', { bubbles: true }));
      };
      window.addEventListener('pointermove', move); window.addEventListener('pointerup', up); window.addEventListener('pointercancel', up);
    });
  }
}

function renderCapture() {
  const el = $('#captureBox'), p = S.proj;
  el.innerHTML = `
    <div class="captop">
      <div class="capleft">
        <div class="row"><span class="lab muted">${t('Preset')}</span>
          <div class="seg2" role="radiogroup" aria-label="${t('Capture preset')}">${Object.entries(PRESETS).map(([k, d]) =>
            `<button role="radio" data-scene="${k}" aria-checked="${p.scene === k}" class="${p.scene === k ? 'on' : ''}">${d.title}</button>`).join('')}</div>
          </div>
        <div id="adjust"></div>
      </div>
      <figure class="rigbox" id="rigBox" title="${t('The views of one camera position, seen from the side and a little from above')}">
        <svg id="rig" role="img" aria-label="${t('The views of one camera position')}"></svg>
        <figcaption class="riglegend" id="rigLegend"></figcaption>
      </figure>
    </div>
    <div class="pv" id="pv">
      <div class="pvhead"><b>${t('3D preview')}</b></div>
      <div class="row pvbar"><select id="pvPly" title="${t('Which splat of the queue to show')}"></select><span class="note" id="pvStatus"></span>
        <span class="spacer"></span>
        <button id="pvDelete" class="danger" hidden title="${t('Delete the selected camera position (Delete key)')}">${t('Delete camera')}</button>
        <button id="pvReset" class="ghost" hidden title="${t('Bring back the deleted cameras and put the moved ones back where the settings place them')}">${t('Reset cameras')}</button>
        <label class="pvfade" title="${t('How bright the points are: dim them to see the cameras better')}">${t('Points')}
          <input type="range" id="pvFade" min="0.1" max="1" step="0.05" value="${PV.fade}" aria-label="${t('Brightness of the points')}"></label></div>
      <div class="panes" id="panes"><div class="pane" data-view="left" data-camtoggle="1"></div>
        <div class="pvsplit" id="pvSplit" role="separator" aria-orientation="vertical" tabindex="0"
          title="${t('Drag to change the sizes of the two views; double-click: equal')}" aria-label="${t('Sizes of the two views')}"></div>
        <div class="pane" data-view="top"></div></div>
    </div>
    <div class="sens" id="sensBox"></div>`;
  el.querySelectorAll('[data-scene]').forEach(b => b.onclick = () => {
    p.scene = b.dataset.scene;
    p.virtual.rig = p.scene;
    el.querySelectorAll('[data-scene]').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-checked', x === b); });
    pvSelect(null); save(); renderAdjust(); pvCams();
  });
  $('#pvFade').oninput = ev => { PV.fade = +ev.target.value; store('seg-ui:points', PV.fade); if (PV.panes) PV.panes.forEach(x => x.setFade(PV.fade)); };
  $('#pvDelete').onclick = pvDelete;
  $('#pvReset').onclick = () => {
    const ply = p.inputs.plys[S.ply], rig = p.virtual.rig;
    for (const key of ['moved', 'removed']) if (p[key] && p[key][ply]) delete p[key][ply][rig];
    pvSelect(null); save(); pvCams(0);
  };
  $('#pvPly').onchange = ev => { S.ply = +ev.target.value; S.results = null; pvSelect(null); pvRefresh(true); };
  renderAdjust();
  renderSensitivity();
  pvSplit();
  pvRefresh(true);
}

// The divider between the two 3D views: dragged sideways it shares the width between them (kept in
// the browser); a double-click makes them equal again, the arrow keys move it a step.
function pvSplit() {
  const panes = $('#panes'), bar = $('#pvSplit');
  const set = f => {
    f = Math.min(0.85, Math.max(0.15, f));
    panes.style.setProperty('--split-a', `${f}fr`); panes.style.setProperty('--split-b', `${1 - f}fr`);
    return f;
  };
  let f = set(+stored('seg-ui:pvsplit') || 0.5);
  const keep = () => store('seg-ui:pvsplit', f.toFixed(3));
  bar.onpointerdown = e => { if (e.button !== 0) return; bar.setPointerCapture(e.pointerId); bar.classList.add('on'); e.preventDefault(); };
  bar.onpointermove = e => {
    if (!bar.classList.contains('on')) return;
    const r = panes.getBoundingClientRect();
    f = set((e.clientX - r.left) / r.width);
  };
  bar.onpointerup = bar.onpointercancel = () => { if (bar.classList.contains('on')) { bar.classList.remove('on'); keep(); } };
  bar.ondblclick = () => { f = set(0.5); keep(); };
  bar.onkeydown = e => {
    const d = { ArrowLeft: -0.05, ArrowRight: 0.05 }[e.key];
    if (!d) return;
    e.preventDefault(); e.stopPropagation();  // not the camera view's arrows
    f = set(f + d); keep();
  };
}

function renderAdjust() {
  const el = $('#adjust'), p = S.proj;
  if (!el) return;
  const v = p.virtual, L = p.lift, mode = modeOf(p), street = p.scene === 'street';
  const sel = $('#pvPly');
  sel.innerHTML = p.inputs.plys.map((f, k) => `<option value="${k}" ${k === S.ply ? 'selected' : ''}>${esc(base(f))}</option>`).join('');
  sel.hidden = p.inputs.plys.length < 2;
  if (mode === 'ply') {
    const field = d => `<label title="${esc(d.tip)} ${t('Drag sideways to change it.')}"><span>${d.label}${d.unit ? ` (${d.unit})` : ''}</span>
        <input type="number" data-v="${d.k}" value="${v[d.k]}" min="${d.min}" max="${d.max}" step="${d.step}"></label>`;
    el.innerHTML = `<div class="adjust">${ADJUST[p.scene].filter(d => !d.when).map(field).join('')}
      ${street ? `<label class="check wide"><input type="checkbox" id="ring" ${v.ring ? 'checked' : ''}> ${t('Raised ring: 16 more views from 25 m up, around the scene')}</label>` : ''}
      </div><div class="note wide">${t('Positions are spread over the scene, at least the distance apart, until it is covered or the maximum is reached. Drag a number sideways to change it (Shift: slower).')} <span id="rigSum"></span></div>`;
    el.querySelectorAll('[data-v]').forEach(inp => {
      const d = ADJUST[p.scene].find(a => a.k === inp.dataset.v);
      inp.oninput = () => {
        const x = +inp.value;
        if (!inp.value || !(x >= d.min && x <= d.max)) return;  // while typing: wait for a usable number
        v[d.k] = x; save(); rigDraw(); pvCams();
      };
      scrub(inp, inp.previousElementSibling, d.drag);
    });
    const ring = $('#ring', el); if (ring) ring.onchange = () => { v.ring = ring.checked; save(); pvCams(); };
  } else {
    const from = mode === 'campath_colmap' ? t('The splat is rendered from the real camera positions at this size.') : t('The photos are scaled to this size for SAM 3.');
    el.innerHTML = `<div class="adjust"><label><span>${t('Working resolution (long side, px)')}</span>
        <select id="size">${[960, 1440, 1920].map(s => `<option ${L.size === s ? 'selected' : ''}>${s}</option>`).join('')}</select></label></div>
      <div class="note">${RUNNABLE.includes(mode) ? from + ' ' + t('1920 was used for Maunula; lower is faster. The cameras are the real ones: there are none to place.') : esc(S.state.modes[mode])}</div>`;
    $('#size', el).onchange = e => { L.size = +e.target.value; save(); };
  }
  rigDraw();
}

// ---------------------------------------------------------------------------------------- 3D preview
// Open unless the user closed it. Opening reads the splat on the server (seconds; up to a minute for a very large file the first time).
// ids: the position index of each draggable position shown; sel: the selected one (its place in ids).
// data: the cameras last placed (server reply); view: which view of the selected position the camera view shows
const PV = { panes: null, key: null, seq: 0, timer: null, ids: [], sel: null, data: null, view: 0, camSeq: 0, camTimer: null, camUrl: null,
  activeJ: null, detOn: true, detBusy: false, detErr: null, det: new Map(),  // det: test detections, by what they were made from (detKey)
  fade: 0.35 };  // how bright the points are drawn (seg-ui:points, read at the start below): dim, so the cameras show

function pvDispose() {
  if (PV.panes) PV.panes.forEach(x => x.dispose());
  clearTimeout(PV.timer);
  clearTimeout(PV.camTimer);
  if (PV.camUrl) URL.revokeObjectURL(PV.camUrl);
  PV.panes = null; PV.key = null; PV.ids = []; PV.sel = null; PV.data = null; PV.camUrl = null; PV.seq++; PV.camSeq++;
  covDispose();  // the Process tab's view of the labels
}

const pvOpen = () => !!$('#pv');
const pvSay = (t, bad) => { const s = $('#pvStatus'); if (s) { s.textContent = t; s.className = 'note' + (bad ? ' bad' : ''); } };
const pvLoading = text => { if (PV.panes) PV.panes.forEach(x => x.loading(text)); };
const pvClear = () => PV.panes.forEach(x => { x.setCams(new Float32Array(0), [], false); x.setPoints(new Float32Array(0), new Uint8Array(0), null); });

// (re)load what the open preview shows: the points when the splat changed, then the cameras
async function pvRefresh(refit) {
  if (!pvOpen()) return;
  const p = S.proj, ply = p.inputs.plys[S.ply];
  if (!PV.panes) {
    PV.panes = [...document.querySelectorAll('#pv .pane')].map(h => new Pane(h, h.dataset.view));
    for (const x of PV.panes) {
      x.setFade(PV.fade);  // a camera dragged or selected in one view follows in the other
      x.onDrag = (i, xyz) => PV.panes.forEach(o => { if (o !== x) o.movePos(i, xyz); });
      x.onMove = pvMoved; x.onSelect = pvSelect; x.onDelete = pvDelete;
      x.onView = () => pvCamView(true); x.onNav = pvNav;
    }
    // with a camera view open: left / right = views of the position, up / down = positions
    // (one camera per position: left / right step from camera to camera, see pvNav)
    $('#pv .panes').onkeydown = ev => {
      const dir = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down' }[ev.key];
      if (!dir || ev.target.tagName === 'SELECT' || !PV.panes.some(x => x.view === 'camera')) return;
      ev.preventDefault(); pvNav(dir);
    };
  }
  if (!ply) { PV.key = null; pvClear(); pvSelect(null); $('#pvReset').hidden = true; pvSay(t('Add a splat to see it here.')); return; }
  if (PV.key !== p.id + '|' + ply) {
    const seq = ++PV.seq;
    pvSay(''); pvSelect(null);
    pvLoading(/\.sog$/i.test(ply) ? t('Unpacking the .sog and reading it… (once; a large file takes a few minutes)')
      : t('Reading the splat… (the first time takes up to a minute for a very large file)'));
    try {
      if (S.saveTimer || !(ply in (p.slots || {}))) await saveNow();
      const r = await fetch(`/api/projects/${p.id}/preview/points?ply=${S.ply}`);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
      const buf = await r.arrayBuffer();
      if (seq !== PV.seq || !PV.panes) return;
      const n = new Uint32Array(buf, 0, 1)[0], xyz = new Float32Array(buf, 4, n * 3), col = new Uint8Array(buf, 4 + n * 12, n * 3);
      const box = boxOf(xyz);
      PV.panes.forEach(x => { x.setCams(new Float32Array(0), [], false); x.setPoints(xyz, col, box); });
      PV.key = p.id + '|' + ply; PV.size = box.hi.map((h, k) => h - box.lo[k]);
      pvLoading(t('Placing the cameras…'));
    } catch (e) {
      if (seq === PV.seq && PV.panes) {  // nothing to show: not the splat that was open before
        PV.key = null; pvClear(); pvLoading(null);
        pvSay(e.message, true);
      }
      return;
    }
  }
  await pvCams(0, refit);
  pvLoading(null);
}

// What was changed by hand for this splat and rig, kept in the project (the run reads it from the
// splat's config: pipeline.moved_of, removed_of). moved: {position index: [dx, dy, dz]}, removed: [position index].
const byHand = (p, key, make) => {
  const ply = p.inputs.plys[S.ply], rig = p.virtual.rig, empty = key === 'moved' ? {} : [];
  if (!make) return ((p[key] || {})[ply] || {})[rig] || empty;
  if (!p[key]) p[key] = {};
  if (!p[key][ply]) p[key][ply] = {};
  return p[key][ply][rig] || (p[key][ply][rig] = empty);
};

const pvLocked = () => !!(PV.data && PV.data.locked);  // real cameras: picked, never moved or deleted

function pvSelect(i) {
  PV.sel = i;
  if (PV.panes) PV.panes.forEach(x => x.select(i));
  const b = $('#pvDelete'); if (b) b.hidden = i == null || pvLocked();
  pvCamView();
}

// Camera view: a pane set to "Camera" shows what the selected camera sees: for a virtual camera the
// splat rendered by the server as the pipeline renders it, for a real one the photo it took (on a
// camera path without photos: the render from it). Left / right step through the views of the
// position (all around, straight down, the horizon views; a real frame's cube faces), up / down
// through the positions (real cameras: along the route).
const viewsOf = i => { const out = []; ((PV.data && PV.data.cam_pos) || []).forEach((k, j) => { if (k === i) out.push(j); }); return out; };
function viewLabel(name) {
  const y = /_y(\d+)/.exec(name), d = /_d(\d+)/.exec(name), pitch = /_p([+-]\d+)/.exec(name), v = S.proj.virtual;
  if (/_nadir$|_down$/.test(name)) return t('straight down');
  if (/_up$/.test(name)) return t('straight up');
  const tilt = pitch ? (+pitch[1] < 0 ? t('{n}° down', { n: -pitch[1] }) : t('{n}° up', { n: +pitch[1] })) : t('{n}° below the horizon', { n: d ? +d[1] : v.down });
  return t('heading {n}°, {tilt}', { n: y ? +y[1] : 0, tilt });
}

// one view per position (photos taken one per spot): no views to step through, only cameras
const pvSingle = () => !!(PV.data && PV.data.views && PV.data.views === PV.data.positions);

function pvNav(dir) {
  const n = PV.ids.length;
  if (!n) return;
  if (PV.sel == null) return pvSelect(0);
  if (pvSingle()) dir = { left: 'up', right: 'down' }[dir] || dir;
  if (dir === 'up' || dir === 'down') return pvSelect((PV.sel + (dir === 'down' ? 1 : n - 1)) % n);
  const m = viewsOf(PV.sel).length || 1;
  PV.view = (PV.view + (dir === 'right' ? 1 : m - 1)) % m;
  pvCamView();
}

// The drawing of one position's views (rigview.js) and the tilt fields follow the camera view: its
// view is picked out in the drawing, and the tilt that does not belong to it is greyed.
// The ring of a view: from its place among the views of its position, not from the tilt in its name.
// While a tilt is being changed the names on the page are those of the last placement, so a name
// alone would put the view on the wrong ring until the new cameras arrive. An aerial position's
// views are the obliques, the one straight down, then the horizon views (seg/virtual_cameras.py).
function rigViewOf(name, k, names) {
  const p = S.proj, yaw = +((/_y(\d+)/.exec(name) || [])[1] || 0);
  if (/_nadir$|_down$/.test(name)) return { kind: 'nadir', yaw };
  if (/_up$/.test(name)) return { kind: 'up', yaw };
  if (p.scene === 'street') return { kind: +((/_p([+-]\d+)/.exec(name) || [])[1] || 0) < 0 ? 'low' : 'high', yaw };
  const nadir = names.findIndex(n => /_nadir$/.test(n));
  return { kind: nadir >= 0 && k > nadir ? 'horizon' : 'down', yaw };
}

function rigDraw() {
  const svg = $('#rig'), p = S.proj;
  if (!svg || !p) return;
  const v = p.virtual, virtual = modeOf(p) === 'ply';
  $('#rigBox').hidden = !virtual;
  const shown = virtual && PV.panes && PV.panes.some(x => x.view === 'camera') && PV.activeName != null;
  const active = shown ? rigViewOf(PV.activeName, PV.view, viewsOf(PV.sel).map(j => PV.data.names[j] || '')) : null;
  if (virtual) drawRig(svg, $('#rigLegend'), { scene: p.scene, down: +v.down, horizon: +v.horizon_deg, active });
  for (const [key, kind] of [['down', 'down'], ['horizon_deg', 'horizon']]) {
    const inp = $(`[data-v="${key}"]`);
    if (inp) inp.closest('label').classList.toggle('dim', !!active && active.kind !== kind);
  }
}

function pvCamView(pickFirst = false) {
  PV.activeName = null; PV.activeJ = null; PV.detErr = null;
  try { return pvCamView1(pickFirst); } finally { rigDraw(); pvDetShow(); }
}

// Test detection: SAM 3 on the view the camera view shows, as a run would do it (the project's
// classes and detection threshold). The Detect button and the switch of its colours are after the
// threshold slider (renderSensitivity). The colours of what it masks are laid over the picture; the
// switch takes them off and on. A detection belongs to the view and the settings it was made from:
// it is shown again when that view comes back, and not after a change to them.
function detBody(j) {
  const p = S.proj;
  if (PV.data && PV.data.kind === 'real') return { ply: S.ply, view: j };
  return { ply: S.ply, virtual: p.virtual, moved: byHand(p, 'moved'), removed: byHand(p, 'removed'), view: j };
}

// a real camera is detected at the run's working size: a change to it makes another detection
const detKey = j => JSON.stringify([S.proj.id, detBody(j), S.proj.classes.map(c => [c.name, c.prompts, c.color]), S.proj.lift.sam3_threshold,
  S.proj.lift.mask_expand_px || 0, PV.data && PV.data.kind === 'real' ? S.proj.lift.size : 0]);

function pvDetShow() {
  const pane = PV.panes && PV.panes.find(x => x.host.dataset.camtoggle);
  if (!pane || !S.proj) return;
  const hit = PV.activeJ != null && pane.view === 'camera' ? PV.det.get(detKey(PV.activeJ)) : null;
  const sw = $('#detSwitch'), btn = $('#detBtn');
  if (sw) { sw.setAttribute('aria-checked', String(!!hit && PV.detOn)); sw.disabled = !hit; }
  if (btn) btn.disabled = PV.detBusy;
  if (!hit || !PV.detOn) return pane.setDet({ note: hit ? '' : esc(PV.detErr || '') });
  const pct = x => x > 0 && x < 0.001 ? `<${dec(0.1, 1)} %` : `${dec(100 * x, x < 0.1 ? 1 : 0)} %`;
  const legend = hit.classes.filter(c => c.share > 0).sort((a, b) => b.share - a.share)
    .map(c => ({ name: esc(c.name), color: c.color, text: pct(c.share) }));
  const note = (legend.length ? '' : t('Nothing detected.') + ' ') + t('{pct} not masked · threshold {thr}', { pct: pct(1 - hit.masked), thr: dec(hit.threshold, 2) })
    + (hit.expand ? t(' · masks grown by {px} px', { px: hit.expand }) : '');
  pane.setDet({ url: hit.url, legend, note });
}

async function pvDetect() {
  const pane = PV.panes && PV.panes.find(x => x.host.dataset.camtoggle), p = S.proj;
  if (!pane || PV.detBusy) return;
  if (pane.view !== 'camera') { pane.setView('camera'); pvCamView(true); }
  if (PV.activeJ == null) return;  // no camera to look from: the camera view says why
  const j = PV.activeJ;
  PV.detBusy = true; PV.detOn = true; PV.detErr = null;
  const btn = $('#detBtn'); if (btn) btn.disabled = true;
  pane.loading(t('Detecting with SAM 3… (the first time loads the model: about 20 s)'));
  try {
    await saveNow();  // the classes and the threshold as they are on the page
    const key = detKey(j);
    const r = await fetch(`/api/projects/${p.id}/preview/detect`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(detBody(j)) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(d.error || r.statusText);
    PV.det.delete(key);
    PV.det.set(key, { url: `data:image/png;base64,${d.png}`, classes: d.classes, masked: d.masked, threshold: d.threshold, expand: d.expand_px || 0 });
    while (PV.det.size > 40) PV.det.delete(PV.det.keys().next().value);  // the oldest go
  } catch (e) {
    PV.detErr = t('Test detection: {msg}', { msg: e.message === 'Failed to fetch' ? NO_SERVER : e.message });
  } finally {
    PV.detBusy = false;
    if (PV.panes) { pane.loading(null); pvDetShow(); } else if ($('#detBtn')) $('#detBtn').disabled = false;
  }
}

function pvCamView1(pickFirst) {
  if (!PV.panes) return;
  const panes = PV.panes.filter(x => x.view === 'camera'), d = PV.data;
  const none = msg => { PV.panes.forEach(x => x.setActive(null)); panes.forEach(x => x.setCam({ msg })); };
  if (!panes.length) return PV.panes.forEach(x => x.setActive(null));
  if (!d || !PV.ids.length) return none(t('No cameras to look from yet.'));
  if (PV.sel == null) { if (pickFirst) return pvSelect(0); return none(t('Click a camera in the other view, or use the arrows.')); }
  const views = viewsOf(PV.sel);
  if (!views.length) return none(t('This position has no views.'));
  PV.view = Math.min(PV.view, views.length - 1);
  const j = views[PV.view], p = S.proj;
  PV.activeName = d.names[j] || ''; PV.activeJ = j;
  PV.panes.forEach(x => x.setActive(j));
  const real = d.kind === 'real', photo = real && d.photos;
  const caption = !real ? t('Position {a} of {b} · view {c} of {d} · {label}', { a: PV.sel + 1, b: PV.ids.length, c: PV.view + 1, d: views.length, label: viewLabel(d.names[j] || '') })
    : views.length > 1 ? t('Camera position {a} of {b} · view {c} of {d} · {label}', { a: PV.sel + 1, b: PV.ids.length, c: PV.view + 1, d: views.length, label: d.names[j] || '' })
    : t('Camera {a} of {b} · {label}', { a: PV.sel + 1, b: PV.ids.length, label: d.names[j] || '' });
  panes.forEach(x => x.setCam({ caption }));
  clearTimeout(PV.camTimer);
  PV.camTimer = setTimeout(async () => {
    const seq = ++PV.camSeq;
    const slow = setTimeout(() => panes.forEach(x => x.loading(photo ? t('Loading the photo…') : t('Rendering the view… (the first one of a splat loads it onto the GPU)'))), 600);
    try {
      const r = await fetch(`/api/projects/${p.id}/preview/${photo ? 'photo' : 'render'}`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ...detBody(j), size: photo ? 1600 : 1000 }) });
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
      const url = URL.createObjectURL(await r.blob());
      if (seq !== PV.camSeq || !PV.panes) { URL.revokeObjectURL(url); return; }
      if (PV.camUrl) URL.revokeObjectURL(PV.camUrl);
      PV.camUrl = url;
      panes.forEach(x => x.setCam({ url, caption }));
    } catch (e) {
      if (seq === PV.camSeq && PV.panes) panes.forEach(x => x.setCam({ caption, msg: e.message === 'Failed to fetch' ? NO_SERVER : e.message }));
    } finally {
      clearTimeout(slow);
      if (seq === PV.camSeq && PV.panes && !PV.detBusy) panes.forEach(x => x.loading(null));
    }
  }, 70);
}

function pvMoved(i, d) {
  if (pvLocked()) return;
  const k = PV.ids[i], m = byHand(S.proj, 'moved', true), old = m[k] || [0, 0, 0];
  m[k] = old.map((x, j) => +(x + d[j]).toFixed(3));
  save(); pvCams(0);
}

function pvDelete() {
  if (PV.sel == null || pvLocked()) return;
  const p = S.proj, k = PV.ids[PV.sel], gone = byHand(p, 'removed', true);
  if (!gone.includes(k)) gone.push(k);
  delete byHand(p, 'moved', true)[k];
  pvSelect(null); save(); pvCams(0);
}

// the cameras of the current settings; debounced, so they follow the adjustments as they are changed
function pvCams(delay = 200, refit = false) {
  if (!pvOpen() || !PV.panes || !PV.key) return;
  clearTimeout(PV.timer);
  return new Promise(done => {
    PV.timer = setTimeout(async () => {
      const p = S.proj, seq = ++PV.seq;
      try {
        if (S.saveTimer) await saveNow();
        const d = await api(`/api/projects/${p.id}/preview/cameras`, 'POST',
          { ply: S.ply, virtual: p.virtual, moved: byHand(p, 'moved'), removed: byHand(p, 'removed') });
        if (seq !== PV.seq || !PV.panes) return done();
        PV.ids = d.pos_id || []; PV.data = d;
        PV.panes.forEach(x => { x.setCams(new Float32Array(d.cams), d.centers, refit, { pos: d.pos, camPos: d.cam_pos, moved: d.moved, locked: d.locked }); x.setNav(pvSingle()); });
        if (PV.sel != null && PV.sel >= PV.ids.length) pvSelect(null); else pvSelect(PV.sel);  // the Delete button follows the kind of cameras
        const nMoved = (d.moved || []).length, nGone = d.removed || 0, reset = $('#pvReset');
        if (reset) reset.hidden = !(nMoved || nGone);
        const hand = [nMoved ? t('{n} moved', { n: nMoved }) : '', nGone ? t('{n} deleted', { n: nGone }) : ''].filter(Boolean).join(', ');
        const byHandNote = hand ? ' ' + t('({what} by hand)', { what: hand }) : '';
        const size = PV.size ? t('Scene about {x} × {z} m.', { x: Math.round(PV.size[0]), z: Math.round(PV.size[2]) }) + ' ' : '';
        const count = { views: num(d.views), positions: num(d.positions) };
        const cams = t(d.kind === 'real' ? '{views} real camera views at {positions} positions' : '{views} virtual views at {positions} positions', count);
        pvSay(size + cams + byHandNote + '.' + (d.note ? ' ' + d.note : ''));
        const sum = $('#rigSum'); if (sum && d.kind === 'virtual') sum.textContent = t('Now: {views} views at {positions} positions', count) + byHandNote + '.';
      } catch (e) { if (seq === PV.seq) { PV.panes && PV.panes.forEach(x => x.setCams(new Float32Array(0), [], false)); pvSay(e.message, true); } }
      done();
    }, delay);
  });
}

// ---------------------------------------------------------------------------------------- classes
// Choosing a preset loads it at once (Undo brings the table back). The table can be saved as a
// preset of your own, and a saved preset can be deleted; the built-in ones stay.
const THR_DEFAULT = 0.4, EXP_DEFAULT = 0, EXP_MAX = 30;  // pipeline.LIFT_DEFAULTS, MAX_EXPAND_PX
const TIPS = {
  threshold: t('How sure SAM 3 must be of an object before its mask counts (0.4 by default). Lower: fainter and more doubtful objects are masked too, so less stays unknown but more gets a wrong class. Higher: only clear objects, more stays unknown. After a change the next run does the whole SAM 3 step again.'),
  expand: t('Grows every SAM 3 mask outward by this many pixels of the view before the labels are passed to the Gaussians (0 by default: the masks as SAM 3 made them). Covers the soft edges and thin parts SAM 3 leaves out, such as leaf edges and poles; too much spreads a class onto what is next to it. Detect shows the effect. After a change the next run redoes only the lift, not SAM 3.'),
  cover: t('How much of what was seen of a Gaussian must be inside a SAM 3 mask before it gets a class. 0.03 also labels what SAM 3 masks in only a few views (sparse forest, open squares); higher leaves more unknown.'),
};
// a small "i" after a label: the explanation shows on hover and on keyboard focus
const info = tip => `<button type="button" class="info" data-tip="${esc(tip)}" aria-label="${esc(tip)}">i</button>`;

// Detection sensitivity, under the 3D views: how sure SAM 3 must be of what it masks (it can be tried
// on a view with the test detection right above). How much masked cover a Gaussian needs is in the
// Process tab's advanced settings, where it can be tried on the votes of the last run.
function renderSensitivity() {
  const el = $('#sensBox'), L = S.proj.lift;
  if (!el) return;
  const thr = +(L.sam3_threshold ?? THR_DEFAULT), exp = +(L.mask_expand_px ?? EXP_DEFAULT);
  el.innerHTML = `
    <div class="pvhead"><b>${t('Detection sensitivity')}</b> <span class="note">${t('how sure SAM 3 must be of what it masks')}</span></div>
    <div class="grid adv">
      <div class="lab">${t('SAM 3 detection threshold')}${info(TIPS.threshold)}</div>
      <div class="sliderrow"><input type="range" id="samThr" min="0.1" max="0.8" step="0.05" value="${thr}" aria-label="${t('SAM 3 detection threshold')}">
        <output id="samThrOut" for="samThr">${dec(thr, 2)}</output>
        <button id="samThrReset" class="ghost quiet" ${thr === THR_DEFAULT ? 'hidden' : ''}>${t('Back to {n}', { n: dec(THR_DEFAULT, 1) })}</button>
        <span class="dettools"><button id="detBtn" ${PV.detBusy ? 'disabled' : ''} title="${t('Test detection: SAM 3 on this camera view, with the classes and the detection threshold of the project')}">${t('Detect')}</button>
          <button id="detSwitch" class="detswitch" role="switch" aria-checked="false" disabled title="${t('Detection colours on or off')}" aria-label="${t('Detection colours')}"><i></i></button>
          <span class="note">${t('colours')}</span></span></div>
      <div class="lab">${t('SAM 3 mask expansion')}${info(TIPS.expand)}</div>
      <div class="sliderrow"><input type="range" id="samExp" min="0" max="${EXP_MAX}" step="1" value="${exp}" aria-label="${t('SAM 3 mask expansion')}">
        <output id="samExpOut" for="samExp">${exp} px</output>
        <button id="samExpReset" class="ghost quiet" ${exp === EXP_DEFAULT ? 'hidden' : ''}>${t('Back to {n}', { n: EXP_DEFAULT })}</button></div>
    </div>`;
  const setThr = x => {
    L.sam3_threshold = x; $('#samThr', el).value = x; $('#samThrOut', el).textContent = dec(x, 2);
    $('#samThrReset', el).hidden = x === THR_DEFAULT; save();
  };
  $('#samThr', el).oninput = ev => setThr(+ev.target.value);
  $('#samThrReset', el).onclick = () => setThr(THR_DEFAULT);
  const setExp = x => {
    L.mask_expand_px = x; $('#samExp', el).value = x; $('#samExpOut', el).textContent = `${x} px`;
    $('#samExpReset', el).hidden = x === EXP_DEFAULT; save(); pvDetShow();
  };
  $('#samExp', el).oninput = ev => setExp(Math.round(+ev.target.value));
  $('#samExpReset', el).onclick = () => setExp(EXP_DEFAULT);
  $('#detBtn', el).onclick = pvDetect;
  $('#detSwitch', el).onclick = () => { PV.detOn = $('#detSwitch', el).getAttribute('aria-checked') !== 'true'; pvDetShow(); };
  pvDetShow();
}

function renderClasses(el) {
  const p = S.proj, L = p.lift, presets = S.state.presets, cur = presets.find(x => x.id === p.preset);
  const undo = S.presetUndo && S.presetUndo.pid === p.id ? S.presetUndo : null;
  el.innerHTML = `
    <div class="card">
      <div class="row"><span class="lab muted">${t('Preset')}</span>
        <select id="preset">${cur ? '' : `<option value="" selected disabled hidden>${t('your own table')}</option>`}${presets.map(x =>
          `<option value="${x.id}" ${p.preset === x.id ? 'selected' : ''}>${esc(x.name)}${x.user ? ' ' + t('(saved)') : ''}</option>`).join('')}</select>
        <button id="savePreset">${t('Save as preset…')}</button>
        ${cur && cur.user ? `<button id="delPreset" class="ghost danger">${t('Delete preset')}</button>` : ''}
        <span class="note" id="presetMsg">${undo ? t('Loaded "{name}".', { name: esc(undo.loaded) }) + ' ' : ''}</span>${undo ? `<button id="presetUndo" class="ghost">${t('Undo')}</button>` : ''}</div>
      <div class="row presetform" id="presetForm" hidden>
        <input type="text" id="presetName" placeholder="${t('Preset name')}" maxlength="60" value="${cur && cur.user ? esc(cur.name) : ''}">
        <button class="primary" id="presetOk">${t('Save')}</button><button id="presetCancel">${t('Cancel')}</button>
        <span class="note" id="presetFormMsg">${t('Saves this table (colours, prompts, what is counted) for other projects. A name you saved before is saved over.')}</span></div>
      <table class="classes" style="margin-top:12px"><thead><tr><th style="width:44px">${t('Colour')}</th><th style="width:170px">${t('Class name')}</th><th>${t('SAM 3 prompts (English words, comma separated)')}</th>
        <th title="${t('Count separate objects of this class (cars, buildings); shown in the viewer and the results')}">${t('Count')}</th><th></th></tr></thead>
        <tbody id="crows"></tbody></table>
      <div class="row" style="margin-top:10px"><button id="addClass">${t('Add class')}</button></div>
    </div>`;
  const body = $('#crows', el), e = p.export;
  if (!p.count) p.count = p.classes.map(c => c.name).filter(n => /vehicle|car|bus|truck|van|building|house/i.test(n));
  const redraw = () => renderClasses(el);
  p.classes.forEach((c, i) => {
    const tr = document.createElement('tr');
    tr.innerHTML = `<td><input type="color" value="${hex(c.color)}"></td><td><input type="text" value="${esc(c.name)}"></td>
      <td><input type="text" value="${esc(c.prompts.join(', '))}"></td><td><input type="checkbox" ${p.count.includes(c.name) ? 'checked' : ''}></td>
      <td><button class="ghost danger" title="${t('Delete class')}">✕</button></td>`;
    const [col, name, prompts, count] = tr.querySelectorAll('input');
    col.oninput = () => { c.color = rgb(col.value); save(); };
    name.oninput = () => {
      const old = c.name; c.name = name.value.trim();
      const ren = n => n === old ? c.name : n;
      p.count = p.count.map(ren); e.without = e.without.map(ren); e.skip = e.skip.map(ren); save();
    };
    count.onchange = () => { p.count = count.checked ? [...p.count, c.name] : p.count.filter(n => n !== c.name); save(); };
    prompts.oninput = () => { c.prompts = prompts.value.split(',').map(s => s.trim()).filter(Boolean); save(); };
    tr.querySelector('button').onclick = () => {
      p.classes.splice(i, 1);
      const left = n => n !== c.name;  // a deleted class leaves the export and the counting too
      p.count = p.count.filter(left); e.without = e.without.filter(left); e.skip = e.skip.filter(left);
      save(); redraw();
    };
    body.appendChild(tr);
  });
  $('#addClass', el).onclick = () => {
    p.classes.push({ name: `class_${p.classes.length + 1}`, prompts: ['object'], color: [Math.random(), Math.random(), Math.random()], strip: false, sky: false });
    save(); redraw();
  };
  $('#preset', el).onchange = ev => {
    const pr = presets.find(x => x.id === ev.target.value);
    S.presetUndo = { pid: p.id, loaded: pr.name, preset: p.preset, classes: p.classes, count: p.count, without: e.without, skip: e.skip };
    p.preset = pr.id; p.classes = structuredClone(pr.classes);
    // the preset's strip flags are the classes left out of the one-file export (and hidden by the viewer's Hide button)
    e.without = pr.classes.filter(c => c.strip).map(c => c.name);
    e.skip = e.skip.filter(n => n === 'unknown' || pr.classes.some(c => c.name === n));
    if (pr.count) p.count = [...pr.count]; else delete p.count;  // no saved choice: vehicles and buildings are counted
    save(); redraw();
  };
  if (undo) $('#presetUndo', el).onclick = () => {
    p.preset = undo.preset; p.classes = undo.classes; p.count = undo.count; e.without = undo.without; e.skip = undo.skip;
    if (!p.count) delete p.count;
    S.presetUndo = null; save(); redraw();
  };
  const form = $('#presetForm', el);
  $('#savePreset', el).onclick = () => { form.hidden = false; $('#presetName', el).focus(); };
  $('#presetCancel', el).onclick = () => { form.hidden = true; };
  const savePreset = async () => {
    try {
      const classes = p.classes.map(c => ({ ...c, strip: e.without.includes(c.name) }));
      const r = await api('/api/presets', 'POST', { name: $('#presetName', el).value, classes, count: p.count });
      S.state.presets = r.presets; p.preset = r.id; S.presetUndo = null;
      save(); redraw();
    } catch (err) { const m = $('#presetFormMsg', el); m.textContent = err.message; m.className = 'note bad'; }
  };
  $('#presetOk', el).onclick = savePreset;
  $('#presetName', el).onkeydown = ev => { if (ev.key === 'Enter') savePreset(); };
  const del = $('#delPreset', el);
  if (del) del.onclick = async () => {
    if (!del.dataset.sure) {  // asked once more on the button itself
      del.dataset.sure = '1'; del.textContent = t('Delete "{name}" for good?', { name: cur.name }); del.classList.remove('ghost');
      setTimeout(() => { if (del.isConnected) { delete del.dataset.sure; del.textContent = t('Delete preset'); del.classList.add('ghost'); } }, 5000);
      return;
    }
    try {
      const r = await api(`/api/presets/${cur.id}/delete`, 'POST', {});
      S.state.presets = r.presets; p.preset = ''; S.presetUndo = null;  // the table stays in this project, as its own
      save(); redraw();
    } catch (err) { $('#presetMsg', el).textContent = err.message; }
  };
}

// ---------------------------------------------------------------------------------------- run
async function renderRun(el) {
  const p = S.proj, e = p.export;
  const running = S.job && ['queued', 'running'].includes(S.job.status);
  const names = ['unknown', ...p.classes.map(c => c.name)];
  el.innerHTML = `
    <div class="card">
      <h3>${t('Export')}</h3>
      <div class="pathrow"><input type="text" id="dest" value="${esc(e.dest || '')}" placeholder="${t("export\\ in each splat's output folder")}" aria-label="${t('Export folder')}">
        <button id="destBrowse">${t('Choose…')}</button>
        <button id="destOpen" class="icon" title="${t('Open the export folder in File Explorer')}" aria-label="${t('Open the export folder in File Explorer')}">${FOLDER_ICON}</button></div>
      <div class="note" id="openMsg"></div>
      <label class="check xrow"><input type="checkbox" id="afterRun" ${e.after_run !== false ? 'checked' : ''}> ${t('Export after run')}</label>
      <div class="xgroup">
        <label class="check"><input type="checkbox" id="separate" ${e.separate ? 'checked' : ''}> <b>${t('Separate .ply')}</b> <span class="note">${t('one file per ticked class')}</span></label>
        <div class="row ticks" id="skipBox" ${e.separate ? '' : 'hidden'}></div>
      </div>
      <div class="xgroup">
        <label class="check"><input type="checkbox" id="one" ${e.one ? 'checked' : ''}> <b>${t('One .ply with id')}</b> <span class="note">${t('the ticked classes in one file, every Gaussian with its class (class_id, class_conf)')}</span></label>
        <div id="oneBox" ${e.one ? '' : 'hidden'}><div class="row ticks" id="withoutBox"></div>
          <div class="note">${t("Unticked classes are left out of the file. The viewer's Hide button hides the same classes.")}</div></div>
      </div>
      <div class="xgroup">
        <button type="button" class="disclose" id="advBtn" aria-expanded="${ADV.open}" aria-controls="advBox"><span class="chev" aria-hidden="true"></span>${t('Advanced settings')}</button>
        <div id="advBox" ${ADV.open ? '' : 'hidden'}>
          <div class="grid adv">
            <div class="lab"><span id="minCoverLab">${t('Minimum masked cover')}</span>${info(TIPS.cover)}</div>
            <div class="row"><input type="number" id="minCover" value="${p.lift.min_cover}" min="0" max="1" step="0.01" aria-label="${t('Minimum masked cover')}">
              <button id="coverShow" class="switch" role="switch" aria-checked="${ADV.show}"><i></i></button>
              <label for="coverShow" class="note">${t('Show in 3D')}</label></div>
          </div>
          <div class="note" id="coverRun"></div>
          <div class="covpv" id="covPv" ${ADV.show ? '' : 'hidden'}>
            <div class="row pvbar"><select id="covPly" title="${t('Which splat of the queue to show')}"></select><span class="note" id="covStatus"></span></div>
            <div class="pane" id="covPane" data-view="top"></div>
            <div class="covleg" id="covLeg"></div>
          </div>
        </div>
      </div>
      <div class="row" style="margin-top:14px"><button id="export" ${running ? 'disabled' : ''}>${t('Export now')}</button><span class="note" id="expState">${t('from the last run, with these settings')}</span></div>
    </div>
    <div class="card">
      <div class="steps" id="steps"></div>
      <div class="runrow"><span class="note" id="runNote"></span><span class="spacer"></span>
        <button id="start" class="go" ${running ? 'disabled' : ''}>${t('Start')}</button>
        <button id="cancel" class="stop" ${running ? '' : 'disabled'}>${t('Stop')}</button></div>
    </div>
    <div class="row"><h3>${t('Log')}</h3><span class="spacer"></span><span class="note" id="logPath"></span><button id="copyLog" title="${t('Copy the log text')}">${t('Copy')}</button></div>
    <div class="log" id="log"></div>`;
  const loadSteps = async () => {
    try { S.stepList = await api(`/api/projects/${p.id}/steps?export=${e.after_run !== false ? 1 : 0}`); S.stepErr = ''; }
    catch (err) { S.stepList = []; S.stepErr = err.message; }
    if (S.proj === p) drawJob();
  };
  const changed = async () => { await saveNow(); loadSteps(); };  // the export step comes and goes with what is ticked
  // ticks: every class is ticked unless it is in the list (skip, without), so a class added later is exported too
  const ticks = (id, key) => {
    const box = $('#' + id, el);
    for (const n of names) {
      const l = document.createElement('label'); l.className = 'check';
      l.innerHTML = `<input type="checkbox" ${e[key].includes(n) ? '' : 'checked'}> ${esc(n)}`;
      l.querySelector('input').onchange = ev => { e[key] = ev.target.checked ? e[key].filter(x => x !== n) : [...e[key], n]; changed(); };
      box.appendChild(l);
    }
  };
  ticks('skipBox', 'skip'); ticks('withoutBox', 'without');
  $('#separate', el).onchange = ev => { e.separate = ev.target.checked; $('#skipBox', el).hidden = !e.separate; changed(); };
  $('#one', el).onchange = ev => { e.one = ev.target.checked; $('#oneBox', el).hidden = !e.one; changed(); };
  $('#afterRun', el).onchange = ev => { e.after_run = ev.target.checked; changed(); };
  $('#dest', el).oninput = ev => { e.dest = clean(ev.target.value); save(); };
  $('#destBrowse', el).onclick = async () => {
    const path = await pick('dir', t('Choose the export folder'), e.dest || p.inputs.plys[S.ply] || '');
    if (path) { e.dest = path; $('#dest', el).value = path; save(); }
  };
  $('#destOpen', el).onclick = async () => {
    const msg = $('#openMsg', el);
    try { await saveNow(); msg.textContent = t('Opened {path}', { path: (await api(`/api/projects/${p.id}/open`, 'POST', { ply: S.ply, what: 'export' })).path }); msg.className = 'note'; }
    catch (err) { msg.textContent = err.message; msg.className = 'note bad'; }
  };
  $('#copyLog', el).onclick = ev => {  // copied at once, from a text box off the page: needs no clipboard permission
    const b = ev.currentTarget, ta = document.createElement('textarea');
    ta.value = S.log.join('\n') || $('#log').textContent;
    ta.style.cssText = 'position:fixed;left:-9999px;top:0';
    document.body.appendChild(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand('copy'); } catch (err) { /* not allowed */ }
    ta.remove();
    if (!ok && navigator.clipboard) navigator.clipboard.writeText(ta.value).catch(() => { /* not allowed either */ });
    b.textContent = ok ? t('Copied') : t('Select the log and press Ctrl+C');
    setTimeout(() => { if (b.isConnected) b.textContent = t('Copy'); }, 2000);
  };
  $('#start', el).onclick = async () => {
    try {
      await saveNow();
      const checks = await api(`/api/projects/${p.id}/check`, 'POST', {});
      const bad = checks.filter(c => !c.ok);
      if (bad.length && !confirm(t('Input check found problems:') + '\n\n' + bad.map(c => '• ' + c.msg).join('\n') + '\n\n' + t('Run anyway?'))) return;
      S.job = await api(`/api/projects/${p.id}/run`, 'POST', { export: e.after_run !== false });
      S.jobSince = 0; S.log = []; pollJob(); refresh();
    } catch (err) { alert(err.message); }
  };
  $('#cancel', el).onclick = async () => { if (S.job && confirm(t('Stop the running job?'))) await api(`/api/jobs/${S.job.id}/cancel`, 'POST', {}); };
  $('#export', el).onclick = async () => {
    try {
      await saveNow();
      S.job = await api(`/api/projects/${p.id}/export`, 'POST', {}); S.jobSince = 0; S.log = [];
      $('#expState').textContent = t('exporting…'); pollJob();
    } catch (err) { $('#expState').textContent = err.message; }
  };
  covBind(el);
  S.stepList = []; S.stepErr = '';
  drawJob();
  await loadSteps();
}

// ---------------------------------------------------------------------------------------- advanced: minimum masked cover
// Tried on the last run: the server decides the labels again from the votes the run saved (no
// SAM 3; app/cover.py) and the 3D view shows the splat's points in the colours of their classes,
// following the value as it is changed. Export now applies a changed value (it decides the labels
// again first); Start runs everything with it.
const ADV = { open: false, show: false };  // the section and its 3D view shown or not (seg-ui:adv, seg-ui:covshow)
const CV = { pane: null, key: null, rgb: null, seq: 0, lseq: 0, timer: null, runCover: undefined };

function covDispose() {
  if (CV.pane) CV.pane.dispose();
  clearTimeout(CV.timer);
  CV.pane = null; CV.key = null; CV.rgb = null; CV.seq++; CV.lseq++;
}

const covSay = (msg, bad) => { const s = $('#covStatus'); if (s) { s.textContent = msg; s.className = 'note' + (bad ? ' bad' : ''); } };

function covBind(el) {
  const p = S.proj, L = p.lift;
  const btn = $('#advBtn', el), box = $('#advBox', el), sw = $('#coverShow', el), inp = $('#minCover', el), sel = $('#covPly', el);
  btn.onclick = () => {
    ADV.open = !ADV.open; store('seg-ui:adv', ADV.open ? '1' : '0');
    btn.setAttribute('aria-expanded', String(ADV.open)); box.hidden = !ADV.open; covShow();
  };
  sw.onclick = () => {
    ADV.show = !ADV.show; store('seg-ui:covshow', ADV.show ? '1' : '0');
    sw.setAttribute('aria-checked', String(ADV.show)); $('#covPv', el).hidden = !ADV.show;
    if (!ADV.show) covDispose(); else covShow();
  };
  inp.oninput = ev => {
    const v = ev.target.value;
    if (v === '' || !isFinite(+v)) return;
    L.min_cover = Math.min(1, Math.max(0, +v)); save(); covNote(); covLabels(150);
  };
  scrub(inp, $('#minCoverLab', el), 0.005);
  sel.innerHTML = p.inputs.plys.map((f, k) => `<option value="${k}" ${k === S.ply ? 'selected' : ''}>${esc(base(f))}</option>`).join('');
  sel.hidden = p.inputs.plys.length < 2;
  sel.onchange = ev => { S.ply = +ev.target.value; S.results = null; covRun(); covShow(); };
  covRun(); covShow();
}

// the value the splat's last run was decided with (stats.json), for the note under the field
async function covRun() {
  const p = S.proj, ply = S.ply;
  CV.runCover = undefined; covNote();
  if (!p.inputs.plys[ply]) return;
  try {
    const r = await api(`/api/projects/${p.id}/results?ply=${ply}`);
    if (S.proj !== p || S.ply !== ply) return;
    CV.runCover = r.stats && r.stats.args && r.stats.args.min_cover != null ? +r.stats.args.min_cover : null;
  } catch (e) { CV.runCover = undefined; }
  covNote();
}

function covNote() {
  const el = $('#coverRun'), run = CV.runCover;
  if (!el || !S.proj) return;
  const now = +S.proj.lift.min_cover;
  el.textContent = run === undefined ? ''
    : run === null ? t('No run of this splat yet: the first Start uses this value.')
    : Math.abs(run - now) < 1e-9 ? t('The last run used this value.')
    : t('The last run used {run}. Export now decides the labels again with {now} from the votes the run saved (no SAM 3), counts again and rebuilds the viewer. Start runs everything with it.', { run: num(run), now: num(now) });
}

// open the 3D view when the section and the switch are on: the points of the splat, then their labels
async function covShow() {
  const host = $('#covPane');
  if (!ADV.open || !ADV.show || !host) return;
  const p = S.proj, ply = p.inputs.plys[S.ply];
  if (!CV.pane || CV.pane.host !== host) {
    covDispose(); CV.pane = new Pane(host, 'top');
    const cam = host.querySelector('option[value="camera"]'); if (cam) cam.remove();  // no cameras in this view
  }
  if (!ply) { CV.key = null; covSay(t('Add a splat to see it here.')); return; }
  const key = p.id + '|' + ply;
  if (CV.key !== key) {
    const seq = ++CV.seq; CV.key = null; covSay('');
    CV.pane.loading(/\.sog$/i.test(ply) ? t('Unpacking the .sog and reading it… (once; a large file takes a few minutes)')
      : t('Reading the splat… (the first time takes up to a minute for a very large file)'));
    try {
      if (S.saveTimer || !(ply in (p.slots || {}))) await saveNow();
      const r = await fetch(`/api/projects/${p.id}/preview/points?ply=${S.ply}`);
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || r.statusText);
      const buf = await r.arrayBuffer();
      if (seq !== CV.seq || !CV.pane) return;
      const n = new Uint32Array(buf, 0, 1)[0], xyz = new Float32Array(buf, 4, n * 3), col = new Uint8Array(buf, 4 + n * 12, n * 3);
      CV.pane.setPoints(xyz, col, boxOf(xyz));
      CV.rgb = col; CV.key = key;
    } catch (e) {
      if (seq === CV.seq && CV.pane) { CV.pane.loading(null); covSay(e.message === 'Failed to fetch' ? NO_SERVER : e.message, true); }
      return;
    }
  }
  covLabels(0);
}

// the labels at the field's value: each point in the colour of its class, shaded by the splat's own
// brightness so the shapes stay readable; unknown is grey
function covLabels(delay) {
  clearTimeout(CV.timer);
  if (!CV.pane || !CV.key || !ADV.open || !ADV.show) return;
  CV.timer = setTimeout(async () => {
    const p = S.proj, seq = ++CV.lseq, key = CV.key, cover = +p.lift.min_cover;
    const slow = setTimeout(() => { if (seq === CV.lseq && CV.pane) CV.pane.loading(t("Reading the run's votes… (the first time takes a while for a large splat)")); }, 500);
    try {
      const d = await api(`/api/projects/${p.id}/preview/cover`, 'POST', { ply: S.ply, min_cover: cover });
      if (seq !== CV.lseq || !CV.pane || CV.key !== key) return;
      const bin = atob(d.labels), n = bin.length, src = CV.rgb, rgb = new Uint8Array(3 * n);
      if (3 * n !== src.length) throw new Error(t('The splat has changed since the last run: run the pipeline again.'));
      const colors = d.classes.map(c => c.color);
      for (let i = 0; i < n; i++) {
        const c = colors[bin.charCodeAt(i)] || colors[0];
        const shade = 0.45 + 0.55 * (0.3 * src[3 * i] + 0.59 * src[3 * i + 1] + 0.11 * src[3 * i + 2]) / 255;
        rgb[3 * i] = c[0] * shade; rgb[3 * i + 1] = c[1] * shade; rgb[3 * i + 2] = c[2] * shade;
      }
      CV.pane.setColors(rgb);
      const pct = x => x > 0 && x < 0.001 ? `<${dec(0.1, 1)} %` : `${dec(100 * x, x < 0.1 ? 1 : 0)} %`;
      $('#covLeg').innerHTML = d.classes.filter(c => c.count > 0).map(c =>
        `<span><i style="background:rgb(${c.color.join(',')})"></i>${esc(c.name === 'unknown' ? t('unknown') : c.name)} <b>${pct(c.share)}</b></span>`).join('');
      covSay(t('Labels of the last run at {cover}, share of the Gaussians:', { cover: num(d.cover) }));
      if (CV.runCover !== d.run_cover && d.run_cover != null) { CV.runCover = +d.run_cover; covNote(); }
    } catch (e) {
      if (seq === CV.lseq && CV.pane) {
        CV.pane.setColors(CV.rgb); $('#covLeg').innerHTML = '';
        covSay(e.message === 'Failed to fetch' ? NO_SERVER : e.message, true);
      }
    } finally {
      clearTimeout(slow);
      if (seq === CV.lseq && CV.pane) CV.pane.loading(null);
    }
  }, delay);
}

function drawJob() {
  const el = $('#steps');
  if (!el) return;
  const js = S.job ? S.job.steps : [];
  const list = js.length ? js : (S.stepList || []).map(s => ({ ...s, status: 'not run' }));
  const many = new Set(list.map(s => s.group)).size > 1;
  let group = null;
  el.innerHTML = list.map((s, i) => {
    const pct = s.progress != null ? Math.round(s.progress * 100) : 0;
    const label = s.status === 'running' ? (s.progress != null ? `${pct} %` : t('running')) + (s.eta_min ? ', ' + t('{n} min left', { n: s.eta_min }) : '')
      : s.status === 'done' && s.started && s.ended ? t('done in {time}', { time: fmtDur(s.ended - s.started) }) : t(s.status);  // not run, queued, done, failed, cancelled, skipped
    const head = many && s.group !== group ? `<div class="sgroup">${esc(s.group)}</div>` : '';
    group = s.group;
    return `${head}<div class="step ${esc(s.status)}"><span class="dot" title="${t('step {n}', { n: i + 1 })}"></span><span class="stitle">${esc(s.title)}</span>
      <div class="bar"><div style="width:${s.status === 'done' ? 100 : pct}%"></div></div><span class="st ${esc(s.status)}">${esc(label)}</span></div>`;
  }).join('') || `<div class="note ${S.stepErr ? 'bad' : ''}">${esc(S.stepErr || '')}</div>`;
  const log = $('#log');
  if (log) {
    const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
    log.textContent = S.log.join('\n') || (S.job ? '' : t('No job in this session yet. Logs of earlier runs are in the project folder under logs/.'));
    if (atEnd) log.scrollTop = log.scrollHeight;
  }
  const lp = $('#logPath'); if (lp && S.job) lp.textContent = S.job.log_path;
  const running = S.job && ['queued', 'running'].includes(S.job.status);
  const note = $('#runNote');
  const j = S.job, took = j && !running && j.started && j.ended ? fmtDur(j.ended - j.started) : '';
  const total = !took ? '' : j.status === 'done' ? t('Done in {time}', { time: took }) : t('Stopped after {time}', { time: took });
  if (note) note.textContent = [many && !running ? t('{n} splats, one after the other', { n: new Set(list.map(s => s.group)).size }) : '', total]
    .filter(Boolean).join(' · ');
  const st = $('#start'), c = $('#cancel'), ex = $('#export');
  if (st) st.disabled = running || !!S.stepErr; if (c) c.disabled = !running; if (ex) ex.disabled = running;
}

const fmtDur = s => s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${dec(s / 3600, 1)} h`;

async function pollJob() {
  const job = S.job;
  if (!job || S.polling === job.id) return;
  S.polling = job.id;
  while (S.job === job || (S.job && S.job.id === job.id)) {
    try {
      const d = await api(`/api/jobs/${job.id}?since=${S.jobSince}`);
      S.log.push(...d.lines); if (S.log.length > 3000) S.log.splice(0, S.log.length - 3000);
      S.jobSince = d.next; S.job = d;
      drawJob();
      if (!['queued', 'running'].includes(d.status)) {
        S.results = null; refresh(); if (S.tab === 'results') render();
        if (S.tab === 'run') { covRun(); covLabels(0); }  // new votes or labels: the preview of the cover follows
        const ex = $('#expState'); if (ex && d.title === 'Export') ex.textContent = d.status === 'done' ? t('exported (files are listed in Results)') : t('export {status}: see the log', { status: t(d.status) });
        break;
      }
    } catch (e) { /* server restarting */ }
    await new Promise(r => setTimeout(r, 1000));
  }
  S.polling = null;
}

// ---------------------------------------------------------------------------------------- results
// How long the splat's last run took, step by step (run_times.json in its output folder, written
// when a run ends): real clock time, so a pause (the PC asleep) is in it.
function runTimes(x) {
  if (!x || !x.steps) return '';
  const head = x.status === 'done' ? t('Last run {date}: {time}', { date: esc(x.ended), time: fmtDur(x.seconds) })
    : t('Last run {date}: {status} after {time}', { date: esc(x.ended), status: t(x.status), time: fmtDur(x.seconds) });
  return `<div class="card" style="margin-top:14px"><div class="row"><h3 style="margin:0">${t('Run time')}</h3><span class="spacer"></span><span class="note">${head}</span></div>
    <table style="margin-top:8px"><tbody>${x.steps.map(s => `<tr><td>${esc(s.title)}</td><td class="muted">${esc(t(s.status))}</td>
      <td class="num">${s.seconds != null ? fmtDur(s.seconds) : ''}</td></tr>`).join('')}</tbody></table></div>`;
}

async function renderResults(el) {
  const p = S.proj, plys = p.inputs.plys;
  if (!plys.length) { el.innerHTML = `<div class="card"><b>${t('No splat yet.')}</b> <span class="muted">${t('Add one in Setup.')}</span></div>`; return; }
  el.innerHTML = `<div class="muted">${t('loading…')}</div>`;
  const r = S.results = await api(`/api/projects/${p.id}/results?ply=${S.ply}`);
  const chooser = plys.length > 1 ? `<div class="row" style="margin-bottom:14px"><span class="lab muted">${t('Splat')}</span>
    <select id="resPly">${plys.map((f, k) => `<option value="${k}" ${k === S.ply ? 'selected' : ''}>${esc(base(f))}</option>`).join('')}</select></div>` : '';
  const bind = () => { const s = $('#resPly', el); if (s) s.onchange = () => { S.ply = +s.value; S.results = null; renderResults(el); }; };
  if (!r.stats) {
    el.innerHTML = chooser + `<div class="card"><b>${t('No results yet.')}</b> <span class="muted">${t('Start the pipeline first (Process tab).')}</span></div>`; bind(); return;
  }
  const names = Object.keys(r.stats.classes);
  const colors = [[0.55, 0.55, 0.55], ...p.classes.map(c => c.color)];
  el.innerHTML = `${chooser}<div class="pair">
    <div class="card"><div class="row"><h3 style="margin:0">${t('Segmentations')}</h3><span class="spacer"></span>
      ${r.viewer ? `<a href="/view/${p.id}/${S.ply}/?lang=${getLang()}" target="_blank"><button class="primary">${t('Open 3D viewer')}</button></a>` : `<span class="note">${t('viewer not built')}</span>`}</div>
      <table style="margin-top:10px"><thead><tr><th>${t('Class')}</th><th class="num">${t('Gaussians')}</th><th class="num">${t('Share of opacity')}</th></tr></thead><tbody>
      ${names.map((n, i) => { const c = r.stats.classes[n]; return `<tr><td><span class="sw" style="background:${hex(colors[i] || [0.5, 0.5, 0.5])}"></span>${esc(n)}</td>
        <td class="num">${num(c.count)}</td><td class="num">${dec(100 * c.opacity_share, 1)} %</td></tr>`; }).join('')}
      </tbody></table></div>
    ${r.counts ? `<div class="card"><h3 style="margin-top:0">${t('Objects counted')}</h3>
      <table><thead><tr><th>${t('Class')}</th><th class="num">${t('Counted')}</th><th class="num">${t('Separate groups')}</th></tr></thead><tbody>
      ${Object.entries(r.counts).map(([n, c]) => `<tr><td><span class="sw" style="background:${hex((p.classes.find(k => k.name === n) || { color: [0.5, 0.5, 0.5] }).color)}"></span>${esc(n)}</td><td class="num big">${num(c.count)}</td><td class="num">${num(c.groups)}</td></tr>`).join('')}
      </tbody></table>
      <div class="note" style="margin-top:8px">${t("A group is a connected set of the class's Gaussians. Touching cars are split by the group's shape (rows and columns of 2.3 × 4.7 m cars); terraced houses count as one building. In the viewer: Show boxes, and ◀ ▶ fly from object to object.")}</div></div>`
      : (r.count_classes.length ? `<div class="card note">${t('No counts yet for this run: run the pipeline again to count {names}.', { names: esc(r.count_classes.join(', ')) })}</div>` : '')}
    </div>
    <div class="card"><div class="row"><h3 style="margin:0">${t('Exported files')}</h3><span class="spacer"></span><span class="note">${esc(r.export_dir)}</span></div>
      ${r.export ? `<table style="margin-top:8px"><tbody>${r.export.files.map(f => `<tr><td>${esc(f.file)}</td><td class="num">${t('{n} Gaussians', { n: num(f.gaussians) })}</td><td class="num">${dec(f.mb, 1)} ${t('MB')}</td></tr>`).join('')}</tbody></table>`
        : `<div class="note" style="margin-top:8px">${t('Nothing exported yet. The export settings and the Export now button are in the Process tab.')}</div>`}
    </div>${runTimes(r.times)}`;
  bind();
}

// ---------------------------------------------------------------------------------------- dialogs
// A new project asks nothing: it starts empty, the first splat names it, and results go next to the splats.
async function newProject() {
  try { const p = await api('/api/projects', 'POST', {}); S.tab = 'setup'; await openProject(p.id); }
  catch (e) { alert(e.message); }
}

// ---------------------------------------------------------------------------------------- settings
// The settings take the place of the project view (the queue panel stays). The gear button again,
// the X or Esc bring the project view back as it was. A setting is saved when it is changed.
function showSettings(on) {
  const view = $('#settings'), b = $('#settingsBtn');
  if (view.hidden === !on) return;
  view.hidden = !on; $('#main').hidden = on;
  b.setAttribute('aria-expanded', String(on)); b.title = on ? t('Close the settings') : t('Settings');
  if (on) { S.ckWas = S.state.settings.sam3_checkpoint; renderSettings(); view.scrollTop = 0; return; }
  if (view.contains(document.activeElement)) b.focus();
  // another checkpoint: the open project's inputs are checked against it (once a save on its way is in)
  Promise.resolve(S.settingsSaving).then(() => {
    if (S.state.settings.sam3_checkpoint !== S.ckWas && S.proj && S.tab === 'setup' && view.hidden) autoCheck();
  });
}

function renderSettings() {
  const el = $('#settingsBody'), s = S.state.settings;
  el.innerHTML = `
    <div class="card">
      <h3>${t('SAM 3 checkpoint')}</h3>
      <div class="pathrow"><input type="text" id="ck" value="${esc(s.sam3_checkpoint)}" aria-label="${t('SAM 3 checkpoint file (sam3.pt)')}"><button id="ckB">${t('Choose file…')}</button></div>
      <div class="note">${t('The sam3.pt file SAM 3 is loaded from, for every project.')}</div>
    </div>
    <div class="card">
      <h3>${t('Sound')}</h3>
      <div class="row"><label class="check"><input type="checkbox" id="doneSound" ${s.done_sound ? 'checked' : ''}> ${t('Play a sound when a run is done')}</label>
        <span class="spacer"></span><button id="soundTest" title="${t('Play the sound now')}">${t('Test sound')}</button></div>
      <div class="note">${t('This PC plays it when the last waiting run has ended, also when this page is closed or behind other windows. A lower sound says that a run failed. Nothing is played after a cancelled run.')}</div>
    </div>
    <div class="note" id="settingsMsg" role="status"></div>`;
  const say = (t, bad) => { const m = $('#settingsMsg', el); if (m) { m.textContent = t; m.className = 'note ' + (bad ? 'bad' : 'ok'); } };
  // every setting is sent, so one saved here never resets another
  const put = change => S.settingsSaving = (async () => {
    try { S.state.settings = await api('/api/settings', 'PUT', { ...S.state.settings, ...change }); say(t('Saved.')); }
    catch (e) { say(t('Not saved: {msg}', { msg: e.message }), true); }
  })();
  const ck = $('#ck', el);
  ck.onchange = () => put({ sam3_checkpoint: clean(ck.value) });
  $('#ckB', el).onclick = async () => {
    const path = await pick('file', t('Choose the SAM 3 checkpoint'), ck.value, '.pt');
    if (path) { ck.value = path; put({ sam3_checkpoint: path }); }
  };
  $('#doneSound', el).onchange = ev => put({ done_sound: ev.target.checked });
  $('#soundTest', el).onclick = async ev => {
    const b = ev.currentTarget; b.disabled = true;
    try { await api('/api/sound', 'POST', { kind: 'done' }); say(''); }
    catch (e) { say(e.message, true); }
    b.disabled = false;
  };
}

// ---------------------------------------------------------------------------------------- start
translatePage();  // the texts of index.html
document.body.dataset.picking = t('A Windows file dialog is open. It may be behind this browser window.');
$('#newBtn').onclick = newProject;
$('#runQueue').onclick = runQueue;
const side = $('.side');
side.ondragover = ev => { ev.preventDefault(); side.classList.add('over'); };
side.ondragleave = ev => { if (!side.contains(ev.relatedTarget)) side.classList.remove('over'); };
side.ondrop = ev => { ev.preventDefault(); side.classList.remove('over'); dropOnQueue(ev.dataTransfer); };
// a file dropped beside the drop areas must not make the browser leave the page to open it
window.addEventListener('dragover', ev => ev.preventDefault());
window.addEventListener('drop', ev => ev.preventDefault());

// the queue panel: drag its edge to change the width, the button in the top bar hides it
const layout = $('.layout'), sizer = $('#sizer');
const stored = k => { try { return localStorage.getItem(k); } catch (e) { return null; } };
const store = (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* storage blocked */ } };
const setSide = w => layout.style.setProperty('--side', Math.round(Math.min(640, Math.max(170, w))) + 'px');
const hideSide = hide => {
  document.body.classList.toggle('noside', hide);
  const b = $('#sideBtn'); b.setAttribute('aria-pressed', String(!hide)); b.title = hide ? t('Show the queue panel') : t('Hide the queue panel');
};
if (+stored('seg-ui:side')) setSide(+stored('seg-ui:side'));
// (a new key: the old seg-ui:pvfade held the brightness from before the default became 0.35)
if (+stored('seg-ui:points')) PV.fade = Math.min(1, Math.max(0.1, +stored('seg-ui:points')));
ADV.open = stored('seg-ui:adv') === '1'; ADV.show = stored('seg-ui:covshow') === '1';
hideSide(stored('seg-ui:noside') === '1');
$('#sideBtn').onclick = () => { const hide = !document.body.classList.contains('noside'); hideSide(hide); store('seg-ui:noside', hide ? '1' : '0'); };
sizer.onpointerdown = e => { sizer.setPointerCapture(e.pointerId); sizer.classList.add('on'); e.preventDefault(); };
sizer.onpointermove = e => { if (sizer.classList.contains('on')) setSide(e.clientX - layout.getBoundingClientRect().left); };
sizer.onpointerup = sizer.onpointercancel = () => { sizer.classList.remove('on'); store('seg-ui:side', parseInt(layout.style.getPropertyValue('--side')) || 250); };
sizer.ondblclick = () => { setSide(250); store('seg-ui:side', 250); };
$('#settingsBtn').onclick = () => showSettings($('#settings').hidden);
// light or dark: this browser's own choice (index.html reads it before the page is drawn). The
// button shows the sun in dark mode and the moon in light mode: what a click switches to.
const showTheme = () => {
  const light = document.documentElement.dataset.theme === 'light', b = $('#themeBtn');
  b.title = light ? t('Switch to dark mode') : t('Switch to light mode');
};
$('#themeBtn').onclick = () => {
  const light = document.documentElement.dataset.theme !== 'light';
  if (light) document.documentElement.dataset.theme = 'light'; else delete document.documentElement.dataset.theme;
  store('seg-ui:mode', light ? 'light' : 'dark');
  showTheme();
};
showTheme();
$('#settingsClose').onclick = () => showSettings(false);
window.addEventListener('keydown', ev => { if (ev.key === 'Escape' && !ev.defaultPrevented) showSettings(false); });
await refresh();
// the language is a setting of the app on this PC: a browser that had the other one is drawn again
if (S.state.settings.language in LANGS && S.state.settings.language !== getLang()) { setLang(S.state.settings.language); location.reload(); }
// Eng / Fin in the top bar. The language is the server's too (its messages, the names of the steps):
// saved there, then the page is drawn again in it.
document.querySelectorAll('[data-setlang]').forEach(b => {
  const on = b.dataset.setlang === getLang();
  b.classList.toggle('on', on); b.setAttribute('aria-checked', String(on));
  b.onclick = async () => {
    if (b.dataset.setlang === getLang()) return;
    try {
      S.state.settings = await api('/api/settings', 'PUT', { ...S.state.settings, language: b.dataset.setlang });
      setLang(b.dataset.setlang); location.reload();
    } catch (e) { alert(e.message); }
  };
});
let last = null;
try { last = localStorage.getItem('seg-ui:last'); } catch (e) { /* storage blocked */ }
if (last && S.state.projects.some(p => p.id === last && !p.missing)) await openProject(last);
setInterval(() => refresh().catch(() => { /* offline */ }), 5000);  // GPU load and the queue's indicators
