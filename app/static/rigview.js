// A small drawing of the views of one camera position (Camera placements): every view as a
// pyramid from the camera, seen a third of the way up from the side. The rings are drawn in
// different colours, nearer views stronger than the ones behind, and the view shown in the camera
// view is picked out. It is drawn from the settings alone, so it follows a tilt while it is changed.
//
// The rigs are those of seg/virtual_cameras.py (keep in step with it):
//   aerial: 8 headings tilted `down` degrees below the horizon, one straight down, 8 headings
//           `horizon` degrees below the horizon; lens 70 degrees.
//   street: 8 headings 10 degrees down and 8 headings 25 degrees up, one straight up, one straight
//           down; lens 90 degrees.
import { t } from '/static/i18n.js';

const RAD = Math.PI / 180;
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = a => { const n = Math.hypot(...a) || 1; return a.map(x => x / n); };
const UP = [0, 0, 1];  // the drawing's frame: x and y on the ground (as in the top view), z up

// the views of one position: {kind, yaw, tilt (degrees below the horizon)}
export function rigViews({ scene, down, horizon }) {
  const yaws = [0, 45, 90, 135, 180, 225, 270, 315], out = [];
  if (scene === 'street') {
    for (const yaw of yaws) { out.push({ kind: 'low', yaw, tilt: 10 }); out.push({ kind: 'high', yaw, tilt: -25 }); }
    out.push({ kind: 'up', yaw: 0, tilt: -90 }, { kind: 'nadir', yaw: 0, tilt: 90 });
    return out;
  }
  for (const yaw of yaws) out.push({ kind: 'down', yaw, tilt: down });
  out.push({ kind: 'nadir', yaw: 0, tilt: 90 });
  if (Math.round(horizon) !== Math.round(down)) for (const yaw of yaws) out.push({ kind: 'horizon', yaw, tilt: horizon });
  return out;
}

// eye: where the drawing is seen from. A third of the way from level to straight above, turned a little.
const EYE = { az: -118 * RAD, el: 30 * RAD };

// Each view is drawn as its picture frame, at the end of a line from the camera along the view's
// direction. The frames are drawn smaller than the lens really sees (TILE of it) and the rings at
// different distances, so that neighbours do not cover each other: it shows where the views look,
// not how much they overlap.
const TILE = 0.45, REACH = { horizon: 1.3, high: 1.3, down: 0.95, low: 0.95, nadir: 0.8, up: 0.8 };

export function drawRig(svg, legend, { scene, down, horizon, active }) {
  const fov = scene === 'street' ? 90 : 70;
  const toEye = [Math.cos(EYE.el) * Math.cos(EYE.az), Math.cos(EYE.el) * Math.sin(EYE.az), Math.sin(EYE.el)];
  const F = toEye.map(x => -x), R = unit(cross(F, UP)), U = cross(R, F);
  const P = p => [dot(p, R), -dot(p, U)];  // to the page: y grows downwards
  const pt = p => P(p).map(x => x.toFixed(3)).join(',');
  const views = rigViews({ scene, down, horizon }).map(v => {
    const t = v.tilt * RAD, y = v.yaw * RAD, L = REACH[v.kind], s = L * Math.tan(fov / 2 * RAD) * TILE;
    const f = [Math.cos(t) * Math.cos(y), Math.cos(t) * Math.sin(y), -Math.sin(t)];
    const r = Math.abs(f[2]) > 0.999 ? [1, 0, 0] : unit(cross(f, UP)), d = cross(f, r);
    const base = [[1, 1], [1, -1], [-1, -1], [-1, 1]].map(([a, b]) => f.map((x, i) => x * L + r[i] * a * s + d[i] * b * s));
    const on = !!active && active.kind === v.kind && (v.kind === 'nadir' || v.kind === 'up' || active.yaw === v.yaw);
    return { ...v, base, centre: f.map(x => x * L), depth: dot(f, F), on };
  });
  views.sort((a, b) => (a.on - b.on) || (b.depth - a.depth));  // far ones first, the shown one last (on top)
  const near = d => (0.3 + 0.7 * (1 - (d + 1) / 2)).toFixed(2);  // nearer: stronger
  const ring = [];
  for (let i = 0; i <= 48; i++) ring.push(pt([1.3 * Math.cos(i / 48 * 2 * Math.PI), 1.3 * Math.sin(i / 48 * 2 * Math.PI), 0]));
  svg.setAttribute('viewBox', scene === 'street' ? '-1.8 -1.45 3.6 2.6' : '-1.75 -0.8 3.5 1.95');  // the aerial rig looks down only
  svg.innerHTML = `
    <polyline class="hz" points="${ring.join(' ')}"/>
    <line class="axis" x1="0" y1="0" x2="${P([0, 0, -1.05])[0].toFixed(3)}" y2="${P([0, 0, -1.05])[1].toFixed(3)}"/>
    ${views.map(v => `<g class="${v.kind}${v.on ? ' on' : ''}" style="opacity:${v.on ? 1 : near(v.depth)}">
      <path d="M0,0L${pt(v.centre)}"/>
      <polygon points="${v.base.map(pt).join(' ')}"/>
      ${v.on ? `<path class="x" d="M${pt(v.base[0])}L${pt(v.base[2])}M${pt(v.base[1])}L${pt(v.base[3])}"/>` : ''}</g>`).join('')}
    <circle class="eye" cx="0" cy="0" r="0.05"/>`;
  const names = scene === 'street'
    ? [['low', t('{n}° down', { n: 10 })], ['high', t('{n}° up', { n: 25 })], ['up', t('straight up')], ['nadir', t('straight down')]]
    : [['down', t('{n}° down', { n: down })], ...(Math.round(horizon) !== Math.round(down) ? [['horizon', t('horizon, {n}° down', { n: horizon })]] : []), ['nadir', t('straight down')]];
  legend.innerHTML = names.map(([k, text]) => `<span><i class="${k}"></i>${text}</span>`).join('')
    + (active ? `<span><i class="on"></i>${t('in the camera view')}</span>` : '');
}
