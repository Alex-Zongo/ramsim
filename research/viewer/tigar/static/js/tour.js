/* Recorded tour of the scope: network overview, then a close look at the
 * coordinated terminal procedure at the busiest vertiports, then back out.
 * The scope canvas is captured with MediaRecorder and downloaded as a video
 * file, so the recording shows exactly what the display draws.
 *
 * Simulation speed is in sim-minutes per wall-second: 1 = 60x real time.
 */
import { mx, my } from './geo.js';

const sleep = ms => new Promise(r => setTimeout(r, ms));
const ease = t => t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;

/** Animate the camera to (cx, cy, z) over `ms`, eased. */
function fly(view, to, ms) {
  const from = { cx: view.cx, cy: view.cy, z: view.z };
  const t0 = performance.now();
  return new Promise(done => {
    const step = () => {
      const u = Math.min(1, (performance.now() - t0) / ms), e = ease(u);
      view.cx = from.cx + (to.cx - from.cx) * e;
      view.cy = from.cy + (to.cy - from.cy) * e;
      view.z = from.z + (to.z - from.z) * e;
      u < 1 ? requestAnimationFrame(step) : done();
    };
    requestAnimationFrame(step);
  });
}

/** Camera that frames every vertiport. */
function overview(view, geo) {
  const keep = { cx: view.cx, cy: view.cy, z: view.z };
  view.fit(geo.ports.map(p => ({ lat: p.lat, lon: p.lon })), 0.78);
  const to = { cx: view.cx, cy: view.cy, z: view.z };
  Object.assign(view, keep);
  return to;
}

/** Camera centred between a vertiport and its holding pattern, ~15 km across. */
function closeUp(view, geo, code) {
  const p = geo.ports.find(q => q.code === code);
  const pr = (geo.proc || []).find(q => q.code === code);
  let lat = p.lat, lon = p.lon;
  if (pr) {                        // centre on pad + pattern, so both are in frame
    const pts = pr.pattern.concat([[p.lat, p.lon]]);
    lat = pts.reduce((a, q) => a + q[0], 0) / pts.length;
    lon = pts.reduce((a, q) => a + q[1], 0) / pts.length;
  }
  const span = 11000, frac = 0.85 * Math.min(view.w, view.h);
  // solve metresToPx(span) = frac for z
  const z0 = view.z, px0 = view.metresToPx(span, lat);
  const z = z0 + Math.log2(frac / px0);
  return { cx: mx(lon), cy: my(lat), z };
}

function pickMime() {
  for (const m of ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'])
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(m)) return m;
  return '';
}

/**
 * Run the tour and download the recording.
 * scope: the Scope; post(url, body): control API; state(): latest snapshot.
 */
export async function recordTour(scope, post, state, { startAt = 7200, ports = 2 } = {}) {
  const v = scope.view, geo = scope.geo;
  if (!geo || !geo.ports || !geo.ports.length) throw new Error('no scenario loaded');
  const saved = { ...scope.opt };
  Object.assign(scope.opt, { proc: true, trails: true, leaders: true, blocks: false, rings: false });

  // a busy moment: jump ahead, then run at 60x
  await post('/api', { action: 'pause' });
  await post('/api', { action: 'seek', t: startAt });

  const mime = pickMime();
  const rec = new MediaRecorder(scope.cv.captureStream(30),
                                mime ? { mimeType: mime, videoBitsPerSecond: 8e6 } : undefined);
  const chunks = [];
  rec.ondataavailable = e => { if (e.data.size) chunks.push(e.data); };
  const stopped = new Promise(r => { rec.onstop = r; });

  // prefetch the map for every camera the tour can use (overview, each
  // vertiport close-up and the zoom levels in between), so nothing is black
  const ov = overview(v, geo);
  scope.caption = ['Loading map…', 'Preparing the tour before recording starts'];
  for (const p of geo.ports) {
    const cu = closeUp(v, geo, p.code);
    for (let z = Math.floor(ov.z); z <= Math.ceil(cu.z); z++) {
      const u = (z - ov.z) / Math.max(cu.z - ov.z, 1e-6);
      const w = Math.min(1, Math.max(0, u));
      Object.assign(v, { cx: ov.cx + (cu.cx - ov.cx) * w, cy: ov.cy + (cu.cy - ov.cy) * w, z });
      await scope.tiles.prefetch(v, 6000);
    }
  }
  Object.assign(v, ov);
  await scope.tiles.prefetch(v, 6000);
  await post('/api', { action: 'speed', value: 1.0 });
  await post('/api', { action: 'play' });
  await sleep(1500);
  rec.start(1000);

  scope.caption = ['Tennessee regional air mobility network',
                   'Ten vertiports, 130 flights/h, coordinated terminal procedure · simulation at 60× real time'];
  await sleep(9000);

  // busiest vertiports right now: holding first, then inbound
  const load = (state() && state().ports) || {};
  const order = geo.ports.map(p => p.code)
    .sort((a, b) => ((load[b] || {}).holding || 0) - ((load[a] || {}).holding || 0)
                 || ((load[b] || {}).inbound || 0) - ((load[a] || {}).inbound || 0))
    .slice(0, ports);

  for (const code of order) {
    scope.caption = [`Zooming into ${code}`, ''];
    await fly(v, closeUp(v, geo, code), 3500);
    await post('/api', { action: 'speed', value: 0.5 });           // 30x up close
    scope.caption = [`${code}: coordinated terminal procedure`,
      'Arrivals join holding positions at entry points A or O, leave from the exit window (green), and follow the shared final approach course in trail'];
    await sleep(16000);
    await post('/api', { action: 'speed', value: 1.0 });
    scope.caption = ['Tennessee regional air mobility network', ''];
    await fly(v, overview(v, geo), 3500);
    await sleep(2500);
  }
  scope.caption = ['ramsim · github.com/Alex-Zongo/ramsim',
                   'Energy-coupled traffic simulation of battery-electric eVTOL operations'];
  await sleep(5000);

  rec.stop();
  await stopped;
  scope.caption = null;
  Object.assign(scope.opt, saved);
  const type = rec.mimeType || 'video/webm';
  const blob = new Blob(chunks, { type });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'ramsim_tigar_tour.' + (type.includes('mp4') ? 'mp4' : 'webm');
  document.body.appendChild(a); a.click(); a.remove();
  return { type, bytes: blob.size };
}
