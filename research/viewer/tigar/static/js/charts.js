/* charts.js -- small canvas charts, no dependencies.
 *
 * Two kinds. `Strip` is a rolling time series for live telemetry; `Plot` is a
 * static x/y line chart for the model probes. Both are drawn on canvas and
 * resize with their container, so nothing re-lays-out the page as data arrives.
 */
const INK='#C3D0DE', DIM='#6E7F93', GRID='rgba(120,140,165,.14)', FONT='ui-monospace,Menlo,monospace';

function setup(cv) {
  const r = cv.parentElement.getBoundingClientRect();
  const d = Math.min(devicePixelRatio || 1, 2);
  cv.width = Math.max(1, Math.round(r.width * d));
  cv.height = Math.max(1, Math.round((cv.dataset.h ? +cv.dataset.h : 110) * d));
  cv.style.width = r.width + 'px';
  cv.style.height = (cv.dataset.h ? +cv.dataset.h : 110) + 'px';
  return [cv.getContext('2d'), d, cv.width, cv.height];
}

function axes(ctx, d, w, h, pad, x0, x1, y0, y1, xlab, ylab) {
  ctx.strokeStyle = GRID; ctx.lineWidth = d; ctx.font = `${9*d}px ${FONT}`;
  ctx.fillStyle = DIM;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (h - pad.t - pad.b) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    const v = y1 - (y1 - y0) * i / 4;
    ctx.textAlign = 'right';
    ctx.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1), pad.l - 4*d, y + 3*d);
  }
  ctx.textAlign = 'center';
  for (let i = 0; i <= 4; i++) {
    const x = pad.l + (w - pad.l - pad.r) * i / 4;
    const v = x0 + (x1 - x0) * i / 4;
    ctx.fillText(Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(1), x, h - pad.b + 11*d);
  }
  if (xlab) ctx.fillText(xlab, (pad.l + w - pad.r) / 2, h - 1*d);
  if (ylab) { ctx.save(); ctx.translate(8*d, (pad.t + h - pad.b)/2);
              ctx.rotate(-Math.PI/2); ctx.fillText(ylab, 0, 0); ctx.restore(); }
}

/** Static x/y plot with one or more series. */
export function plot(cv, series, opt = {}) {
  const [ctx, d, w, h] = setup(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 42*d, r: 10*d, t: 8*d, b: 24*d };
  const all = series.filter(s => s.y && s.y.length);
  if (!all.length) { ctx.fillStyle = DIM; ctx.font = `${10*d}px ${FONT}`;
                     ctx.textAlign='center'; ctx.fillText('no data', w/2, h/2); return; }
  const xs = all.flatMap(s => s.x), ys = all.flatMap(s => s.y).filter(v => v != null);
  const x0 = opt.x0 ?? Math.min(...xs), x1 = opt.x1 ?? Math.max(...xs);
  let y0 = opt.y0 ?? Math.min(...ys), y1 = opt.y1 ?? Math.max(...ys);
  if (y1 - y0 < 1e-9) y1 = y0 + 1;
  const m = (y1 - y0) * 0.08; y0 -= m; y1 += m;
  const X = v => pad.l + (w - pad.l - pad.r) * (v - x0) / (x1 - x0 || 1);
  const Y = v => pad.t + (h - pad.t - pad.b) * (1 - (v - y0) / (y1 - y0));

  // phase bands behind the trace
  if (opt.bands) for (const [a, b, name] of opt.bands) {
    ctx.fillStyle = (opt.bandColor && opt.bandColor(name)) || 'rgba(120,140,165,.07)';
    ctx.fillRect(X(a), pad.t, Math.max(1, X(b) - X(a)), h - pad.t - pad.b);
  }
  axes(ctx, d, w, h, pad, x0, x1, y0, y1, opt.xlab, opt.ylab);

  for (const s of all) {
    ctx.strokeStyle = s.color || '#3FC1B0';
    ctx.lineWidth = (s.width || 1.6) * d;
    if (s.dash) ctx.setLineDash(s.dash.map(v => v * d)); else ctx.setLineDash([]);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < s.x.length; i++) {
      if (s.y[i] == null) { started = false; continue; }
      const px = X(s.x[i]), py = Y(s.y[i]);
      started ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
      started = true;
    }
    ctx.stroke(); ctx.setLineDash([]);
  }
  for (const mk of (opt.marks || [])) {
    ctx.strokeStyle = mk.color || '#F0A857'; ctx.lineWidth = d; ctx.setLineDash([3*d, 3*d]);
    ctx.beginPath(); ctx.moveTo(X(mk.x), pad.t); ctx.lineTo(X(mk.x), h - pad.b); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = mk.color || '#F0A857'; ctx.font = `${9*d}px ${FONT}`;
    ctx.textAlign = 'left'; ctx.fillText(mk.label, X(mk.x) + 3*d, pad.t + 10*d);
  }
}

/** Rolling live strip chart. */
export class Strip {
  constructor(cv, opt = {}) { this.cv = cv; this.opt = opt; this.data = []; this.n = opt.n || 240; }
  push(t, vals) {
    this.data.push([t, ...vals]);
    while (this.data.length > this.n) this.data.shift();
    this.draw();
  }
  reset() { this.data = []; this.draw(); }
  draw() {
    const [ctx, d, w, h] = setup(this.cv);
    ctx.clearRect(0, 0, w, h);
    if (this.data.length < 2) { ctx.fillStyle = DIM; ctx.font = `${10*d}px ${FONT}`;
      ctx.textAlign='center'; ctx.fillText('awaiting data', w/2, h/2); return; }
    const pad = { l: 40*d, r: 8*d, t: 7*d, b: 20*d };
    const ser = this.opt.series || [{ color:'#3FC1B0' }];
    const xs = this.data.map(r => r[0]);
    const ys = this.data.flatMap(r => r.slice(1)).filter(v => v != null);
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    let y0 = this.opt.y0 ?? Math.min(0, ...ys), y1 = this.opt.y1 ?? Math.max(...ys, 1);
    if (y1 - y0 < 1e-9) y1 = y0 + 1;
    const X = v => pad.l + (w - pad.l - pad.r) * (v - x0) / ((x1 - x0) || 1);
    const Y = v => pad.t + (h - pad.t - pad.b) * (1 - (v - y0) / (y1 - y0));
    axes(ctx, d, w, h, pad, x0 / 60, x1 / 60, y0, y1, null, null);
    ser.forEach((s, k) => {
      ctx.strokeStyle = s.color; ctx.lineWidth = 1.5 * d; ctx.beginPath();
      this.data.forEach((r, i) => { const v = r[k + 1];
        if (v == null) return; const px = X(r[0]), py = Y(v);
        i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
      ctx.stroke();
      const last = this.data[this.data.length - 1][k + 1];
      if (last != null) {
        ctx.fillStyle = s.color; ctx.font = `${9*d}px ${FONT}`; ctx.textAlign = 'left';
        ctx.fillText(`${s.label ?? ''} ${last.toFixed(s.dp ?? 0)}`, pad.l + 4*d, pad.t + 10*d + k*11*d);
      }
    });
  }
}
