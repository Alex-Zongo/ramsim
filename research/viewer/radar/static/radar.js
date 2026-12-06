/* RAMSim radar scope.
 *
 * THE POINT OF THIS FILE. State arrives ~12 times a second; the display draws
 * at the monitor's refresh rate and DEAD-RECKONS each aircraft forward from the
 * last known position and velocity. Nothing waits for a packet to move, so a
 * 4-second simulation step renders as continuous motion rather than a jump.
 */
const TILE = 'https://basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png';
const R = 6378137.0;

/* ---------- web mercator ---------- */
const merc = {
  x: lon => (lon + 180) / 360,
  y: lat => {
    const s = Math.sin(lat * Math.PI / 180);
    return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI);
  },
  lon: x => x * 360 - 180,
  lat: y => 90 - 360 * Math.atan(Math.exp((y - 0.5) * 2 * Math.PI)) / Math.PI,
};

class Scope {
  constructor(cv) {
    this.cv = cv; this.ctx = cv.getContext('2d');
    this.zoom = 8; this.cx = 0.5; this.cy = 0.5;      // mercator centre
    this.geo = null; this.state = null; this.prev = null;
    this.recvAt = 0; this.tiles = new Map(); this.sel = null;
    this.showRings = true; this.showLegs = true; this.showTrails = true;
    this.trails = new Map();
    this._drag = null;
    this._bind();
    requestAnimationFrame(() => this.frame());
  }

  _bind() {
    const cv = this.cv;
    cv.addEventListener('mousedown', e => {
      this._drag = { x: e.clientX, y: e.clientY, cx: this.cx, cy: this.cy, moved: false };
    });
    addEventListener('mousemove', e => {
      if (!this._drag) return;
      const s = this.scale();
      const dx = e.clientX - this._drag.x, dy = e.clientY - this._drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) this._drag.moved = true;
      this.cx = this._drag.cx - dx / s; this.cy = this._drag.cy - dy / s;
    });
    addEventListener('mouseup', e => {
      if (this._drag && !this._drag.moved) this.pick(e);
      this._drag = null;
    });
    cv.addEventListener('wheel', e => {
      e.preventDefault();
      const r = cv.getBoundingClientRect();
      const mx = e.clientX - r.left, my = e.clientY - r.top;
      const before = this.unproject(mx, my);
      this.zoom = Math.max(5, Math.min(13, this.zoom - Math.sign(e.deltaY) * 0.4));
      const after = this.unproject(mx, my);
      this.cx += before.x - after.x; this.cy += before.y - after.y;
    }, { passive: false });
  }

  scale() { return 256 * Math.pow(2, this.zoom); }
  project(mx, my) {
    const s = this.scale();
    return [(mx - this.cx) * s + this.cv.width / 2, (my - this.cy) * s + this.cv.height / 2];
  }
  projectLL(lat, lon) { return this.project(merc.x(lon), merc.y(lat)); }
  unproject(px, py) {
    const s = this.scale();
    return { x: (px - this.cv.width / 2) / s + this.cx, y: (py - this.cv.height / 2) / s + this.cy };
  }

  fit(ports) {
    if (!ports || !ports.length) return;
    const xs = ports.map(p => merc.x(p.lon)), ys = ports.map(p => merc.y(p.lat));
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const y0 = Math.min(...ys), y1 = Math.max(...ys);
    this.cx = (x0 + x1) / 2; this.cy = (y0 + y1) / 2;
    const w = this.cv.width / (x1 - x0 || 1e-6), h = this.cv.height / (y1 - y0 || 1e-6);
    this.zoom = Math.max(5, Math.min(12, Math.log2(Math.min(w, h) * 0.78 / 256)));
  }

  setGeometry(g) { this.geo = g; this.trails.clear(); this.fit(g.ports); }
  setState(s) {
    this.prev = this.state; this.state = s; this.recvAt = performance.now();
    if (this.showTrails) for (const a of s.ac) {
      let t = this.trails.get(a.id); if (!t) { t = []; this.trails.set(a.id, t); }
      t.push([a.lat, a.lon]); if (t.length > 90) t.shift();
    }
    const live = new Set(s.ac.map(a => a.id));
    for (const k of [...this.trails.keys()]) if (!live.has(k)) this.trails.delete(k);
  }

  pick(e) {
    if (!this.state) return;
    const r = this.cv.getBoundingClientRect();
    const mx = (e.clientX - r.left) * devicePixelRatio, my = (e.clientY - r.top) * devicePixelRatio;
    let best = null, bd = 26 * devicePixelRatio;
    for (const a of this.state.ac) {
      const p = this.dr(a); const [px, py] = this.projectLL(p.lat, p.lon);
      const d = Math.hypot(px - mx, py - my);
      if (d < bd) { bd = d; best = a.id; }
    }
    this.sel = best; if (window.onSelect) window.onSelect(best);
  }

  /* dead reckoning: advance from the last packet by elapsed wall time */
  dr(a) {
    const dt = (performance.now() - this.recvAt) / 1000;
    const k = Math.min(dt, 0.6);                     // never extrapolate far
    const dLat = (a.vy * k) / R * 180 / Math.PI;
    const dLon = (a.vx * k) / (R * Math.cos(a.lat * Math.PI / 180)) * 180 / Math.PI;
    return { lat: a.lat + dLat, lon: a.lon + dLon };
  }

  /* ---------- tiles ---------- */
  tile(z, x, y) {
    const k = `${z}/${x}/${y}`;
    let im = this.tiles.get(k);
    if (im === undefined) {
      im = new Image(); im.crossOrigin = 'anonymous';
      im.src = TILE.replace('{z}', z).replace('{x}', x).replace('{y}', y);
      im.onload = () => {}; this.tiles.set(k, im);
      if (this.tiles.size > 400) this.tiles.delete(this.tiles.keys().next().value);
    }
    return im.complete && im.naturalWidth ? im : null;
  }

  drawTiles() {
    const ctx = this.ctx, z = Math.round(this.zoom), n = Math.pow(2, z), s = 256 * Math.pow(2, this.zoom - z);
    const tl = this.unproject(0, 0), br = this.unproject(this.cv.width, this.cv.height);
    const x0 = Math.floor(tl.x * n), x1 = Math.ceil(br.x * n);
    const y0 = Math.floor(tl.y * n), y1 = Math.ceil(br.y * n);
    ctx.globalAlpha = 0.82;
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
      if (y < 0 || y >= n) continue;
      const im = this.tile(z, ((x % n) + n) % n, y); if (!im) continue;
      const [px, py] = this.project(x / n, y / n);
      ctx.drawImage(im, Math.round(px), Math.round(py), Math.ceil(s) + 1, Math.ceil(s) + 1);
    }
    ctx.globalAlpha = 1;
  }

  /* ---------- scene ---------- */
  frame() {
    const cv = this.cv, ctx = this.ctx;
    const w = cv.clientWidth * devicePixelRatio, h = cv.clientHeight * devicePixelRatio;
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    ctx.fillStyle = '#070A0F'; ctx.fillRect(0, 0, w, h);
    if (this.geo) { this.drawTiles(); this.drawLegs(); this.drawPorts(); }
    if (this.state) { this.drawTrails(); this.drawConflicts(); this.drawTraffic(); }
    requestAnimationFrame(() => this.frame());
  }

  drawLegs() {
    if (!this.showLegs) return;
    const ctx = this.ctx;
    ctx.strokeStyle = 'rgba(79,209,197,.13)'; ctx.lineWidth = 1 * devicePixelRatio;
    for (const l of this.geo.legs) {
      const [ax, ay] = this.projectLL(l.alat, l.alon), [bx, by] = this.projectLL(l.blat, l.blon);
      ctx.beginPath(); ctx.moveTo(ax, ay); ctx.lineTo(bx, by); ctx.stroke();
    }
  }

  drawPorts() {
    const ctx = this.ctx, dpr = devicePixelRatio;
    for (const p of this.geo.ports) {
      const [x, y] = this.projectLL(p.lat, p.lon);
      if (this.showRings) {
        ctx.strokeStyle = 'rgba(79,209,197,.17)'; ctx.lineWidth = 1 * dpr;
        for (const km of [10, 25]) {
          const r = km * 1000 * this.scale() / (2 * Math.PI * R) * Math.cos(p.lat * Math.PI / 180) * 2 * Math.PI;
          ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
        }
      }
      ctx.fillStyle = '#4FD1C5';
      ctx.beginPath(); ctx.arc(x, y, 4 * dpr, 0, 7); ctx.fill();
      ctx.strokeStyle = 'rgba(79,209,197,.5)'; ctx.lineWidth = 1 * dpr;
      ctx.beginPath(); ctx.arc(x, y, 7 * dpr, 0, 7); ctx.stroke();
      ctx.fillStyle = '#8FA3B8'; ctx.font = `${10 * dpr}px ui-monospace,monospace`;
      ctx.fillText(p.code, x + 10 * dpr, y + 4 * dpr);
    }
  }

  drawTrails() {
    if (!this.showTrails) return;
    const ctx = this.ctx;
    ctx.lineWidth = 1 * devicePixelRatio;
    for (const [id, pts] of this.trails) {
      if (pts.length < 2) continue;
      ctx.strokeStyle = id === this.sel ? 'rgba(79,209,197,.55)' : 'rgba(107,122,141,.22)';
      ctx.beginPath();
      pts.forEach((p, i) => { const [x, y] = this.projectLL(p[0], p[1]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke();
    }
  }

  drawConflicts() {
    const ctx = this.ctx, dpr = devicePixelRatio;
    for (const c of this.state.conflicts) {
      const [x, y] = this.projectLL(c.lat, c.lon);
      const fade = Math.max(0, 1 - c.age / 90);
      const col = c.kind === 'intrusion' ? '252,129,129' : '246,173,85';
      ctx.strokeStyle = `rgba(${col},${0.75 * fade})`; ctx.lineWidth = 1.4 * dpr;
      const r = (10 + 16 * (1 - fade)) * dpr;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
      if (c.kind === 'intrusion') {
        ctx.beginPath(); ctx.moveTo(x - r, y); ctx.lineTo(x + r, y);
        ctx.moveTo(x, y - r); ctx.lineTo(x, y + r); ctx.stroke();
      }
    }
  }

  drawTraffic() {
    const ctx = this.ctx, dpr = devicePixelRatio;
    const PH = { climb: '#63B3ED', cruise: '#4FD1C5', descent: '#9F7AEA',
                 tma_hold: '#F6AD55', approach: '#68D391' };
    for (const a of this.state.ac) {
      const p = this.dr(a);
      const [x, y] = this.projectLL(p.lat, p.lon);
      const sel = a.id === this.sel;
      const low = a.soc < 30;
      const col = low ? '#FC8181' : (PH[a.ph] || '#4FD1C5');
      const hd = a.hdg * Math.PI / 180;

      // velocity leader: where it will be in 60 s
      const lead = 60 * (a.gs * 0.5144) * this.scale() / (2 * Math.PI * R) * 2 * Math.PI;
      ctx.strokeStyle = sel ? col : 'rgba(136,153,173,.42)';
      ctx.lineWidth = (sel ? 1.6 : 1) * dpr;
      ctx.beginPath(); ctx.moveTo(x, y);
      ctx.lineTo(x + Math.cos(hd - Math.PI / 2) * lead, y + Math.sin(hd - Math.PI / 2) * lead);
      ctx.stroke();

      // chevron, pointing along track
      ctx.save(); ctx.translate(x, y); ctx.rotate(hd);
      ctx.fillStyle = col;
      const s = (sel ? 7.5 : 6) * dpr;
      ctx.beginPath(); ctx.moveTo(0, -s); ctx.lineTo(s * .72, s * .78);
      ctx.lineTo(0, s * .36); ctx.lineTo(-s * .72, s * .78); ctx.closePath(); ctx.fill();
      ctx.restore();

      if (sel) { ctx.strokeStyle = col; ctx.lineWidth = 1.2 * dpr;
        ctx.beginPath(); ctx.arc(x, y, 14 * dpr, 0, 7); ctx.stroke(); }

      // data block, offset so it does not sit on the track
      const bx = x + 13 * dpr, by = y - 13 * dpr;
      ctx.font = `${9.5 * dpr}px ui-monospace,monospace`;
      ctx.fillStyle = sel ? '#E6EDF5' : '#9FB0C4';
      ctx.fillText(a.cs, bx, by);
      ctx.fillStyle = low ? '#FC8181' : '#73839A';
      ctx.fillText(`${String(Math.round(a.alt)).padStart(3)}m ${Math.round(a.gs)}kt`, bx, by + 11 * dpr);
      if (sel || low) ctx.fillText(`${a.soc.toFixed(0)}% ${a.o}>${a.d}`, bx, by + 22 * dpr);
    }
  }
}
window.Scope = Scope;
