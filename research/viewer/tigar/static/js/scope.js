/* scope.js -- the situation display.
 *
 * Targets are dead-reckoned from the last packet's position and velocity, so
 * motion is continuous at the monitor's refresh rate regardless of how coarse
 * the simulation step is. All geographic maths is delegated to geo.js.
 */
import { View, Tiles, PROVIDERS, mx, my } from './geo.js';

const PHASE = { climb:'#5AA9E6', cruise:'#3FC1B0', descent:'#A78BFA',
                tma_hold:'#F0A857', approach:'#5FD08A' };
// terminal-procedure stages (engine._stage); override the phase colour
const STAGE = { dep:'#9AA5B1', term:'#5AA9E6', hold0:'#F0A857', hold1:'#A78BFA',
                exit:'#5FD08A', final:'#E0605A' };


export class Scope {
  constructor(canvas) {
    this.cv = canvas; this.ctx = canvas.getContext('2d');
    this.view = new View(); this.tiles = new Tiles('esri_dark');
    this.geo = null; this.state = null; this.recvAt = 0;
    // Safety events of the whole run, drawn persistently. The live
    // conflict flashes in _events() fade after two minutes, which is right
    // for situational awareness and useless for finding the pattern; these
    // accumulate so a cluster at one vertiport is visible at a glance.
    this.safety = [];
    this.sel = null; this.hover = null; this.trails = new Map();
    this.caption = null;           // [title, subtitle] during the recorded tour
    this.opt = { proc:true, rings:true, legs:true, trails:true, blocks:true, leaders:true,
                 fixes:true, symbol:'chevron' };
    this._needFit = false; this._drag = null;
    this.onSelect = null; this.onPort = null; this.probe = null;
    this.selPort = null; this.hoverPort = null;
    this.tiles.onload = () => {};
    this._bind();
    new ResizeObserver(() => this._size()).observe(canvas.parentElement);
    this._size();
    requestAnimationFrame(() => this._frame());
  }

  _size() {
    const r = this.cv.parentElement.getBoundingClientRect();
    const d = Math.min(devicePixelRatio || 1, 2);
    this.cv.width = Math.max(1, Math.round(r.width * d));
    this.cv.height = Math.max(1, Math.round(r.height * d));
    this.cv.style.width = r.width + 'px'; this.cv.style.height = r.height + 'px';
    this.dpr = d;
    this.view.resize(this.cv.width, this.cv.height);
    if (this._needFit) this._tryFit();
  }

  _tryFit() {
    if (this.geo && this.geo.ports && this.view.fit(this.geo.ports)) this._needFit = false;
  }

  _bind() {
    const c = this.cv;
    c.addEventListener('pointerdown', e => {
      c.setPointerCapture(e.pointerId);
      // keep the ORIGIN as well as the last point: "did this gesture move" is a
      // question about total displacement, not about one event's delta.
      this._drag = { x:e.clientX, y:e.clientY, ox:e.clientX, oy:e.clientY, moved:false };
    });
    c.addEventListener('pointermove', e => {
      const p = this._pt(e);
      this.hover = this._hit(p.x, p.y);
      this.hoverPort = this.hover === null ? this._hitPort(p.x, p.y) : null;
      c.style.cursor = (this.hover !== null || this.hoverPort)
        ? 'pointer' : (this._drag ? 'grabbing' : 'crosshair');
      if (!this._drag) return;
      const dx = (e.clientX - this._drag.x) * this.dpr, dy = (e.clientY - this._drag.y) * this.dpr;
      // total displacement in CSS pixels, with a tolerance a real click survives
      if (Math.hypot(e.clientX - this._drag.ox, e.clientY - this._drag.oy) > 5)
        this._drag.moved = true;
      this.view.panBy(dx, dy);
      this._drag.x = e.clientX; this._drag.y = e.clientY;
    });
    c.addEventListener('pointerup', e => {
      if (this._drag && !this._drag.moved) {
        const p = this._pt(e);
        const port = this._hitPort(p.x, p.y);        // vertiports take priority:
        if (port) {                                   // they are the larger target
          this.selPort = port;
          if (this.onPort) this.onPort(port);
        } else {
          this.sel = this._hit(p.x, p.y);
          if (this.sel !== null) { this.selPort = null; if (this.onPort) this.onPort(null); }
          if (this.onSelect) this.onSelect(this.sel);
        }
      }
      this._drag = null;
    });
    c.addEventListener('wheel', e => {
      e.preventDefault();
      const p = this._pt(e);
      this.view.zoomAt(p.x, p.y, -Math.sign(e.deltaY) * 0.35);
    }, { passive:false });
  }

  _pt(e) {
    const r = this.cv.getBoundingClientRect();
    return { x:(e.clientX - r.left) * this.dpr, y:(e.clientY - r.top) * this.dpr };
  }

  _hit(px, py) {
    if (!this.state) return null;
    let best = null, bd = 22 * this.dpr;
    for (const a of this.state.ac) {
      const p = this._dr(a);
      const [x, y] = this.view.ll(p.lat, p.lon);
      const d = Math.hypot(x - px, y - py);
      if (d < bd) { bd = d; best = a.id; }
    }
    return best;
  }

  _hitPort(px, py) {
    if (!this.geo || !this.geo.ports) return null;
    let best = null, bd = 26 * this.dpr;
    for (const p of this.geo.ports) {
      const [x, y] = this.view.ll(p.lat, p.lon);
      const d = Math.hypot(x - px, y - py);
      if (d < bd) { bd = d; best = p.code; }
    }
    return best;
  }

  setGeometry(g) {
    this.geo = g; this.trails.clear(); this._needFit = true; this._tryFit();
  }

  setState(s) {
    this.state = s; this.recvAt = performance.now();
    if (this.opt.trails) {
      for (const a of s.ac) {
        let t = this.trails.get(a.id); if (!t) { t = []; this.trails.set(a.id, t); }
        const last = t[t.length - 1];
        if (!last || Math.abs(last[0] - a.lat) > 2e-4 || Math.abs(last[1] - a.lon) > 2e-4)
          t.push([a.lat, a.lon]);
        if (t.length > 120) t.shift();
      }
      const live = new Set(s.ac.map(a => a.id));
      for (const k of [...this.trails.keys()]) if (!live.has(k)) this.trails.delete(k);
    }
  }

  /* dead reckoning, capped so a stalled stream cannot fling targets away */
  _dr(a) {
    const dt = Math.min((performance.now() - this.recvAt) / 1000, 0.5);
    const Rm = 6378137.0;
    return { lat: a.lat + (a.vy * dt) / Rm * 180 / Math.PI,
             lon: a.lon + (a.vx * dt) / (Rm * Math.cos(a.lat * Math.PI/180)) * 180 / Math.PI };
  }

  fit() { this._needFit = true; this._tryFit(); }

  _frame() {
    const ctx = this.ctx, v = this.view;
    ctx.fillStyle = '#060A10'; ctx.fillRect(0, 0, v.w, v.h);
    if (this.geo) {
      ctx.globalAlpha = this.tiles.p.alpha; this.tiles.draw(ctx, v); ctx.globalAlpha = 1;
      this._legs(); this._fixes(); this._procedure(); this._ports();
    }
    if (this.geo) this._safety();
    if (this.state) { this._trails(); this._events(); this._traffic(); }
    if (this.probe) this._probe();
    this._scaleBar();
    if (this.caption) this._caption();
    requestAnimationFrame(() => this._frame());
  }

  /** Centre the view on a point without changing zoom. */
  centreOn(lat, lon) { this.view.cx = mx(lon); this.view.cy = my(lat); }

  _safety() {
    if (!this.safety || !this.safety.length) return;
    const ctx = this.ctx, v = this.view;
    for (const e of this.safety) {
      const p = v.ll(e.lat, e.lon);
      if (p[0] < -20 || p[1] < -20 || p[0] > v.w + 20 || p[1] > v.h + 20) continue;
      const col = e.colour || '#EF6D6D';
      // hollow ring so it reads as an annotation, not as traffic
      ctx.strokeStyle = col; ctx.lineWidth = 1.4; ctx.globalAlpha = 0.85;
      ctx.beginPath(); ctx.arc(p[0], p[1], 5.5, 0, 2 * Math.PI); ctx.stroke();
      ctx.globalAlpha = 0.18; ctx.fillStyle = col; ctx.fill();
      ctx.globalAlpha = 1;
    }
  }

  _legs() {
    if (!this.opt.legs) return;
    const ctx = this.ctx;
    ctx.strokeStyle = 'rgba(63,193,176,.10)'; ctx.lineWidth = this.dpr;
    ctx.beginPath();
    for (const l of this.geo.legs) {
      const [ax, ay] = this.view.ll(l.a[0], l.a[1]);
      const [bx, by] = this.view.ll(l.b[0], l.b[1]);
      ctx.moveTo(ax, ay); ctx.lineTo(bx, by);
    }
    ctx.stroke();
  }

  /* Terminal procedure (docs/TERMINAL_PROCEDURE.md): final approach course,
     IAF, slotted holding pattern with live slots, exit window, gates and join
     legs, departure course. Drawn only once a pattern is a few pixels wide. */
  _procedure() {
    if (!this.opt.proc || !this.geo.proc || !this.geo.proc.length) return;
    const ctx = this.ctx, v = this.view, d = this.dpr;
    const line = (pts, col, w, dash) => {
      ctx.strokeStyle = col; ctx.lineWidth = w * d; ctx.setLineDash(dash || []);
      ctx.beginPath();
      pts.forEach((q, i) => { const [x, y] = v.ll(q[0], q[1]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.stroke(); ctx.setLineDash([]);
    };
    const slots = (this.state && this.state.slots) || {};
    for (const p of this.geo.proc) {
      const [fx, fy] = v.ll(p.iaf[0], p.iaf[1]);
      if (fx < -200 || fy < -200 || fx > v.w + 200 || fy > v.h + 200) continue;
      if (v.metresToPx(1200, p.iaf[0]) < 3) {               // too small: IAF tick only
        ctx.fillStyle = 'rgba(224,96,90,.7)'; ctx.fillRect(fx - d, fy - d, 2 * d, 2 * d);
        continue;
      }
      line(p.dep, 'rgba(150,160,175,.45)', 1, [3 * d, 3 * d]);
      line(p.final, 'rgba(224,96,90,.9)', 1.6);
      line(p.pattern, 'rgba(240,168,87,.75)', 1.2);
      line(p.exit, 'rgba(95,208,138,.75)', 3);
      for (const g of p.gates) {
        line([g.pre, g.gate], 'rgba(90,169,230,.7)', 1, [4 * d, 3 * d]);
        const [gx, gy] = v.ll(g.gate[0], g.gate[1]);
        ctx.fillStyle = 'rgba(90,169,230,.95)'; ctx.fillRect(gx - 2.5 * d, gy - 2.5 * d, 5 * d, 5 * d);
        ctx.font = `${9 * d}px ui-monospace,Menlo,monospace`;
        ctx.fillText(g.name, gx + 5 * d, gy - 4 * d);
      }
      // IAF: open triangle
      const r = 5 * d;
      ctx.strokeStyle = 'rgba(224,96,90,.95)'; ctx.lineWidth = 1.3 * d;
      ctx.beginPath(); ctx.moveTo(fx, fy - r); ctx.lineTo(fx + r * .87, fy + r * .5);
      ctx.lineTo(fx - r * .87, fy + r * .5); ctx.closePath(); ctx.stroke();
      // live slots: hollow = free, filled = occupied on level 0, ring = level 1
      for (const q of (slots[p.code] || [])) {
        const [sx, sy] = v.ll(q[0], q[1]);
        ctx.beginPath(); ctx.arc(sx, sy, 2.4 * d, 0, 7);
        if (q[2]) { ctx.fillStyle = 'rgba(240,168,87,.95)'; ctx.fill(); }
        else { ctx.strokeStyle = 'rgba(240,168,87,.55)'; ctx.lineWidth = d; ctx.stroke(); }
        if (q[3]) {
          ctx.strokeStyle = 'rgba(167,139,250,.95)'; ctx.lineWidth = 1.2 * d;
          ctx.beginPath(); ctx.arc(sx, sy, 4.6 * d, 0, 7); ctx.stroke();
        }
      }
    }
  }

  _fixes() {
    if (!this.opt.fixes || !this.geo.fixes) return;
    const ctx = this.ctx, d = this.dpr;
    for (const f of this.geo.fixes) {
      const [x, y] = this.view.ll(f.lat, f.lon);
      if (x < -60 || y < -60 || x > this.view.w + 60 || y > this.view.h + 60) continue;
      ctx.strokeStyle = 'rgba(150,170,200,.62)'; ctx.lineWidth = 1.2 * d;
      if (f.kind === 'rnav') {
        // RNAV waypoint: open triangle, the chart convention
        const r = 5 * d;
        ctx.beginPath();
        ctx.moveTo(x, y - r); ctx.lineTo(x + r * .87, y + r * .5);
        ctx.lineTo(x - r * .87, y + r * .5); ctx.closePath(); ctx.stroke();
      } else {
        // ground navaid (VOR/VORTAC): hexagon with a centre dot
        const r = 5.5 * d;
        ctx.beginPath();
        for (let i = 0; i < 6; i++) {
          const a = Math.PI / 6 + i * Math.PI / 3;
          const px = x + r * Math.cos(a), py = y + r * Math.sin(a);
          i ? ctx.lineTo(px, py) : ctx.moveTo(px, py);
        }
        ctx.closePath(); ctx.stroke();
        ctx.fillStyle = 'rgba(150,170,200,.62)';
        ctx.beginPath(); ctx.arc(x, y, 1.4 * d, 0, 7); ctx.fill();
      }
      ctx.fillStyle = 'rgba(150,170,200,.72)';
      ctx.font = `${9 * d}px ui-monospace,Menlo,monospace`;
      ctx.fillText(f.name, x + 8 * d, y - 6 * d);
    }
  }

  _ports() {
    const ctx = this.ctx, d = this.dpr, load = (this.state && this.state.ports) || {};
    for (const p of this.geo.ports) {
      const [x, y] = this.view.ll(p.lat, p.lon);
      if (x < -80 || y < -80 || x > this.view.w + 80 || y > this.view.h + 80) continue;
      if (this.opt.rings) {
        ctx.strokeStyle = 'rgba(63,193,176,.13)'; ctx.lineWidth = d;
        for (const km of [10, 25]) {
          const r = this.view.metresToPx(km * 1000, p.lat);
          if (r > 6) { ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke(); }
        }
      }
      const l = load[p.code] || { inbound:0, holding:0 };
      if (p.code === this.selPort || p.code === this.hoverPort) {
        const on = p.code === this.selPort;
        ctx.strokeStyle = on ? 'rgba(63,193,176,.95)' : 'rgba(63,193,176,.45)';
        ctx.lineWidth = (on ? 1.8 : 1.2) * d;
        ctx.beginPath(); ctx.arc(x, y, 13 * d, 0, 7); ctx.stroke();
        if (on) {
          ctx.setLineDash([3 * d, 3 * d]);
          ctx.beginPath(); ctx.arc(x, y, 17 * d, 0, 7); ctx.stroke();
          ctx.setLineDash([]);
        }
      }
      ctx.fillStyle = l.holding ? '#F0A857' : '#3FC1B0';
      ctx.beginPath(); ctx.arc(x, y, 3.5 * d, 0, 7); ctx.fill();
      ctx.strokeStyle = l.holding ? 'rgba(240,168,87,.55)' : 'rgba(63,193,176,.45)';
      ctx.lineWidth = 1.2 * d;
      ctx.beginPath(); ctx.arc(x, y, 7 * d, 0, 7); ctx.stroke();
      ctx.font = `${10 * d}px ui-monospace,Menlo,monospace`;
      ctx.fillStyle = '#93A4B8'; ctx.fillText(p.code, x + 10 * d, y + 3.5 * d);
      if (l.inbound) {
        ctx.fillStyle = l.holding ? '#F0A857' : '#5D6E82';
        ctx.fillText(`${l.inbound}${l.holding ? '/' + l.holding + 'H' : ''}`,
                     x + 10 * d, y + 15 * d);
      }
    }
  }

  _trails() {
    if (!this.opt.trails) return;
    const ctx = this.ctx;
    ctx.lineWidth = this.dpr;
    for (const [id, pts] of this.trails) {
      if (pts.length < 2) continue;
      ctx.strokeStyle = id === this.sel ? 'rgba(63,193,176,.50)' : 'rgba(93,110,130,.20)';
      ctx.beginPath();
      for (let i = 0; i < pts.length; i++) {
        const [x, y] = this.view.ll(pts[i][0], pts[i][1]);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      }
      ctx.stroke();
    }
  }

  _events() {
    const ctx = this.ctx, d = this.dpr;
    for (const e of this.state.events) {
      const [x, y] = this.view.ll(e.lat, e.lon);
      const fade = Math.max(0, 1 - e.age / 120);
      if (fade <= 0) continue;
      if (e.kind === 'intrusion') {
        ctx.strokeStyle = `rgba(239,109,109,${0.85 * fade})`; ctx.lineWidth = 1.5 * d;
        const r = (9 + 20 * (1 - fade)) * d;
        ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(x - r * .7, y - r * .7); ctx.lineTo(x + r * .7, y + r * .7);
        ctx.moveTo(x + r * .7, y - r * .7); ctx.lineTo(x - r * .7, y + r * .7);
        ctx.stroke();
      } else {
        ctx.strokeStyle = `rgba(240,168,87,${0.5 * fade})`; ctx.lineWidth = d;
        ctx.beginPath(); ctx.arc(x, y, 7 * d, 0, 7); ctx.stroke();
      }
    }
  }

  _traffic() {
    const ctx = this.ctx, d = this.dpr;
    for (const a of this.state.ac) {
      const p = this._dr(a);
      const [x, y] = this.view.ll(p.lat, p.lon);
      if (x < -120 || y < -120 || x > this.view.w + 120 || y > this.view.h + 120) continue;
      const sel = a.id === this.sel, hov = a.id === this.hover;
      const low = a.soc < 30;
      const col = low ? '#EF6D6D' : (STAGE[a.st] || PHASE[a.ph] || '#3FC1B0');
      const hd = a.hdg * Math.PI / 180;

      if (this.opt.leaders) {                       // 60 s velocity leader
        const len = this.view.metresToPx(60 * a.gs * 0.5144, p.lat);
        ctx.strokeStyle = sel ? col : 'rgba(140,158,180,.38)';
        ctx.lineWidth = (sel ? 1.6 : 1) * d;
        ctx.beginPath(); ctx.moveTo(x, y);
        ctx.lineTo(x + Math.sin(hd) * len, y - Math.cos(hd) * len);
        ctx.stroke();
      }

      const s = (sel ? 7 : 5.5) * d;
      ctx.fillStyle = col;
      if (this.opt.symbol === 'dot') {
        ctx.beginPath(); ctx.arc(x, y, s * 0.62, 0, 7); ctx.fill();
      } else {
        // hdg is a COMPASS bearing: 0 = north = up, increasing clockwise, which
        // is exactly what canvas rotate() does to a shape drawn pointing at -y.
        ctx.save(); ctx.translate(x, y); ctx.rotate(hd);
        ctx.beginPath(); ctx.moveTo(0, -s); ctx.lineTo(s * .70, s * .80);
        ctx.lineTo(0, s * .34); ctx.lineTo(-s * .70, s * .80); ctx.closePath(); ctx.fill();
        ctx.restore();
      }

      if (sel || hov) {
        ctx.strokeStyle = col; ctx.lineWidth = 1.2 * d;
        ctx.beginPath(); ctx.arc(x, y, 13 * d, 0, 7); ctx.stroke();
      }
      if (this.opt.blocks || sel) {
        const bx = x + 12 * d, by = y - 11 * d;
        ctx.font = `${9.5 * d}px ui-monospace,Menlo,monospace`;
        ctx.fillStyle = sel ? '#E9F0F7' : '#A6B6C8';
        ctx.fillText(a.cs, bx, by);
        ctx.fillStyle = low ? '#EF6D6D' : '#73839A';
        ctx.fillText(`${Math.round(a.alt)}m ${Math.round(a.gs)}kt`, bx, by + 10.5 * d);
        if (sel) ctx.fillText(`${a.soc.toFixed(0)}% ${a.o}→${a.d}`, bx, by + 21 * d);
      }
    }
  }

  /* The tactical probe: the pair, their closest point of approach, the
   * protected zone the resolver is trying to restore, and the commanded
   * velocity change drawn as a vector off the giving-way aircraft. */
  _probe() {
    const ctx = this.ctx, d = this.dpr, p = this.probe;
    if (!p || p.error) return;
    const A = this.view.ll(p.a.lat, p.a.lon), B = this.view.ll(p.b.lat, p.b.lon);
    const Ac = this.view.ll(p.a_cpa[0], p.a_cpa[1]), Bc = this.view.ll(p.b_cpa[0], p.b_cpa[1]);
    const giverIsA = p.giver === p.a.id;
    const G = giverIsA ? A : B, Gc = giverIsA ? Ac : Bc;
    const I = giverIsA ? B : A, Ic = giverIsA ? Bc : Ac;

    ctx.save();
    // extrapolated tracks to CPA
    ctx.setLineDash([5 * d, 4 * d]); ctx.lineWidth = 1.2 * d;
    ctx.strokeStyle = 'rgba(239,109,109,.75)';
    ctx.beginPath(); ctx.moveTo(G[0], G[1]); ctx.lineTo(Gc[0], Gc[1]); ctx.stroke();
    ctx.strokeStyle = 'rgba(150,170,200,.65)';
    ctx.beginPath(); ctx.moveTo(I[0], I[1]); ctx.lineTo(Ic[0], Ic[1]); ctx.stroke();
    ctx.setLineDash([]);

    // the protected zone, on the intruder at CPA
    const r = this.view.metresToPx(p.R_eff, p.b.lat);
    ctx.strokeStyle = 'rgba(90,169,230,.85)'; ctx.lineWidth = 1.4 * d;
    ctx.beginPath(); ctx.arc(Ic[0], Ic[1], r, 0, 7); ctx.stroke();
    ctx.fillStyle = 'rgba(90,169,230,.07)'; ctx.fill();

    // the miss at CPA -- the thing that is too small
    ctx.strokeStyle = 'rgba(239,109,109,.95)'; ctx.lineWidth = 1.8 * d;
    ctx.beginPath(); ctx.moveTo(Gc[0], Gc[1]); ctx.lineTo(Ic[0], Ic[1]); ctx.stroke();
    for (const C of [Gc, Ic]) {
      ctx.beginPath(); ctx.arc(C[0], C[1], 3.5 * d, 0, 7);
      ctx.fillStyle = '#EF6D6D'; ctx.fill();
    }
    const mid = [(Gc[0] + Ic[0]) / 2, (Gc[1] + Ic[1]) / 2];
    ctx.font = `${10 * d}px ui-monospace,Menlo,monospace`;
    ctx.fillStyle = '#EF6D6D'; ctx.textAlign = 'center';
    ctx.fillText(`${p.d_cpa.toFixed(0)} m @ CPA`, mid[0], mid[1] - 8 * d);
    ctx.textAlign = 'left';

    // the commanded delta-v, off the giving-way aircraft
    if (p.dv) {
      const k = this.view.metresToPx(p.dv.mag * 45, p.a.lat);   // 45 s of the push
      const ang = Math.atan2(p.dv.x, p.dv.y);                   // compass-style
      const ex = G[0] + Math.sin(ang) * k, ey = G[1] - Math.cos(ang) * k;
      ctx.strokeStyle = '#F0A857'; ctx.fillStyle = '#F0A857'; ctx.lineWidth = 2.2 * d;
      ctx.beginPath(); ctx.moveTo(G[0], G[1]); ctx.lineTo(ex, ey); ctx.stroke();
      const h = 6 * d, a2 = Math.atan2(ey - G[1], ex - G[0]);
      ctx.beginPath(); ctx.moveTo(ex, ey);
      ctx.lineTo(ex - h * Math.cos(a2 - 0.42), ey - h * Math.sin(a2 - 0.42));
      ctx.lineTo(ex - h * Math.cos(a2 + 0.42), ey - h * Math.sin(a2 + 0.42));
      ctx.closePath(); ctx.fill();
      ctx.font = `${9.5 * d}px ui-monospace,Menlo,monospace`;
      ctx.fillText(`\u0394v ${p.dv.mag.toFixed(1)} m/s`, ex + 6 * d, ey);
    }
    // label the roles
    ctx.font = `${10 * d}px ui-monospace,Menlo,monospace`;
    ctx.fillStyle = '#EF6D6D';
    ctx.fillText('GIVES WAY', G[0] + 12 * d, G[1] + 22 * d);
    ctx.fillStyle = '#96AAC8';
    ctx.fillText('holds course', I[0] + 12 * d, I[1] + 22 * d);
    ctx.restore();
  }

  /* Caption for the recorded tour: a title and a line of explanation,
     bottom-left, on a dark plate so it reads over any basemap. */
  _caption() {
    const ctx = this.ctx, d = this.dpr, v = this.view;
    const [title, sub] = this.caption;
    const pad = 14 * d, x = 18 * d;
    ctx.font = `600 ${17 * d}px ui-sans-serif,system-ui,sans-serif`;
    const w1 = ctx.measureText(title).width;
    ctx.font = `${13 * d}px ui-sans-serif,system-ui,sans-serif`;
    const w2 = sub ? ctx.measureText(sub).width : 0;
    const w = Math.max(w1, w2) + 2 * pad, h = (sub ? 54 : 34) * d;
    const y = 18 * d;                       // top-left, clear of pads and labels
    ctx.fillStyle = 'rgba(6,10,16,.82)'; ctx.fillRect(x, y, w, h);
    ctx.fillStyle = '#E6EDF3';
    ctx.font = `600 ${17 * d}px ui-sans-serif,system-ui,sans-serif`;
    ctx.fillText(title, x + pad, y + 23 * d);
    if (sub) {
      ctx.fillStyle = '#93A4B8';
      ctx.font = `${13 * d}px ui-sans-serif,system-ui,sans-serif`;
      ctx.fillText(sub, x + pad, y + 43 * d);
    }
  }

  _scaleBar() {
    const ctx = this.ctx, d = this.dpr;
    const lat = this.geo ? this.geo.lat0 : 36;
    let km = 100;
    for (const c of [1, 2, 5, 10, 20, 50, 100, 200, 500]) {
      if (this.view.metresToPx(c * 1000, lat) > 70 * d) { km = c; break; }
    }
    const w = this.view.metresToPx(km * 1000, lat);
    const x = 14 * d, y = this.view.h - 16 * d;
    ctx.strokeStyle = 'rgba(200,215,230,.55)'; ctx.lineWidth = 1.2 * d;
    ctx.beginPath();
    ctx.moveTo(x, y - 4 * d); ctx.lineTo(x, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y - 4 * d);
    ctx.stroke();
    ctx.fillStyle = 'rgba(200,215,230,.75)';
    ctx.font = `${9.5 * d}px ui-monospace,Menlo,monospace`;
    ctx.fillText(`${km} km`, x + w + 6 * d, y);
  }
}
