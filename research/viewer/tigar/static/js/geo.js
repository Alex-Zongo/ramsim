/* geo.js -- web mercator, one place, done once.
 *
 * The previous attempt scattered the metres->pixels conversion through the
 * drawing code and got it wrong (range rings were out by orders of magnitude),
 * and computed the initial zoom from a canvas that had not been sized yet.
 * Everything geographic lives here now, and View.fit() refuses to run until it
 * has been told the viewport size.
 */
export const R = 6378137.0;                     // mercator sphere radius [m]
export const TILE_PX = 256;

export const mx  = lon => (lon + 180) / 360;
export const my  = lat => { const s = Math.sin(lat * Math.PI / 180);
                            return 0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI); };
export const lonOf = x => x * 360 - 180;
export const latOf = y => 90 - 360 * Math.atan(Math.exp((y - 0.5) * 2 * Math.PI)) / Math.PI;

export class View {
  constructor() { this.z = 8; this.cx = 0.5; this.cy = 0.5; this.w = 0; this.h = 0; }

  resize(w, h) { this.w = w; this.h = h; }

  /** world pixels across the whole map at this zoom */
  get worldPx() { return TILE_PX * Math.pow(2, this.z); }

  toScreen(x, y) {                               // mercator unit -> device px
    const s = this.worldPx;
    return [(x - this.cx) * s + this.w / 2, (y - this.cy) * s + this.h / 2];
  }
  ll(lat, lon) { return this.toScreen(mx(lon), my(lat)); }

  toWorld(px, py) {                              // device px -> mercator unit
    const s = this.worldPx;
    return { x: (px - this.w / 2) / s + this.cx, y: (py - this.h / 2) / s + this.cy };
  }

  /** ground metres -> device pixels, at a given latitude.
   *  One mercator unit spans 2*PI*R metres of EQUATORIAL arc; at latitude L the
   *  ground distance per unit shrinks by cos(L). This is the conversion the old
   *  code mangled. */
  metresToPx(m, lat) {
    return m * this.worldPx / (2 * Math.PI * R * Math.cos(lat * Math.PI / 180));
  }

  zoomAt(px, py, dz) {
    const before = this.toWorld(px, py);
    this.z = Math.max(4, Math.min(14, this.z + dz));
    const after = this.toWorld(px, py);
    this.cx += before.x - after.x; this.cy += before.y - after.y;
  }

  panBy(dx, dy) { const s = this.worldPx; this.cx -= dx / s; this.cy -= dy / s; }

  /** Frame a set of {lat,lon}. Returns false if the viewport is not sized yet,
   *  so the caller can retry rather than silently computing log2(0). */
  fit(pts, padding = 0.80) {
    if (!this.w || !this.h || !pts || !pts.length) return false;
    const xs = pts.map(p => mx(p.lon)), ys = pts.map(p => my(p.lat));
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    const y0 = Math.min(...ys), y1 = Math.max(...ys);
    this.cx = (x0 + x1) / 2; this.cy = (y0 + y1) / 2;
    const dx = Math.max(x1 - x0, 1e-9), dy = Math.max(y1 - y0, 1e-9);
    const z = Math.log2(Math.min(this.w / dx, this.h / dy) * padding / TILE_PX);
    this.z = Math.max(4, Math.min(13, z));
    return true;
  }
}

/* ---- tiles --------------------------------------------------------------
 * All keyless. Esri serves {z}/{y}/{x} (row before column), everyone else
 * serves {z}/{x}/{y}; getting that backwards silently yields a scrambled map,
 * so the order is part of the provider record rather than assumed.
 */
export const PROVIDERS = {
  esri_dark:  { label:'Esri Dark Gray', esri:true,
    url:'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
    alpha:0.92, max:16 },
  esri_topo:  { label:'Esri Topographic', esri:true,
    url:'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
    alpha:0.70, max:19 },
  esri_image: { label:'Esri Imagery', esri:true,
    url:'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    alpha:0.78, max:19 },
  osm:        { label:'OpenStreetMap', esri:false,
    url:'https://tile.openstreetmap.org/{z}/{x}/{y}.png', alpha:0.62, max:19 },
  none:       { label:'No basemap', esri:false, url:null, alpha:1, max:19 },
};

export class Tiles {
  constructor(key) { this.setProvider(key); this.cache = new Map(); this.onload = null; }
  setProvider(key) {
    this.p = PROVIDERS[key] || PROVIDERS.esri_dark;
    this.url = this.p.url;
    this.cache = new Map();
  }
  get(z, x, y) {
    if (!this.url) return null;
    const k = z + '/' + x + '/' + y;
    let im = this.cache.get(k);
    if (im === undefined) {
      im = new Image();                          // no crossOrigin: we only draw,
      im.onload = () => this.onload && this.onload();   // never read pixels back
      im.onerror = () => { im.failed = true; };
      im.src = this.url.replace('{z}', z).replace('{x}', x).replace('{y}', y);
      this.cache.set(k, im);
      if (this.cache.size > 600) this.cache.delete(this.cache.keys().next().value);
    }
    return (im.complete && im.naturalWidth && !im.failed) ? im : null;
  }
  draw(ctx, view) {
    if (!this.url) return;
    const z = Math.max(0, Math.min(this.p.max, Math.round(view.z)));
    const n = Math.pow(2, z);
    const s = TILE_PX * Math.pow(2, view.z - z);
    const tl = view.toWorld(0, 0), br = view.toWorld(view.w, view.h);
    const x0 = Math.floor(tl.x * n), x1 = Math.ceil(br.x * n);
    const y0 = Math.floor(tl.y * n), y1 = Math.ceil(br.y * n);
    for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
      if (y < 0 || y >= n) continue;
      const im = this.get(z, ((x % n) + n) % n, y);
      if (!im) continue;
      const [px, py] = view.toScreen(x / n, y / n);
      ctx.drawImage(im, px, py, s + 1, s + 1);
    }
  }
}
