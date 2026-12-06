/* vehicle.js -- the geometry view.
 *
 * Draws the OpenVSP geometry the aero table was swept from, coloured by the
 * ROLE each component plays in that sweep, deflects the control surfaces
 * about their real hinge lines, and tilts the propulsion units.
 *
 * Why role colouring is the point. The sweep does not put every component
 * through the same solver: lifting surfaces go into the vortex lattice,
 * bodies are excluded from it and contribute parasite drag only, rotors are
 * excluded entirely. That split is invisible in a picture of an aeroplane and
 * it is the single most important thing to know when reading a coefficient
 * off this geometry, so the view encodes it.
 *
 * Why the control surfaces move. A control surface in the .vsp3 is a tagged
 * region of the wing, not a hinged body: it does not deflect in the geometry,
 * and VSPAERO deflects it numerically. A slider here rotates the patch mesh
 * about the hinge the exporter fitted, and reports the coefficient change the
 * swept derivative predicts. Seeing the surface move and the number move
 * together is what makes a sign error obvious.
 *
 * Why the rotors tilt. Joby states two propeller positions -- 0 degrees
 * horizontal for wingborne cruise, 90 degrees vertical for take-off and
 * landing -- with transition between 45 and 90 knots. A picture fixed at one
 * of them shows half the aircraft. What Joby does NOT state is the schedule
 * between the two, so the tilt shown at an intermediate speed is this
 * repository's assumption and is labelled as one.
 *
 * THE AERO TABLE IS AT TILT = 0 ONLY. The viewer will happily tilt the
 * nacelles to 90 degrees; no coefficient in the panel is valid there. The
 * panel says so when tilt is non-zero rather than quietly showing cruise
 * numbers against a hover picture.
 *
 * Meshes arrive already in metres and in this frame (X span right, Y up,
 * Z aft, nose at -Z); the manifest states it, and nothing here rescales.
 */
import * as THREE from 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js';

const ROLE_COLOUR = {
  lifting: 0x3fc1b0,   // in the lattice
  body:    0x5a7490,   // parasite drag only
  rotor:   0xa78bfa,
  gear:    0x44525f,   // excluded entirely
  other:   0x6e7f93,
};
const CS_COLOUR = 0xf0a857;
const DEG = Math.PI / 180;
const FWD = new THREE.Vector3(0, 0, -1);   // nose direction in this frame

/* A minimal OBJ reader. The exporter writes only `v` and `f`, so a parser is
 * a few lines and saves pulling an addon loader off a CDN. */
function parseObj(text) {
  const verts = [], tris = [];
  for (const line of text.split('\n')) {
    if (line.startsWith('v ')) {
      const p = line.split(/\s+/);
      verts.push(+p[1], +p[2], +p[3]);
    } else if (line.startsWith('f ')) {
      const idx = line.trim().split(/\s+/).slice(1)
        .map(t => parseInt(t.split('/')[0], 10) - 1);
      for (let k = 1; k + 1 < idx.length; k++) tris.push(idx[0], idx[k], idx[k + 1]);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
  g.setIndex(tris);
  g.computeVertexNormals();
  return g;
}

/* Files are rewritten by the exporter between page loads, and a stale mesh or
 * a stale aero table is indistinguishable from a wrong one. */
const fresh = url => `${url}${url.includes('?') ? '&' : '?'}t=${Date.now()}`;
const getText = async url => (await fetch(fresh(url), { cache: 'no-store' })).text();
const getJson = async url => (await fetch(fresh(url), { cache: 'no-store' })).json();

export class VehicleView {
  constructor(host) {
    this.host = host;
    this.manifest = null;
    this.aero = null;
    this.parts = [];        // {name, role, mesh}
    this.surfaces = [];     // {name, side, hinge, pivot}
    this.tilts = [];        // {pivot, axis, rotor, nacelle}
    this.deflect = { flap: 0, aileron: 0, elevator: 0, rudder: 0 };
    this.tilt = 0;          // degrees; 0 = cruise, 90 = vertical
    this.show = { lifting: true, body: true, rotor: true, gear: false };
    this._built = false;
  }

  /* ---- scene ---- */
  _init() {
    const w = this.host.clientWidth || 800, h = this.host.clientHeight || 600;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x060a10);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.05, 500);
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    this.host.appendChild(this.renderer.domElement);

    this.scene.add(new THREE.HemisphereLight(0xbcd3ea, 0x101820, 1.15));
    const key = new THREE.DirectionalLight(0xffffff, 1.5);
    key.position.set(6, 10, 7);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x5aa9e6, 0.5);
    rim.position.set(-8, 3, -9);
    this.scene.add(rim);

    this.root = new THREE.Group();
    this.scene.add(this.root);

    this.orbit = { az: -0.75, el: 0.34, r: 22, tx: 0, ty: 0, tz: 0 };
    this._bindMouse();
    addEventListener('resize', () => this.resize());
    this._loop();
  }

  _bindMouse() {
    const el = this.renderer.domElement;
    let drag = null;
    el.style.cursor = 'grab';
    el.addEventListener('pointerdown', e => {
      drag = { x: e.clientX, y: e.clientY, pan: e.shiftKey || e.button === 1 };
      el.setPointerCapture(e.pointerId);
      el.style.cursor = 'grabbing';
    });
    el.addEventListener('pointerup', e => {
      drag = null; el.releasePointerCapture(e.pointerId); el.style.cursor = 'grab';
    });
    el.addEventListener('pointermove', e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      const o = this.orbit;
      if (drag.pan) {
        const s = o.r * 0.0016;
        o.tx -= dx * s * Math.cos(o.az); o.tz += dx * s * Math.sin(o.az);
        o.ty += dy * s;
      } else {
        o.az -= dx * 0.007;
        o.el = Math.max(-1.45, Math.min(1.45, o.el + dy * 0.007));
      }
    });
    el.addEventListener('wheel', e => {
      e.preventDefault();
      this.orbit.r = Math.max(2, Math.min(180, this.orbit.r * (1 + e.deltaY * 0.0012)));
    }, { passive: false });
  }

  resize() {
    if (!this.renderer) return;
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  _loop() {
    const o = this.orbit;
    const ce = Math.cos(o.el);
    this.camera.position.set(
      o.tx + o.r * ce * Math.sin(o.az),
      o.ty + o.r * Math.sin(o.el),
      o.tz + o.r * ce * Math.cos(o.az));
    this.camera.lookAt(o.tx, o.ty, o.tz);
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(() => this._loop());
  }

  /* ---- loading ---- */
  async load(base) {
    if (!this._built) { this._init(); this._built = true; }
    this.root.clear();
    this.parts = []; this.surfaces = []; this.tilts = [];
    this.base = base;

    const man = await getJson(`${base}/manifest.json`);
    this.manifest = man;
    const byName = new Map();

    for (const c of man.components) {
      if (!c.obj) continue;
      const geo = parseObj(await getText(`${base}/${c.obj}`));
      const mat = new THREE.MeshStandardMaterial({
        color: ROLE_COLOUR[c.role] ?? ROLE_COLOUR.other,
        metalness: 0.1, roughness: 0.62,
        transparent: true, opacity: c.role === 'body' ? 0.9 : 1,
        side: THREE.DoubleSide,
      });
      const mesh = new THREE.Mesh(geo, mat);
      mesh.visible = this.show[c.role] ?? true;
      this.root.add(mesh);
      const rec = { ...c, mesh };
      this.parts.push(rec);
      byName.set(c.name, rec);
    }

    for (const cs of man.control_surfaces || []) {
      const geo = parseObj(await getText(`${base}/${cs.obj}`));
      const mat = new THREE.MeshStandardMaterial({
        color: CS_COLOUR, metalness: 0.15, roughness: 0.45,
        side: THREE.DoubleSide, emissive: 0x3a2400,
        // The patch is part of the wing's own surface, so it is exactly
        // coincident with it. Without a depth bias the two z-fight and the
        // control surfaces are invisible -- which is how they looked in the
        // first build of this view.
        polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4,
      });
      const mesh = new THREE.Mesh(geo, mat);
      const pivot = new THREE.Group();
      if (cs.hinge) {
        const p = new THREE.Vector3(...cs.hinge.point);
        pivot.position.copy(p);
        mesh.position.copy(p.clone().negate());
      }
      pivot.add(mesh);
      this.root.add(pivot);
      this.surfaces.push({ ...cs, pivot, mesh });
    }

    /* ---- rotors, and the tilt units they belong to ---- */
    const nacelleOf = new Map();
    for (const g of man.tilt_groups || []) {
      if (g.nacelle) nacelleOf.set(g.rotor, g.nacelle);
    }
    const groupOf = new Map();
    for (const g of man.tilt_groups || []) groupOf.set(g.rotor, g);

    for (const r of man.rotors || []) {
      const disc = this._rotorDisc(r);
      const g = groupOf.get(r.name);
      // The hinge is NOT the propeller hub. The nacelle runs from ahead of
      // the wing to behind it with the prop at its forward end, so pivoting
      // about the hub swings the pod around the propeller. The exporter
      // places the hinge where the nacelle meets its surface; what rises
      // when the unit tilts is then the forward end, as it should.
      const hinge = new THREE.Vector3(...(g && g.hinge_m ? g.hinge_m
                                                        : r.centre_m));
      const hub = new THREE.Vector3(...r.centre_m);
      const pivot = new THREE.Group();
      pivot.position.copy(hinge);
      disc.position.copy(hub.clone().sub(hinge));
      pivot.add(disc);

      const nac = byName.get(nacelleOf.get(r.name));
      if (nac) {
        this.root.remove(nac.mesh);
        nac.mesh.position.copy(hinge.clone().negate());
        pivot.add(nac.mesh);
      }
      this.root.add(pivot);
      this.tilts.push({
        pivot, rotor: r, nacelle: nac ? nac.name : null,
        axis: new THREE.Vector3(...(g && g.hinge_axis ? g.hinge_axis
                                                     : [1, 0, 0])).normalize(),
      });
      this.parts.push({ name: r.name, role: 'rotor', mesh: disc, rotor: true });
    }

    if (man.aero_table) {
      try {
        this.aero = await getJson(
          `/aero?file=${encodeURIComponent(man.aero_table)}`);
      } catch { this.aero = null; }
    }
    this.fit();
    this.applyDeflections();
    this.setTilt(this.tilt);
    return man;
  }

  /* A rotor drawn as what the sweep would actually model: a disc, with a hub
   * and blade spokes so the rotation plane and the blade count read at a
   * glance. Oriented from the manifest's thrust axis, not assumed to face
   * forward -- the whole point of a tilt-rotor is that it does not. */
  _rotorDisc(r) {
    const g = new THREE.Group();
    const R = Math.max(r.diameter_m, 0.2) / 2;
    const ring = new THREE.Mesh(
      new THREE.TorusGeometry(R, R * 0.022, 8, 72),
      new THREE.MeshStandardMaterial({ color: ROLE_COLOUR.rotor }));
    g.add(ring);
    const face = new THREE.Mesh(
      new THREE.CircleGeometry(R, 48),
      new THREE.MeshBasicMaterial({
        color: ROLE_COLOUR.rotor, transparent: true, opacity: 0.10,
        side: THREE.DoubleSide, depthWrite: false }));
    g.add(face);
    const nb = Math.max(2, Math.round(r.blades || 5));
    for (let i = 0; i < nb; i++) {
      const blade = new THREE.Mesh(
        new THREE.BoxGeometry(R * 0.82, R * 0.055, R * 0.012),
        new THREE.MeshStandardMaterial({
          color: ROLE_COLOUR.rotor, transparent: true, opacity: 0.55 }));
      blade.position.set(Math.cos(i / nb * 2 * Math.PI) * R * 0.5,
                         Math.sin(i / nb * 2 * Math.PI) * R * 0.5, 0);
      blade.rotation.z = i / nb * 2 * Math.PI;
      g.add(blade);
    }
    // A torus and a circle are built in the XY plane with normal +Z; turn
    // that normal onto the rotor's own thrust axis.
    const axis = new THREE.Vector3(...(r.axis || [0, 0, -1])).normalize();
    g.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), axis);
    g.visible = this.show.rotor;
    return g;
  }

  fit() {
    const box = new THREE.Box3().setFromObject(this.root);
    if (box.isEmpty()) return;
    const c = box.getCenter(new THREE.Vector3());
    const s = box.getSize(new THREE.Vector3());
    this.orbit.tx = c.x; this.orbit.ty = c.y; this.orbit.tz = c.z;
    this.orbit.r = Math.max(s.x, s.y, s.z) * 1.6;
  }

  setVisible(role, on) {
    this.show[role] = on;
    for (const p of this.parts) if (p.role === role) p.mesh.visible = on;
  }

  setWireframe(on) {
    for (const p of this.parts) {
      if (p.mesh.material) p.mesh.material.wireframe = on;
      p.mesh.traverse?.(o => { if (o.material) o.material.wireframe = on; });
    }
  }

  setDeflection(channel, deg) {
    this.deflect[channel] = deg;
    this.applyDeflections();
  }

  /* Tilt about the lateral axis through each unit's hinge. 0 is cruise,
   * +90 is vertical.
   *
   * The sign is not a matter of taste. In this frame thrust in cruise is
   * (0, 0, -1), and a rotation about +X by +t carries it to
   * (0, sin t, -cos t) -- straight up at 90 degrees. Rotating by -t carries
   * it to (0, -sin t, -cos t), straight DOWN, which is what this did before
   * and is why the nacelles swung the wrong way. */
  setTilt(deg) {
    this.tilt = deg;
    for (const t of this.tilts) {
      t.pivot.setRotationFromAxisAngle(t.axis || new THREE.Vector3(1, 0, 0),
                                       deg * DEG);
    }
  }

  /* Where the thrust actually points at the current tilt, for checking. */
  thrustAxes() {
    return this.tilts.map(t => {
      const v = new THREE.Vector3(...(t.rotor.axis || [0, 0, -1]));
      v.applyAxisAngle(t.axis || new THREE.Vector3(1, 0, 0), this.tilt * DEG);
      return { rotor: t.rotor.name, axis: [v.x, v.y, v.z] };
    });
  }

  /* A patch can belong to two channels -- a V-tail elevon is both elevator
   * and rudder -- so the angles add, exactly as a mixer would add them. The
   * side sign is what separates the two: symmetric channels drive both sides
   * the same way, antisymmetric ones oppose them. */
  applyDeflections() {
    const ch = this.manifest?.channels || {};
    for (const s of this.surfaces) {
      if (!s.hinge) continue;
      let ang = 0;
      for (const [name, spec] of Object.entries(ch)) {
        if (!spec.patches.includes(s.name)) continue;
        const d = this.deflect[name] || 0;
        ang += spec.symmetric ? d : (s.side === 'left' ? -d : d);
      }
      s.pivot.setRotationFromAxisAngle(
        new THREE.Vector3(...s.hinge.axis).normalize(), ang * DEG);
    }
  }

  /* The coefficient change the swept derivatives predict for the deflections
   * now showing. Linear by construction: these are derivatives, taken at one
   * alpha and at tilt = 0, so this is an increment and not a new trim state. */
  increments() {
    const g = this.aero?.controls?.groups;
    if (!g) return null;
    const out = { CL: 0, CD: 0, CY: 0, Cl: 0, Cm: 0, Cn: 0 };
    for (const [name, deg] of Object.entries(this.deflect)) {
      const rec = g[name];
      if (!rec || !deg) continue;
      for (const k of Object.keys(out)) {
        out[k] += (rec[`${k}_delta_per_rad`] || 0) * deg * DEG;
      }
    }
    return out;
  }
}
