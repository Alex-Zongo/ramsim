/* geopane.js -- the Geometry tab, and the view switch that gives it the floor.
 *
 * The 3D view shares the centre cell with the radar scope rather than sitting
 * in the side panel: both want the whole area, and neither reads well at
 * panel width. The side panel carries the numbers.
 *
 * Everything shown here comes from two files the sweep wrote -- the mesh
 * manifest and the aero table -- so the view cannot drift from the data. If a
 * quantity is absent from the table it is absent here too, labelled as
 * missing rather than defaulted to zero. Rate derivatives are the live case:
 * VSPAERO 7.x will not produce them, so the panel says so instead of
 * displaying a plausible 0.000.
 */
import { VehicleView } from './vehicle.js';

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];

export const veh = new VehicleView($('#vehicle'));
let ready = false, models = [];

export function showVehicle(on) {
  $('#vehicle').classList.toggle('on', on);
  $('#scope').classList.toggle('off', on);
  $('#v-veh').classList.toggle('on', on);
  $('#v-scope').classList.toggle('on', !on);
  if (on) requestAnimationFrame(() => veh.resize());
}

export async function initGeometry() {
  if (ready) { veh.resize(); return; }
  ready = true;
  try {
    const r = await (await fetch('/geometry')).json();
    models = r.models || [];
  } catch (e) { models = []; }
  const sel = $('#g_model');
  if (!models.length) {
    $('#g_prov').innerHTML = '<b>No exported geometry.</b> Run:<br>' +
      '<code>PYTHONPATH=src ~/.venvs/vsp/bin/python -m ' +
      'ramsim.vehicle.aero.export_mesh &lt;key&gt; --out ' +
      'research/viewer/tigar/static/mesh/&lt;key&gt;</code>';
    return;
  }
  sel.innerHTML = models.map(m =>
    '<option value="' + m.key + '">' + (m.name || m.key) + '</option>').join('');
  sel.onchange = () => loadGeometry(sel.value);
  await loadGeometry(models[0].key);
}

async function loadGeometry(key) {
  const m = models.find(x => x.key === key);
  if (!m) return;
  // Attribution travels with the mesh. These are other people's geometries,
  // and a screenshot of a wing with no author attached is how that gets lost.
  const link = m.source_url
    ? ' · <a href="' + m.source_url + '" target="_blank" rel="noreferrer" ' +
      'style="color:var(--blue)">OpenVSP Hangar</a>' : '';
  const cav = (m.caveats && m.caveats.length)
    ? '<details style="margin-top:6px"><summary style="cursor:pointer;' +
      'color:var(--amber)">' + m.caveats.length +
      ' caveats on this model</summary><ul style="margin:5px 0 0 15px;' +
      'line-height:1.5">' + m.caveats.map(c => '<li>' + c + '</li>').join('') +
      '</ul></details>'
    : '';
  $('#g_prov').innerHTML =
    '<b>' + (m.author || 'author unrecorded') + '</b>' +
    (m.year ? ', ' + m.year : '') + link +
    '<br>file units: <b>' + (m.units_in_file || '?') +
    '</b> (meshes converted to metres on export)' + cav;
  await veh.load(m.base);
  drawRoles(); drawChannels(); drawAero(); drawIncrements(); drawTilt();
}

/* ---- role toggles: the sweep's own component split, made clickable ---- */
function drawRoles() {
  const colour = { lifting: '#3FC1B0', body: '#5A7490',
                   rotor: '#A78BFA', gear: '#44525F' };
  const counts = {};
  for (const p of veh.parts) counts[p.role] = (counts[p.role] || 0) + 1;
  $('#g_roles').innerHTML = ['lifting', 'body', 'rotor', 'gear']
    .filter(r => counts[r]).map(r =>
      '<div class="rolerow ' + (veh.show[r] ? '' : 'off') + '" data-role="' +
      r + '"><i style="background:' + colour[r] + '"></i>' + r +
      ' · ' + counts[r] + '</div>').join('');
  $$('#g_roles .rolerow').forEach(el => {
    el.onclick = () => {
      const r = el.dataset.role;
      veh.setVisible(r, !veh.show[r]);
      el.classList.toggle('off', !veh.show[r]);
    };
  });
}

/* ---- one slider per control channel ---- */
function drawChannels() {
  const ch = (veh.manifest && veh.manifest.channels) || {};
  $('#g_chan').innerHTML = Object.keys(ch).map(n =>
    '<div class="chan"><label><span>' + n +
    ' <span style="color:var(--faint)">' +
    (ch[n].symmetric ? 'sym' : 'anti') + '</span></span>' +
    '<b id="gv_' + n + '">0&deg;</b></label>' +
    '<input type="range" id="gs_' + n +
    '" min="-25" max="25" step="1" value="0"></div>').join('');
  Object.keys(ch).forEach(n => {
    const sl = $('#gs_' + n);
    sl.oninput = () => {
      $('#gv_' + n).textContent = sl.value + '°';
      veh.setDeflection(n, +sl.value);
      drawIncrements();
    };
  });
}

/* Tilt. Joby states only the two end positions and a 45-90 kt transition
 * band; the schedule between them is not public, so the view offers the two
 * stated positions plus a free slider, and says which is which. */
let TILTCURVE = null;

/* The tilt against airspeed that the vehicle's own trim solution produces.
 * Fetched once; the slider then reads off it. */
async function loadTiltCurve() {
  if (TILTCURVE) return TILTCURVE;
  try {
    const r = await fetch('/probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ probe: 'tilt' }),
    });
    TILTCURVE = await r.json();
  } catch (e) { TILTCURVE = null; }
  return TILTCURVE;
}

function tiltAt(kt) {
  const c = TILTCURVE;
  if (!c || !c.v_kt || !c.v_kt.length) return null;
  const v = c.v_kt, y = c.tilt_deg;
  if (kt <= v[0]) return { tilt: y[0], i: 0 };
  for (let i = 1; i < v.length; i++) {
    if (kt <= v[i]) {
      const f = (kt - v[i - 1]) / (v[i] - v[i - 1]);
      return { tilt: y[i - 1] + f * (y[i] - y[i - 1]), i };
    }
  }
  return { tilt: y[y.length - 1], i: v.length - 1 };
}

function drawTilt() {
  const t = (veh.manifest && veh.manifest.tilt) || null;
  const sl = $('#gs_tilt');
  if (!sl) return;
  sl.oninput = () => { veh.setTilt(+sl.value); drawTilt(); };

  const sp = $('#gs_speed');
  if (sp) {
    sp.oninput = async () => {
      await loadTiltCurve();
      const r = tiltAt(+sp.value);
      if (r) veh.setTilt(Math.round(r.tilt));
      drawTilt();
    };
    const kt = +sp.value;
    const r = tiltAt(kt);
    $('#gv_speed').textContent = kt + ' kt';
    const c = TILTCURVE;
    if (c && r) {
      const w = c.regime_weights[r.i] || [0, 0, 0];
      const share = c.lift_share[r.i];
      const band = c.manufacturer_transition_kt || [];
      $('#g_regime').innerHTML =
        'wing carries <b>' + (100 * share).toFixed(0) + '%</b> of weight ' +
        '&middot; vtol ' + w[0] + ' / trans ' + w[1] + ' / cruise ' + w[2] +
        '<br><span style="color:var(--faint)">tilt from the trim solution, ' +
        'not a prescribed schedule. Joby states a ' + band.join('&ndash;') +
        ' kt transition; this model completes it nearer 100 kt.</span>';
    } else {
      $('#g_regime').innerHTML =
        '<span style="color:var(--faint)">move the airspeed slider to take ' +
        'the tilt from the vehicle trim solution</span>';
    }
  }
  $('#gv_tilt').textContent = veh.tilt + '\u00b0';
  sl.value = veh.tilt;
  const src = t && t.source
    ? ' <a href="' + t.source + '" target="_blank" rel="noreferrer" ' +
      'style="color:var(--blue)">source</a>'
    : '';
  const warn = veh.tilt !== 0
    ? '<b style="color:var(--amber)">The swept table is at tilt = 0 only. ' +
      'No coefficient below is valid at ' + veh.tilt + '\u00b0.</b><br>'
    : '';
  $('#g_tiltnote').innerHTML = warn +
    '0\u00b0 = cruise, thrust forward. 90\u00b0 = vertical, thrust up. ' +
    'Joby states these two positions and a 45\u201390 kt transition band, ' +
    'not the schedule between them \u2014 any intermediate angle here is ' +
    'our assumption.' + src;
}

const F4 = v => (v >= 0 ? '+' : '') + v.toFixed(4);
const row = (k, v, tip) =>
  '<div class="row"' + (tip ? ' title="' + tip + '"' : '') +
  '><span class="k">' + k + '</span><span class="v">' + v + '</span></div>';

/* ---- what the derivatives predict for the deflection now showing ---- */
function drawIncrements() {
  const inc = veh.increments();
  const box = $('#g_inc'), ov = $('#vinc');
  if (!inc) {
    box.innerHTML = '<div class="empty">no control derivatives in the table</div>';
    ov.textContent = '';
    return;
  }
  const keys = ['CL', 'CD', 'Cm', 'Cl', 'Cn', 'CY'];
  box.innerHTML = keys.map(k =>
    row('&Delta;' + k, F4(inc[k]))).join('');
  const any = keys.some(k => Math.abs(inc[k]) > 1e-9);
  ov.innerHTML = any ? keys.map(k => '&Delta;' + k +
    ' <b style="color:var(--amber)">' + F4(inc[k]) + '</b>').join('<br>') : '';
}

/* Rate derivatives, from `vspaero -stab`. Shown as present-or-absent with
 * the reason, never as a default: a 6DoF model that silently gets Cm_q = 0
 * is undamped in pitch and will look like it is working. */
function rateRows(meta) {
  const r = meta.rates;
  const num = v => (v === null || v === undefined) ? '&mdash;' : v.toFixed(3);
  if (!r) {
    return row('Rate derivatives', '<b style="color:var(--amber)">absent</b>',
               meta.rates_note || '');
  }
  const tip = meta.rates_note || '';
  return row('Cm<sub>q</sub>', num(r.Cm_q), 'Pitch damping. ' + tip) +
         row('Cl<sub>p</sub>', num(r.Cl_p), 'Roll damping. ' + tip) +
         row('Cn<sub>r</sub>', num(r.Cn_r), 'Yaw damping. ' + tip) +
         row('CL<sub>q</sub>', num(r.CL_q), tip) +
         row('Cl<sub>r</sub> &middot; Cn<sub>p</sub>',
             num(r.Cl_r) + ' &middot; ' + num(r.Cn_p),
             'Cross-rate terms. ' + tip);
}

function drawAero() {
  const t = veh.aero;
  if (!t) {
    $('#g_aero').innerHTML = '<div class="empty">no table &mdash; run ' +
      '<code>ramsim.vehicle.aero.sweep</code></div>';
    $('#g_der').innerHTML = '';
    $('#g_pd').innerHTML = '';
    return;
  }
  const p = t.polar || {}, l = t.lateral || {};
  const meta = t.meta || {}, g = meta.geometry || {}, cond = meta.conditions || {};
  const num = (v, d) => (v === null || v === undefined) ? '&mdash;' : v.toFixed(d);

  $('#g_aero').innerHTML =
    row('Reference wing', g.wing || '&mdash;') +
    row('Span &middot; area',
        num(g.span_m !== undefined ? g.span_m : g.span, 2) + ' m &middot; ' +
        num(g.area_m2 !== undefined ? g.area_m2 : g.area, 2) + ' m&sup2;') +
    row('Aspect ratio', num(g.AR, 2)) +
    row('CL<sub>&alpha;</sub>', num(p.CL_alpha_per_rad, 3) + ' /rad') +
    row('CL at &alpha;=0', num(p.CL_0, 4),
        'Nonzero because the wing airfoils are cambered, not an error') +
    row('Cm<sub>&alpha;</sub>', num(p.Cm_alpha_per_rad, 3) + ' /rad',
        'Negative is statically stable in pitch') +
    row('Static margin', num(p.static_margin_MAC, 3) + ' MAC',
        'About the 25%-MAC reference. The neutral point itself does not ' +
        'depend on that choice; the margin does.') +
    row('Pitch stable', p.stable_in_pitch ? 'yes' : '<b>no</b>') +
    row('CY<sub>&beta;</sub>', num(l.CY_beta_per_rad, 4) + ' /rad') +
    row('Cl<sub>&beta;</sub>', num(l.Cl_beta_per_rad, 4) + ' /rad') +
    row('Cn<sub>&beta;</sub>', num(l.Cn_beta_per_rad, 4) + ' /rad',
        'Negative here is the VSPAERO sign convention; check it before use') +
    rateRows(meta) +
    row('Solver', meta.method ? 'lattice: lifting surfaces only' : '&mdash;',
        meta.method ? meta.method.why : '') +
    row('Mach', cond.mach === undefined ? '&mdash;' : cond.mach) +
    row('Tilt of the sweep', '0&deg; (cruise)',
        'Every coefficient in this table was solved with the propellers ' +
        'horizontal. Tilting the view does not re-solve anything.') +
    row('Swept', (meta.generated || '&mdash;').slice(0, 16));

  const gr = (t.controls && t.controls.groups) || {};
  const names = Object.keys(gr);
  $('#g_der').innerHTML = names.length
    ? '<table style="width:100%;font:10.5px var(--mono);border-collapse:collapse">' +
      '<tr style="color:var(--faint)"><th style="text-align:left">ch</th>' +
      '<th>CL</th><th>Cm</th><th>Cl</th><th>Cn</th></tr>' +
      names.map(n => {
        const v = gr[n];
        return '<tr title="reads as ' + v.measured_as + ', cross-coupling ' +
          num(v.cross_coupling, 4) + '"><td style="color:var(--dim)">' + n +
          '</td>' + ['CL', 'Cm', 'Cl', 'Cn'].map(k =>
            '<td style="text-align:right">' +
            num(v[k + '_delta_per_rad'], 3) + '</td>').join('') + '</tr>';
      }).join('') + '</table>'
    : '<div class="empty">no control surfaces in this geometry</div>';

  const xc = t.controls && t.controls.crosscheck;
  if (xc) {
    const bad = xc.nonlinear_above_25pct || [];
    $('#g_der').innerHTML +=
      '<div class="note" style="margin-top:7px">Cross-checked against ' +
      "<code>vspaero -stab</code>'s own 0.1&deg; perturbation. " +
      (bad.length
        ? 'Nonlinear over &plusmn;5&deg;: <b style="color:var(--amber)">' +
          bad.join(', ') + '</b>. Use the 0.1&deg; value for a linear model.'
        : 'All primary derivatives agree within tolerance.') + '</div>';
  }

  const pd = t.parasite;
  $('#g_pd').innerHTML = pd
    ? row('<b>CD0 total</b>', '<b>' + num(pd.CD0, 5) + '</b>') +
      (pd.components || []).map(c =>
        row(c.name, num(c.CD, 5),
            'wetted ' + num(c.Swet, 1) + ', form factor ' +
            num(c.form_factor, 3) + ', Re ' +
            (c.Re ? c.Re.toExponential(2) : '?'))).join('')
    : '<div class="empty">no buildup in the table</div>';
}

export function bindGeometryControls() {
  $('#v-scope').onclick = () => showVehicle(false);
  $('#v-veh').onclick = () => {
    showVehicle(true);
    initGeometry();
    $$('.tab').forEach(t => { if (t.dataset.p === 'p-geo') t.click(); });
  };
  $('#g_fit').onclick = () => veh.fit();
  $$('[data-tilt]').forEach(b => {
    b.onclick = () => { veh.setTilt(+b.dataset.tilt); drawTilt(); };
  });
  let wire = false;
  $('#g_wire').onclick = () => {
    wire = !wire;
    veh.setWireframe(wire);
    $('#g_wire').classList.toggle('go', wire);
  };
}
