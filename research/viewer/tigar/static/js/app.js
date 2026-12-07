/* app.js -- wiring. Stream in, panels and charts out. */
import { Scope } from './scope.js';
import { PROVIDERS } from './geo.js';
import { plot, Strip } from './charts.js';
import { initGeometry, showVehicle, bindGeometryControls } from './geopane.js';
import { recordTour } from './tour.js';

const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const scope = new Scope($('#cv'));
let LAST = null, GEO = null, socHist = [];

const PHCOL = { vertical_climb:'rgba(239,109,109,.10)', transition_out:'rgba(240,168,87,.12)',
  climb:'rgba(90,169,230,.10)', cruise:'rgba(63,193,176,.09)', descent:'rgba(167,139,250,.10)',
  transition_in:'rgba(240,168,87,.12)', vertical_descent:'rgba(239,109,109,.10)' };

/* ---------------- tabs ---------------- */
$$('.tab').forEach(t => t.onclick = () => {
  const aside = t.closest('aside');
  aside.querySelectorAll('.tab').forEach(x => x.classList.toggle('on', x === t));
  aside.querySelectorAll('.pane').forEach(p => p.classList.toggle('on', p.id === t.dataset.p));
  if (t.dataset.p === 'p-mod') refreshModels();
  if (t.dataset.p === 'p-vp') { vpRoster(LAST); if (vpCode) loadVp(); }
  // The geometry pane and the 3D view are one thing: opening the
  // tab gives the view the centre cell, leaving the scope hidden
  // rather than squeezed.
  if (t.dataset.p === 'p-geo') { showVehicle(true); initGeometry(); }
  else showVehicle(false);
});
bindGeometryControls();

/* ---------------- live charts ---------------- */
const chAir = new Strip($('#c_air'), { series:[
  { color:'#3FC1B0', label:'airborne', dp:0 }, { color:'#F0A857', label:'holding', dp:0 }] });
const chInt = new Strip($('#c_int'), { series:[
  { color:'#EF6D6D', label:'violations', dp:0 }, { color:'#A78BFA', label:'resolutions', dp:0 }] });
const chSoc = new Strip($('#c_soc'), { y0:0, y1:100, series:[{ color:'#5FD08A', label:'SoC %', dp:1 }] });

/* ---------------- stream ---------------- */
function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.kind === 'geometry') onGeometry(m);
    else if (m.kind === 'state') onState(m);
  };
  ws.onclose = () => setTimeout(connect, 1000);
}

function onGeometry(g) {
  GEO = g;
  showError(g.error);
  if (g.ports && g.ports.length) scope.setGeometry(g);
  const sel = $('#network');
  if (!sel.options.length && g.networks) g.networks.forEach(n => sel.add(new Option(n, n)));
  if (g.network) sel.value = g.network;
  for (const [k, v] of Object.entries(g.config || {})) {
    const el = document.getElementById(k);
    if (el && k !== 'network' && el.type !== 'file') el.value = v;
  }
  $('#schednote').textContent = g.imported
    ? 'Flying an IMPORTED filed schedule.'
    : 'Generated demand. Import JSON or CSV with departure_s, origin, destination, initial_soc.';
  chAir.reset(); chInt.reset(); chSoc.reset(); socHist = [];
  vpCode = null; scope.selPort = null;
  $('#vp-body').style.display = 'none'; $('#vp-none').style.display = '';
  vpRoster(LAST);
}

const clock = s => `T+${String(Math.floor(s/3600)).padStart(2,'0')}:` +
  `${String(Math.floor(s%3600/60)).padStart(2,'0')}:${String(Math.floor(s%60)).padStart(2,'0')}`;

function showError(msg) {
  const b = $('#errbox');
  b.innerHTML = msg ? `<div class="err">${msg}</div>` : '';
  if (msg) { const p = $('#pill'); p.textContent = 'error'; p.className = 'pill err'; }
}

function onState(s) {
  LAST = s; scope.setState(s);
  showError(s.error);
  $('#clock').textContent = clock(s.t);
  if (!s.error) {
    const p = $('#pill');
    p.textContent = s.complete ? 'complete' : (s.playing ? 'running' : 'hold');
    p.className = 'pill ' + (s.complete ? '' : (s.playing ? 'on' : 'off'));
  }
  const st = s.stats;
  $('#s_air').textContent = st.airborne;
  $('#s_filed').textContent = st.filed;
  $('#s_done').textContent = st.done;
  const iv = $('#s_intr'); iv.textContent = st.intrusions;
  iv.className = 'v ' + (st.intrusions ? 'bad' : 'ok');
  $('#s_res').textContent = st.resolutions;
  $('#s_hold').textContent = st.hold_min.toFixed(1) + ' min';
  $('#s_gd').textContent = st.gdelay_min.toFixed(1) + ' min';
  $('#s_held').textContent = `${st.held} / ${st.hold_mean_min.toFixed(1)} min`;
  $('#s_holdmax').textContent =
    `${st.hold_max_min.toFixed(1)} / ${st.hold_endurance_min.toFixed(0)} min`;
  $('#s_holdkwh').textContent =
    `${st.hold_kwh.toFixed(1)} kWh (${st.hold_pack_pct.toFixed(0)}% pack)`;
  const ev = $('#s_exh'); ev.textContent = st.exhausted;
  ev.className = 'v ' + (st.exhausted ? 'bad' : 'ok');

  const holding = s.ac.filter(a => a.ph === 'tma_hold').length;
  chAir.push(s.t, [st.airborne, holding]);
  chInt.push(s.t, [st.intrusions, st.resolutions]);

  strips(s); selected(s); pairs(s); windRose(s.wind);
  if ($('#p-vp').classList.contains('on')) { vpRoster(s); if (vpCode) loadVp(); }
}

function strips(s) {
  const box = $('#strips');
  if (!s.ac.length) { box.innerHTML = '<div class="empty">no airborne traffic</div>'; return; }
  const list = [...s.ac].sort((a, b) => a.soc - b.soc).slice(0, 16);
  box.innerHTML = list.map(a => `<div class="strip ${a.id===scope.sel?'on':''}" data-id="${a.id}">
      <span class="cs" style="color:${a.soc<30?'#EF6D6D':'#C3D0DE'}">${a.cs}</span>
      <span class="od">${a.o}→${a.d}</span>
      <div class="sub ${a.soc<30?'bad':''}">${a.ph} · ${Math.round(a.alt)} m ·
        ${Math.round(a.gs)} kt · ${a.soc.toFixed(0)}%${a.res?' · '+a.res+' res':''}</div>
    </div>`).join('');
  box.querySelectorAll('.strip').forEach(el => el.onclick = () => {
    scope.sel = +el.dataset.id; socHist = []; chSoc.reset();
    strips(LAST); selected(LAST);
  });
}

function selected(s) {
  const a = s.ac.find(x => x.id === scope.sel);
  $('#selbox').style.display = a ? '' : 'none';
  if (!a) return;
  $('#d_cs').textContent = a.cs; $('#d_od').textContent = `${a.o} → ${a.d}`;
  $('#d_ph').textContent = a.ph; $('#d_alt').textContent = Math.round(a.alt) + ' m';
  $('#d_gs').textContent = Math.round(a.gs) + ' kt';
  $('#d_hdg').textContent = Math.round(a.hdg) + '°';
  $('#d_bank').textContent = a.bank.toFixed(1) + '°';
  const soc = $('#d_soc'); soc.textContent = a.soc.toFixed(1) + '%';
  soc.className = 'v ' + (a.soc < 30 ? 'bad' : a.soc < 45 ? 'warn' : 'ok');
  $('#d_kw').textContent = a.kw.toFixed(0) + ' kW';
  $('#d_res').textContent = a.res; $('#d_hold').textContent = a.hold.toFixed(1) + ' min';
  chSoc.push(s.t, [a.soc]);
}
scope.onSelect = () => { socHist = []; chSoc.reset(); if (LAST) { strips(LAST); selected(LAST); } };

/* ---------------- wind ---------------- */
function windRose(w) {
  const box = $('#windbox');
  if (!w || !w.on) {
    if (w && w.margin_kt > 0) {
      box.style.display = ''; $('#windtxt').textContent = `${w.margin_kt} kt margin`;
      const c = $('#windrose').getContext('2d'); c.clearRect(0,0,96,96);
    } else box.style.display = 'none';
    return;
  }
  box.style.display = '';
  $('#windtxt').textContent = `${w.now_kt.toFixed(0)} kt / ${w.now_dir_deg.toFixed(0)}°`;
  const ctx = $('#windrose').getContext('2d');
  ctx.clearRect(0, 0, 96, 96);
  ctx.strokeStyle = 'rgba(150,170,200,.35)'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.arc(48, 48, 34, 0, 7); ctx.stroke();
  ctx.fillStyle = 'rgba(150,170,200,.55)'; ctx.font = '13px ui-monospace,monospace';
  ctx.textAlign = 'center'; ctx.fillText('N', 48, 15);
  // barb points the way the wind is going, from the direction it comes from
  const a = (w.now_dir_deg + 180) * Math.PI / 180;
  const L = Math.min(32, 8 + w.now_kt * 1.1);
  const x2 = 48 + Math.sin(a) * L, y2 = 48 - Math.cos(a) * L;
  ctx.strokeStyle = '#5AA9E6'; ctx.lineWidth = 4; ctx.lineCap = 'round';
  ctx.beginPath(); ctx.moveTo(48, 48); ctx.lineTo(x2, y2); ctx.stroke();
  const h = 10, ah = Math.atan2(y2 - 48, x2 - 48);
  ctx.fillStyle = '#5AA9E6'; ctx.beginPath(); ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - h*Math.cos(ah-0.45), y2 - h*Math.sin(ah-0.45));
  ctx.lineTo(x2 - h*Math.cos(ah+0.45), y2 - h*Math.sin(ah+0.45));
  ctx.closePath(); ctx.fill();
}

/* ---------------- vertiport inspector ---------------- */
let vpCode = null;
const mmss = s => `${String(Math.floor(s/60)).padStart(2,'0')}:${String(Math.floor(s%60)).padStart(2,'0')}`;

function vpRoster(s) {
  const box = $('#vp-list');
  if (!GEO || !GEO.ports) { box.innerHTML = ''; return; }
  const load = (s && s.ports) || {};
  const rows = GEO.ports.map(p => ({
    code: p.code,
    inbound: (load[p.code] || {}).inbound || 0,
    holding: (load[p.code] || {}).holding || 0,
    fato: p.fato, gates: p.gates, chargers: p.chargers,
  }));
  rows.sort((a, b) => (b.holding - a.holding) || (b.inbound - a.inbound)
                      || a.code.localeCompare(b.code));
  $('#vp-n').textContent = `(${rows.length})`;
  box.innerHTML = rows.map(r => `
    <div class="strip ${r.code === vpCode ? 'on' : ''}" data-code="${r.code}">
      <span class="cs" style="color:${r.holding ? '#F0A857' : '#C3D0DE'}">${r.code}</span>
      <span class="od">${r.inbound ? r.inbound + ' in' : '—'}${r.holding ? ' / ' + r.holding + 'H' : ''}</span>
      <div class="sub">${r.fato} FATO · ${r.gates} gates · ${r.chargers} chargers</div>
    </div>`).join('');
  box.querySelectorAll('.strip').forEach(el => el.onclick = () => {
    vpCode = el.dataset.code;
    scope.selPort = vpCode;
    vpRoster(LAST); loadVp();
  });
}

scope.onPort = code => { vpCode = code;
  if (code) { $$('.tab').forEach(t => { if (t.dataset.p === 'p-vp') t.click(); });
              vpRoster(LAST); loadVp(); }
  else { $('#vp-body').style.display='none'; $('#vp-none').style.display=''; } };

async function loadVp() {
  if (!vpCode) return;
  const v = await post('/vertiport', { code: vpCode });
  if (v.error) return;
  $('#vp-none').style.display = 'none'; $('#vp-body').style.display = '';
  const c = v.caps, u = v.used;
  $('#vp-code').textContent = v.code;
  $('#vp-acc').textContent = `${c.arr_per_h.toFixed(1)} arr/h (${c.fato} × ${c.slot_s.toFixed(0)} s)`;
  $('#vp-fato').textContent = u.fato_free_in.map(x => x.toFixed(0) + ' s').join(' · ');
  const g = $('#vp-gates'); g.textContent = `${u.gates} / ${c.gates}`;
  g.className = 'v ' + (u.gates >= c.gates ? 'bad' : u.gates > c.gates*0.7 ? 'warn' : 'ok');
  $('#vp-chg').textContent = `${u.chargers} / ${c.chargers}`;
  $('#vp-tlof').textContent = c.tlof;
  $('#vp-res').textContent = u.resident;

  drawRibbon(v);
  $('#vp-ribnote').textContent =
    `${v.slot_s.toFixed(0)} s FATO slots either side of now. ` +
    `Teal = arrival, blue = departure, amber = FATO occupied, dark = past.`;

  $('#vp-nh').textContent = v.holding.length ? `(${v.holding.length})` : '';
  $('#vp-hold').innerHTML = v.holding.length ? v.holding.map(h =>
    `<div class="strip"><span class="cs" style="color:${h.soc<30?'#EF6D6D':'#F0A857'}">${h.cs}</span>
      <span class="od">lvl ${h.level}</span>
      <div class="sub ${h.soc<30?'bad':''}">from ${h.o} · ${h.soc.toFixed(0)}% · held ${h.hold_min.toFixed(1)} min</div>
      <div class="sub">${h.gs_kt.toFixed(0)} kt GS · ${h.bank_deg.toFixed(0)}° bank · ${h.kw.toFixed(0)} kW</div>
      <div class="sub ${h.hold_left_min < 5 ? 'bad' : ''}">${h.hold_left_min.toFixed(1)} min hold left${
        h.hold_afford_min != null ? ' of ' + h.hold_afford_min.toFixed(1) + ' afforded' : ''}</div>
     </div>`).join('') : '<div class="empty">stack empty</div>';

  $('#vp-ni').textContent = v.n_inbound ? `(${v.n_inbound})` : '';
  $('#vp-in').innerHTML = v.inbound.length ? v.inbound.map(i =>
    `<div class="strip"><span class="cs">${i.cs}</span>
      <span class="od">${i.eta_in > 0 ? 'ETA ' + mmss(i.eta_in) : 'now'}</span>
      <div class="sub">from ${i.o} · ${i.phase} · ${i.dist_km.toFixed(0)} km · ${i.soc.toFixed(0)}%</div>
      ${i.sta != null ? `<div class="sub" style="color:${
          Math.abs(i.vs_rta) < 60 ? '#5FD08A' : Math.abs(i.vs_rta) < 300 ? '#F0A857' : '#EF6D6D'}">
          RTA T+${mmss(i.sta)} · ${i.vs_rta > 0 ? '+' : ''}${i.vs_rta.toFixed(0)} s against slot</div>` : ''}
     </div>`).join('') : '<div class="empty">nothing inbound</div>';

  $('#vp-no').textContent = v.n_outbound ? `(${v.n_outbound})` : '';
  $('#vp-out').innerHTML = v.outbound.length ? v.outbound.map(o =>
    `<div class="strip"><span class="cs">${o.cs}</span>
      <span class="od">${o.d}</span>
      <div class="sub ${o.delay_min > 15 ? 'bad' : ''}">req T+${mmss(o.requested)}${
        o.ctd != null ? ' → CTD T+' + mmss(o.ctd) : ''} · held ${o.delay_min.toFixed(1)} min
        (${o.strat_min.toFixed(1)} strategic) · ${o.state}</div>
     </div>`).join('') : '<div class="empty">nothing outbound</div>';
}

function drawRibbon(v) {
  const cv = $('#vp-ribbon');
  const r = cv.parentElement.getBoundingClientRect();
  const d = Math.min(devicePixelRatio || 1, 2);
  cv.width = Math.round(r.width * d); cv.height = Math.round(76 * d);
  cv.style.width = r.width + 'px'; cv.style.height = '76px';
  const ctx = cv.getContext('2d');
  ctx.clearRect(0, 0, cv.width, cv.height);
  const lanes = v.ribbon, n = lanes[0].length;
  const padL = 34 * d, w = (cv.width - padL - 6*d) / n, lh = 20 * d;
  const COL = { free:'#1A2430', past:'#111820', arr:'#3FC1B0', dep:'#5AA9E6', busy:'#F0A857' };
  ctx.font = `${9*d}px ui-monospace,Menlo,monospace`;
  lanes.forEach((lane, li) => {
    const y = 16*d + li * (lh + 6*d);
    ctx.fillStyle = '#6E7F93'; ctx.textAlign = 'right';
    ctx.fillText(`F${li+1}`, padL - 5*d, y + lh*0.68);
    lane.forEach((cell, k) => {
      ctx.fillStyle = COL[cell.kind] || COL.free;
      ctx.fillRect(padL + k*w + 1*d, y, w - 2*d, lh);
      if (cell.cs) { ctx.fillStyle = '#06121A'; ctx.textAlign = 'center';
        ctx.save(); ctx.translate(padL + k*w + w/2, y + lh*0.7);
        ctx.font = `${7.5*d}px ui-monospace,monospace`;
        ctx.fillText(cell.cs.slice(-3), 0, 0); ctx.restore();
        ctx.font = `${9*d}px ui-monospace,Menlo,monospace`; }
    });
  });
  // the "now" divider
  const nx = padL + (v.now_slot || 0) * w;
  ctx.strokeStyle = '#EF6D6D'; ctx.lineWidth = 1.4*d;
  ctx.beginPath(); ctx.moveTo(nx, 13*d); ctx.lineTo(nx, cv.height - 2*d); ctx.stroke();
  ctx.fillStyle = '#EF6D6D'; ctx.textAlign = 'center'; ctx.fillText('now', nx, 10*d);
  ctx.fillStyle = '#6E7F93'; ctx.textAlign = 'left';
  ctx.fillText(`−${(((v.now_slot||0) * v.slot_s)/60).toFixed(0)}m`, padL, 10*d);
  ctx.textAlign = 'right';
  ctx.fillText(`+${(((n - (v.now_slot||0)) * v.slot_s)/60).toFixed(0)}m`, cv.width - 6*d, 10*d);
}

/* ---------------- tactical probe ---------------- */
let probePair = null;

function pairs(s) {
  const box = $('#pairs'), list = s.pairs || [];
  $('#np').textContent = list.length ? `(${list.length})` : '';
  if (!list.length) {
    box.innerHTML = '<div class="empty">no projected conflicts</div>';
    if (probePair) { probePair = null; scope.probe = null; $('#prbbox').style.display = 'none'; }
    return;
  }
  box.innerHTML = list.map(p => {
    const on = probePair && probePair.a === p.a && probePair.b === p.b;
    const urgent = p.t_cpa < 30;
    return `<div class="strip ${on?'on':''}" data-a="${p.a}" data-b="${p.b}">
      <span class="cs">${p.acs} / ${p.bcs}</span>
      <span class="od" style="color:${urgent?'#EF6D6D':'#6E7F93'}">${p.t_cpa.toFixed(0)} s</span>
      <div class="sub ${p.d_cpa < 600 ? 'bad' : ''}">miss ${p.d_cpa.toFixed(0)} m at closest approach</div>
    </div>`;
  }).join('');
  box.querySelectorAll('.strip').forEach(el => el.onclick = () => {
    probePair = { a:+el.dataset.a, b:+el.dataset.b };
    runProbe(); pairs(LAST);          // selecting a pair freezes the run
  });
}

async function runProbe() {
  if (!probePair) return;
  // freezes the simulation server-side so the picture cannot move under us
  const x = await post('/explain', probePair);
  if (x.error) { scope.probe = null; $('#prbbox').style.display = 'none'; return; }
  scope.probe = x;
  $('#prbbox').style.display = '';
  const g = x.giver === x.a.id ? x.a : x.b, h = x.giver === x.a.id ? x.b : x.a;
  $('#x_pair').textContent = `${x.a.cs} / ${x.b.cs}`;
  $('#x_geom').textContent = x.geometry || '—';
  $('#x_tcpa').textContent = x.t_cpa.toFixed(0) + ' s';
  const dc = $('#x_dcpa'); dc.textContent = x.d_cpa.toFixed(0) + ' m';
  dc.className = 'v ' + (x.d_cpa < x.sep_required ? 'bad' : 'ok');
  $('#x_req').textContent = x.sep_required.toFixed(0) + ' m';
  $('#x_dz').textContent = x.dz.toFixed(0) + ' m (min ' + x.vert_sep.toFixed(0) + ')';
  $('#x_rule').textContent = x.rule || '';
  $('#x_giver').textContent = g.cs + ' · ' + g.ph;
  $('#x_holder').textContent = h.cs + ' · ' + h.ph;
  $('#x_grace').textContent = x.other_joins
    ? `past ${x.grace_s}s — both now manoeuvre` : `within ${x.grace_s}s`;
  $('#x_pz').textContent = `${x.R.toFixed(0)} × ${x.resofach} = ${x.R_eff.toFixed(0)} m`;
  if (x.dv && x.command) {
    const c = x.command, k = x.kinematic;
    $('#x_dv').textContent = x.dv.mag.toFixed(2) + ' m/s';
    $('#x_hdg').textContent = `${c.hdg_now.toFixed(0)}° → ${c.hdg_new.toFixed(0)}° (${c.turn_deg>0?'+':''}${c.turn_deg.toFixed(1)}°)`;
    $('#x_gs').textContent = `${c.gs_now.toFixed(0)} → ${c.gs_new.toFixed(0)} kt (${c.dv_kt>0?'+':''}${c.dv_kt.toFixed(1)})`;
    const bk = $('#x_bank');
    bk.textContent = `${k.bank_needed.toFixed(1)}° of ${k.bank_limit.toFixed(0)}°`;
    bk.className = 'v ' + (k.clipped ? 'bad' : 'ok');
    const mostlySpeed = Math.abs(c.turn_deg) < 3 && Math.abs(c.dv_kt) > 3;
    if (!x.in_regime) {
      $('#x_note').textContent = `Outside the resolver's operating regime: it acts only `
        + `inside ${x.horizon.toFixed(0)} s to closest approach and with time still to run. `
        + `MVP's magnitude divides by time-to-CPA, so the numbers above are a singularity, `
        + `not a command the simulator would issue.`;
      return;
    }
    $('#x_note').textContent = 'Simulation held for the probe. ' + k.note + (mostlySpeed
      ? ' — the repulsion is almost entirely along-track, so MVP resolves it by changing SPEED rather than heading. A lateral-only resolver would discard this.'
      : '');
  } else {
    ['x_dv','x_hdg','x_gs','x_bank'].forEach(i => $('#'+i).textContent = '—');
    $('#x_note').textContent = x.in_regime
      ? (x.dv_error || 'resolver declined this pair')
      : `Simulation held. No command shown: this pair is outside the resolver's `
        + `operating regime, which is inside ${x.horizon.toFixed(0)} s to closest `
        + `approach with time still to run. MVP's magnitude divides by time-to-CPA, `
        + `so a command computed here would be a singularity rather than advice.`;
  }
}

/* ---------------- control ---------------- */
const post = (url, b) => fetch(url, { method:'POST', headers:{'Content-Type':'application/json'},
                                      body: JSON.stringify(b) }).then(r => r.json());
$('#play').onclick  = () => post('/api', { action:'play' });
$('#pause').onclick = () => post('/api', { action:'pause' });
$('#fit').onclick   = () => scope.fit();
// The slider is LOGARITHMIC over sim-minutes per wall-second, from real time
// (1/60) to one simulated hour per second (60). Linear in sim-min/s put the whole
// useful presentation range -- real time to a few times it -- inside the first
// pixel, and the old "×8" label read as 8× real time when it meant 480×.
const spdOf = i => (1 / 60) * Math.pow(3600, i / 100);
const spdLabel = v => {
  const x = v * 60;                                   // × real time
  if (x < 1.5) return 'real time';
  return (x < 10 ? x.toFixed(1) : Math.round(x)) + '× real';
};
$('#speed').oninput = e => {
  const v = spdOf(+e.target.value);
  $('#spdv').textContent = spdLabel(v);
  post('/api', { action:'speed', value: v });
};

const FIELDS = ['network','strategic','tactical','seed','demand_per_h','duration_h',
  'initial_soc','battery_kwh','cruise_speed_kt','reserve_min','lateral_sep_m',
  'vertical_sep_m','lookahead_s','tactical_horizon_s','max_ground_delay_min',
  'wind_mean_kt','wind_dir_deg','wind_turbulence','wind_seed','headwind_margin_kt',
  'iaf_dist_m'];
function rebuild() {
  const b = { action:'build' };
  FIELDS.forEach(k => { const el = document.getElementById(k); if (el) b[k] = el.value; });
  b.wind_shear = $('#wind_shear').checked;
  b.terminal_procedure = $('#terminal_procedure').checked;
  $('#pill').textContent = 'building'; $('#pill').className = 'pill off';
  post('/api', b).then(onGeometry);
}
$('#rebuild').onclick = rebuild;
$('#rebuild2').onclick = rebuild;
$('#rebuild3').onclick = rebuild;
$('#rebuild4').onclick = rebuild;

['proc','rings','legs','trails','blocks','leaders','fixes'].forEach(k =>
  $('#o_' + k).onchange = e => scope.opt[k] = e.target.checked);

// ---- safety events: the map and the list -------------------------------
// The counters answer "how many"; this answers "which, where and when", which
// is the only form a fix can be made from. Markers persist for the whole run
// rather than fading like the live conflict flashes, because the pattern -- a
// cluster at one vertiport inside one half hour -- IS the finding.
let safRows = [], safFilter = null;
const SAF_COLOR = { intrusion:'#EF6D6D', reserve_breach:'#F0A857',
                    hold_exhausted:'#F0A857', los_energy:'#EF6D6D',
                    los_kinematic:'#EF6D6D', los_no_tactical:'#EF6D6D',
                    divert_enroute:'#7FA7D4', divert_alternate:'#7FA7D4' };
const SAF_SET = {
  int: ['intrusion','los_energy','los_kinematic','los_no_tactical'],
  res: ['reserve_breach','hold_exhausted'],
  div: ['divert_enroute','divert_alternate'] };

function safShown() {
  return safFilter ? safRows.filter(r => safFilter.includes(r.kind)) : safRows;
}
function renderSafety() {
  const rows = safShown();
  const n = document.getElementById('saf-n');
  if (n) n.textContent = rows.length ? '(' + rows.length + ')' : '';
  const list = document.getElementById('saf-list');
  if (!list) return;
  list.innerHTML = rows.length ? rows.slice(-200).reverse().map(r =>
    '<div class="strip saf" data-i="' + safRows.indexOf(r) + '">' +
      '<span class="cs" style="color:' + (SAF_COLOR[r.kind] || '#C3D0DE') + '">' +
        (r.cs || '—') + '</span>' +
      '<span class="od">' + r.clock + '</span>' +
      '<div class="sub">' + r.kind.replace(/_/g, ' ') +
        (r.other_cs ? ' with ' + r.other_cs : '') +
        (r.near ? ' · ' + r.near.code + ' +' + r.near.km.toFixed(1) + ' km' : '') +
      '</div>' +
      '<div class="sub">' +
        (r.alt_m != null ? r.alt_m.toFixed(0) + ' m' : '') +
        (r.sep_m != null ? ' · ' + r.sep_m.toFixed(0) + ' m apart' : '') +
        (r.sep_z_m != null ? ' / ' + r.sep_z_m.toFixed(0) + ' m vert' : '') +
        (r.soc != null ? ' · SoC ' + (r.soc * 100).toFixed(0) + '%' : '') +
      '</div>' +
    '</div>').join('') : '<div class="empty">no events yet</div>';
  [...list.querySelectorAll('.saf')].forEach(el => el.onclick = () => {
    const r = safRows[+el.dataset.i];
    if (r && r.lat != null) scope.centreOn(r.lat, r.lon);
  });
  const on = document.getElementById('o_safety');
  scope.safety = (on && on.checked)
    ? rows.filter(r => r.lat != null)
          .map(r => ({ lat:r.lat, lon:r.lon, colour:SAF_COLOR[r.kind] }))
    : [];
}
function loadSafety() {
  fetch('/safety').then(r => r.json()).then(d => {
    safRows = d.rows || []; renderSafety();
  }).catch(() => {});
}
function bindSafety() {
  const b = (id, fn) => { const el = document.getElementById(id); if (el) el.onclick = fn; };
  b('saf-refresh', loadSafety);
  b('saf-csv', () => { window.location = '/safety?csv=1'; });
  b('saf-f-all', () => { safFilter = null; renderSafety(); });
  b('saf-f-int', () => { safFilter = SAF_SET.int; renderSafety(); });
  b('saf-f-res', () => { safFilter = SAF_SET.res; renderSafety(); });
  b('saf-f-div', () => { safFilter = SAF_SET.div; renderSafety(); });
  const on = document.getElementById('o_safety');
  if (on) on.onchange = renderSafety;
  // Poll only while the pane is open; the run can produce thousands of events.
  setInterval(() => {
    const pane = document.getElementById('p-saf');
    if (pane && pane.classList.contains('on')) loadSafety();
  }, 4000);
}
bindSafety();


const bm = $('#basemap');
Object.entries(PROVIDERS).forEach(([k, v]) => bm.add(new Option(v.label, k)));
bm.value = 'esri_dark';
bm.onchange = e => scope.tiles.setProvider(e.target.value);
$('#symbol').onchange = e => scope.opt.symbol = e.target.value;

/* ---------------- schedule import ---------------- */
$('#schedfile').onchange = async e => {
  const f = e.target.files[0]; if (!f) return;
  const txt = await f.text();
  let rows = [];
  try {
    if (f.name.endsWith('.json')) {
      const j = JSON.parse(txt);
      rows = Array.isArray(j) ? j : (j.flights || j.rows || []);
    } else {
      const [head, ...lines] = txt.trim().split(/\r?\n/);
      const cols = head.split(',').map(s => s.trim());
      rows = lines.filter(Boolean).map(l => {
        const v = l.split(','); const o = {};
        cols.forEach((c, i) => o[c] = v[i]); return o;
      });
    }
  } catch (err) { showError('schedule parse failed: ' + err.message); return; }
  $('#schednote').textContent = `importing ${rows.length} legs…`;
  post('/api', { action:'schedule', rows }).then(g => {
    onGeometry(g);
    $('#schednote').textContent = `Flying ${g.imported_rows} imported legs.`;
  });
};
$('#clearsched').onclick = () => post('/api', { action:'clear_schedule' }).then(onGeometry);

/* ---------------- model probes ---------------- */
function vehParams() {
  return { battery_kwh:$('#battery_kwh').value, cruise_kt:$('#cruise_speed_kt').value,
           reserve_min:$('#reserve_min').value };
}
async function refreshModels() {
  const v = vehParams();
  const [pw, al, rg, bt] = await Promise.all([
    post('/probe', { probe:'power', ...v }),
    post('/probe', { probe:'altitude', v_kt:v.cruise_kt, ...v }),
    post('/probe', { probe:'range', ...v }),
    post('/probe', { probe:'battery', battery_kwh:v.battery_kwh,
                     charger_kw:$('#charger_kw').value }),
  ]);
  if (!pw.error) plot($('#c_pow'),
    [{ x:pw.v, y:pw.shaft, color:'#3FC1B0' }, { x:pw.v, y:pw.drawn, color:'#5AA9E6', dash:[4,3] }],
    { xlab:'true airspeed [m/s]', marks:[
      { x:pw.v_cruise*0.514444, label:'cruise', color:'#F0A857' },
      { x:pw.v_best*0.514444, label:'best range', color:'#5FD08A' }] });
  if (!al.error) plot($('#c_alt'), [{ x:al.alt, y:al.shaft, color:'#A78BFA' }],
    { xlab:'altitude [m]' });
  if (!rg.error) plot($('#c_rng'), [{ x:rg.soc, y:rg.km, color:'#5FD08A' }],
    { xlab:'departure SoC [%]' });
  if (!bt.error) {
    plot($('#c_bat'), [{ x:bt.soc, y:bt.charge_min, color:'#F0A857' }],
      { xlab:'arrival SoC [%]' });
    $('#b_fato').textContent = bt.fato_per_h.toFixed(1) + ' /h';
    $('#b_gate').textContent = bt.gate_per_h[bt.soc.indexOf(55)].toFixed(1) + ' /h';
    $('#b_use').textContent = bt.usable_kwh.toFixed(1) + ' kWh';
    $('#b_c').textContent = bt.c_rate.toFixed(2) + ' C';
  }
  const mi = await post('/probe', { probe:'mission', dist_km:$('#m_dist').value,
                                    hold_s:$('#m_hold').value, ...v });
  if (!mi.error && mi.t.length) {
    plot($('#c_mis'), [{ x:mi.t, y:mi.shaft, color:'#3FC1B0' }],
      { xlab:'time [s]', bands:mi.bands, bandColor:n => PHCOL[n] });
    plot($('#c_misalt'), [{ x:mi.t, y:mi.alt, color:'#5AA9E6' }],
      { xlab:'time [s]', bands:mi.bands, bandColor:n => PHCOL[n] });
    const s = mi.summary;
    $('#m_sum').innerHTML = `block <b>${s.block_time_min?.toFixed(1)}</b> min ·
      <b>${s.energy_kwh?.toFixed(1)}</b> kWh · <b>${s.wh_per_km?.toFixed(0)}</b> Wh/km ·
      peak <b>${s.peak_power_kw?.toFixed(0)}</b> kW · landing SoC
      <b>${(100*s.soc_final).toFixed(0)}</b>%`;
  }
}
$('#reprobe').onclick = refreshModels;
addEventListener('resize', () => { if ($('#p-mod').classList.contains('on')) refreshModels(); });

post('/api', { action:'speed', value: spdOf(+$('#speed').value) });
connect();

// ---- recorded tour: overview -> busiest vertiports -> overview, saved as video
$('#tour').onclick = async () => {
  const b = $('#tour'); b.disabled = true; b.textContent = 'RECORDING… (about 70 s)';
  try {
    const r = await recordTour(scope, post, () => LAST);
    b.textContent = `SAVED (${(r.bytes / 1e6).toFixed(1)} MB)`;
  } catch (e) { b.textContent = 'RECORD FAILED: ' + e.message; }
  setTimeout(() => { b.disabled = false; b.textContent = 'RECORD TOUR'; }, 6000);
};
