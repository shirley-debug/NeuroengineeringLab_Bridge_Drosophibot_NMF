// Drosophibot II browser viewer: the robot model (full_fly_physics_gravity.xml)
// simulated with MuJoCo compiled to WebAssembly and drawn with Three.js.
// Modelled on flygym's wasm/viewer (NeuroMechFly's browser viewer) and reusing
// its MuJoCo-WASM + Three.js plumbing (flygym/wasm/shared/). Additions for the
// robot: gait playback (the three gaits baked by build_viewer_assets.py, played
// the same way as walk_test.py), absolute servo-parameter sliders per servo type,
// and a live readout of travel, foot contact and servo load.

import * as THREE from 'three';
import { OrbitControls } from '../../wasm/shared/vendor/three/OrbitControls.js';
import {
  loadScene, makeFailOverlay, makeStepper, makeStatsMeter,
  buildMeshes, syncMeshes, pool,
} from '../../wasm/shared/scene.js';

const ASSETS = './assets';
const overlayEl = document.getElementById('overlay');
const overlayMsg = document.getElementById('overlay-msg');
const fail = makeFailOverlay(overlayEl, 'viewer');

// gait playback timing, as walk_test.py: hold the standing pose, then blend in
const SETTLE_S = 3.0;
const BLEND_S = 1.0;
const MAX_SUBSTEPS = 80;          // physics steps per animation frame (1 ms each)
const READOUT_EVERY_S = 0.25;     // wall time between readout refreshes
// drawing scales (the model is in metres)
const FORCE_M_PER_N = 0.008;      // contact-force arrow length per newton
const FORCE_MAX_LEN = 0.25;
const PERTURB_STIFFNESS = 400;    // N/m, Shift+drag spring
const PERTURB_MAX_N = 80;

main().catch((e) => fail('Unexpected error while starting up.', e));

async function main() {
  const { mj, model, data, meta } = await loadScene({
    assetsDir: ASSETS, xmlName: 'robot.xml',
    onStage: (msg) => { overlayMsg.textContent = msg; },
  });
  buildApp(mj, model, data, meta);
  overlayEl.classList.add('hidden');
}

function buildApp(mj, model, data, meta) {
  const stage = document.getElementById('stage');
  THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
  document.getElementById('subtitle').textContent =
    `MuJoCo in the browser · robot ${meta.mass.toFixed(2)} kg · ${meta.actuators.length} servos. ` +
    'Play a gait, then change the servo parameters while it walks.';

  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  stage.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(40, 1, 0.01, 50);
  camera.up.set(0, 0, 1);
  camera.position.set(0.95, -0.75, 0.55);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0.03, 0.12);
  controls.minDistance = 0.2;
  controls.maxDistance = 8;

  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const key = new THREE.DirectionalLight(0xffffff, 1.1); key.position.set(2, -3, 4);
  const fill = new THREE.DirectionalLight(0xffffff, 0.45); fill.position.set(-3, 2, 1);
  scene.add(key, fill);
  const grid = new THREE.GridHelper(20, 200, 0x6b7280, 0x44484f); // 0.1 m cells
  grid.rotateX(Math.PI / 2);
  grid.material.opacity = 0.35; grid.material.transparent = true;
  scene.add(grid);

  const meshGroup = buildMeshes(model, meta);
  scene.add(meshGroup);
  const viz = buildVisualizers(scene, meta.cone);

  // --- simulation state ---
  const nu = model.nu;
  const sim = { paused: false, speed: 1, mode: 'manual', gait: null, restCtrl: new Float64Array(nu) };
  const params = buildPhysicsParams(mj, model, data, meta);
  const sliders = buildSliders(meta, data);
  const readout = buildReadout(model, data, meta);

  const gaitSel = document.getElementById('gait-select');
  for (const [k, g] of Object.entries(meta.gaits)) {
    const o = document.createElement('option'); o.value = k; o.textContent = g.label;
    gaitSel.appendChild(o);
  }

  function resetTo(keyframe) {
    mj.mj_resetDataKeyframe(model, data, keyframe);
    mj.mj_forward(model, data);
    perturb.clear();
    for (let u = 0; u < nu; u++) sim.restCtrl[u] = data.ctrl[u];
    params.setSpringRef();
    readout.restart();
  }

  function gaitTarget(t, out) {
    const g = sim.gait;
    if (t < SETTLE_S) { out.set(sim.restCtrl); return 'settling'; }
    if (t < SETTLE_S + BLEND_S) {
      const w = (t - SETTLE_S) / BLEND_S, f0 = g.targets[0];
      for (let u = 0; u < nu; u++) out[u] = (1 - w) * sim.restCtrl[u] + w * f0[u];
      return 'blending in';
    }
    const n = g.targets.length;
    let s = (t - SETTLE_S - BLEND_S) / g.dt;
    if (!g.loop && s >= n - 1) { out.set(g.targets[n - 1]); return 'clip finished (holding last frame)'; }
    s %= n;
    const i = Math.floor(s), w = s - i, a = g.targets[i], b = g.targets[(i + 1) % n];
    for (let u = 0; u < nu; u++) out[u] = (1 - w) * a[u] + w * b[u];
    return 'walking';
  }

  document.getElementById('play').addEventListener('click', () => {
    sim.gait = meta.gaits[gaitSel.value];
    resetTo(sim.gait.keyframe);
    sim.mode = 'gait';
    readout.startGait(SETTLE_S + BLEND_S);
    sliders.setEnabled(false);
  });
  document.getElementById('stop').addEventListener('click', () => {
    sim.mode = 'manual';
    sliders.setEnabled(true);
    sliders.syncFromCtrl();
  });
  document.getElementById('reset').addEventListener('click', () => {
    sim.mode = 'manual';
    resetTo(0);
    sliders.setEnabled(true);
    sliders.syncFromCtrl();
  });
  const pauseBtn = document.getElementById('pause');
  pauseBtn.addEventListener('click', () => {
    sim.paused = !sim.paused;
    pauseBtn.textContent = sim.paused ? 'Resume' : 'Pause';
    pauseBtn.classList.toggle('primary', sim.paused);
  });
  document.getElementById('speed').addEventListener('change', (e) => { sim.speed = parseFloat(e.target.value); });
  document.getElementById('reset-physics').addEventListener('click', () => params.reset());

  const flags = { contacts: false, forces: false, joints: false, actuators: false, follow: true };
  for (const [id, k] of [['t-contacts', 'contacts'], ['t-forces', 'forces'], ['t-joints', 'joints'],
    ['t-actuators', 'actuators'], ['t-follow', 'follow']]) {
    document.getElementById(id).addEventListener('change', (e) => { flags[k] = e.target.checked; });
  }
  const home = { pos: camera.position.clone(), target: controls.target.clone() };
  document.getElementById('reset-view').addEventListener('click', () => {
    const tb = 3 * meta.torso;
    const off = new THREE.Vector3(data.xpos[tb], data.xpos[tb + 1], 0);
    camera.position.copy(home.pos).add(off);
    controls.target.copy(home.target).add(off);
    controls.update();
  });

  const perturb = setupPerturb({ renderer, camera, controls, meshGroup, model, data, scene });
  resetTo(0);
  window.viewer = { mj, model, data, meta, sim }; // handle for the browser console

  function resize() {
    const w = stage.clientWidth, h = stage.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(1, h);
    camera.updateProjectionMatrix();
  }
  window.addEventListener('resize', resize);
  resize();

  // --- main loop ---
  const dt = meta.timestep;
  const statsEl = document.getElementById('stats');
  const stepper = makeStepper(dt, MAX_SUBSTEPS);
  let phase = 'manual control';
  const statsMeter = makeStatsMeter(dt, ({ fps, rtf }) => {
    statsEl.innerHTML = `${fps.toFixed(0)} fps · ${rtf.toFixed(2)}× realtime<br>` +
      `t = ${data.time.toFixed(1)} s · ${sim.paused ? 'paused' : phase}`;
  });
  const target = new Float64Array(nu);
  const lastTorso = new THREE.Vector3(data.xpos[3 * meta.torso], data.xpos[3 * meta.torso + 1], 0);
  let lastWall = performance.now(), sinceReadout = 0;

  function frame() {
    requestAnimationFrame(frame);
    const now = performance.now();
    const wallDt = Math.min((now - lastWall) / 1000, 0.1);
    lastWall = now;

    let nSteps = 0;
    if (!sim.paused) {
      nSteps = stepper.advance(wallDt * sim.speed, () => {
        if (sim.mode === 'gait') {
          phase = gaitTarget(data.time, target);
          for (let u = 0; u < nu; u++) data.ctrl[u] = target[u];
        } else phase = 'manual control';
        perturb.apply();
        mj.mj_step(model, data);
        readout.sample();
      });
    } else {
      mj.mj_forward(model, data);
    }

    // camera follows the torso horizontally
    const tb = 3 * meta.torso;
    const cur = new THREE.Vector3(data.xpos[tb], data.xpos[tb + 1], 0);
    if (flags.follow) {
      const d = cur.clone().sub(lastTorso);
      camera.position.add(d); controls.target.add(d);
    }
    lastTorso.copy(cur);

    syncMeshes(meshGroup, data);
    viz.update(model, data, flags);
    perturb.updateGizmo();
    controls.update();
    renderer.render(scene, camera);
    statsMeter(now / 1000, nSteps);

    sinceReadout += wallDt;
    if (sinceReadout > READOUT_EVERY_S) {
      sinceReadout = 0;
      readout.render(sim.mode === 'gait' ? phase : 'manual control');
      if (sim.mode === 'gait') sliders.syncFromCtrl();
    }
  }
  requestAnimationFrame(frame);
}

// Servo P gain setting that gives stiffness kp, interpolated from [[P, kp], ...]
// (MX-28: dissertation Table 3.4; XM540: e-Manual estimate).
function pGainFor(table, kp) {
  for (let i = 1; i < table.length; i++) {
    const [p0, k0] = table[i - 1], [p1, k1] = table[i];
    if (kp <= k1 || i === table.length - 1) return Math.round(p0 + (p1 - p0) * (kp - k0) / (k1 - k0));
  }
  return null;
}

// --- servo parameters: absolute values per servo type -----------------------
function buildPhysicsParams(mj, model, data, meta) {
  const container = document.getElementById('physics-params');
  const NGAIN = mj.mjNGAIN || 10;
  const acts = meta.actuators;
  const inputs = [];

  const slider = (label, unit, min, max, step, init, decimals, onChange, extra = null) => {
    const row = document.createElement('div'); row.className = 'param-row';
    const header = document.createElement('div'); header.className = 'param-header';
    const lbl = document.createElement('span');
    lbl.textContent = `${label} (default ${init.toFixed(decimals)} ${unit})`;
    const valEl = document.createElement('span'); valEl.className = 'val';
    header.append(lbl, valEl);
    const input = document.createElement('input');
    input.type = 'range'; input.min = min; input.max = max; input.step = step; input.value = init;
    const apply = () => {
      const v = parseFloat(input.value);
      valEl.textContent = `${v.toFixed(decimals)} ${unit}` + (extra ? extra(v) : '');
      valEl.classList.toggle('changed', Math.abs(v - init) > step / 2);
      onChange(v);
    };
    input.addEventListener('input', apply);
    input.dataset.init = init;
    row.append(header, input);
    container.appendChild(row);
    inputs.push({ input, apply });
    apply();
  };
  const group = (text) => {
    const h = document.createElement('div'); h.className = 'param-group'; h.textContent = text;
    container.appendChild(h);
  };

  const RANGES = {
    'MX-28': { kp: [0, 40, 0.1], damping: [0, 5, 0.01], torque: [0.5, 10, 0.1],
      label: 'MX-28 servos (TrF, FTi, front ThC1/ThC3)' },
    'XM540': { kp: [0, 150, 0.5], damping: [0, 10, 0.01], torque: [1, 30, 0.1],
      label: 'XM540 servos (CTr)' },
  };
  for (const [servo, d] of Object.entries(meta.servoDefaults)) {
    const r = RANGES[servo];
    const mine = acts.filter((a) => a.servo === servo);
    group(r.label);
    slider('Gain / stiffness kp', 'N·m/rad', ...r.kp, d.kp, 1, (v) => {
      for (const a of mine) {
        model.actuator_gainprm[a.id * NGAIN] = v;
        model.actuator_biasprm[a.id * NGAIN + 1] = -v;
      }
    }, meta.pGain && meta.pGain[servo] ? (v) => ` · P gain ≈ ${pGainFor(meta.pGain[servo], v)}` : null);
    slider('Damping', 'N·m·s/rad', ...r.damping, d.damping, 2, (v) => {
      for (const a of mine) model.dof_damping[a.dofadr] = v;
    });
    slider('Torque limit', 'N·m', ...r.torque, d.torque, 1, (v) => {
      for (const a of mine) {
        model.actuator_forcerange[2 * a.id] = -v;
        model.actuator_forcerange[2 * a.id + 1] = v;
      }
    });
  }

  group('Passive and contact');
  slider('Passive joint spring, all joints', 'N·m/rad', 0, 20, 0.1, 0, 1, (v) => {
    for (const a of acts) model.jnt_stiffness[a.jointId] = v;
  });
  const frictionGeoms = [meta.floor, ...Object.values(meta.feet)];
  slider('Foot–floor friction', '', 0.1, 3, 0.05, meta.friction, 2, (v) => {
    for (const g of frictionGeoms) model.geom_friction[3 * g] = v;
  });

  return {
    reset() {
      for (const { input, apply } of inputs) { input.value = input.dataset.init; apply(); }
    },
    // the passive spring pulls each joint toward the pose it was reset to
    setSpringRef() {
      if (!model.qpos_spring) return;
      for (const a of acts) model.qpos_spring[a.qposadr] = data.qpos[a.qposadr];
    },
  };
}

// --- live readout: travel, feet on the floor, most loaded servos -----------
function buildReadout(model, data, meta) {
  const table = document.getElementById('readout');
  const feetEl = document.getElementById('feet');
  const loadsEl = document.getElementById('loads');
  const legs = Object.keys(meta.feet);
  const legName = { lf: 'LF', lm: 'LM', lh: 'LH', rf: 'RF', rm: 'RM', rh: 'RH' };
  const footEls = {};
  for (const l of legs) {
    const el = document.createElement('div'); el.className = 'foot';
    el.innerHTML = `<span>${legName[l]}</span><span class="pct"></span>`;
    feetEl.appendChild(el); footEls[l] = el;
  }
  const footGeom = Object.fromEntries(legs.map((l) => [meta.feet[l], l]));
  const nu = model.nu, tb = 3 * meta.torso;
  let start = null, walkFrom = Infinity, samples = 0;
  const down = Object.fromEntries(legs.map((l) => [l, 0]));
  const touching = new Set();
  const atLimit = new Float64Array(nu);   // samples spent at the torque limit
  let z0 = data.xpos[tb + 2];

  // The torso body frame is turned 90° about x from the world: its local -z axis
  // points forward (world +y when standing). Heading = that axis in the floor plane.
  const heading = () => {
    const m = data.xmat, r = 9 * meta.torso;
    return [-m[r + 2], -m[r + 5]];
  };
  let h0 = heading();

  function contactsNow() {
    touching.clear();
    for (let i = 0; i < data.ncon; i++) {
      const c = data.contact.get(i);
      const g1 = c.geom1 ?? c.geom[0], g2 = c.geom2 ?? c.geom[1];
      if (g1 === meta.floor && footGeom[g2]) touching.add(footGeom[g2]);
      else if (g2 === meta.floor && footGeom[g1]) touching.add(footGeom[g1]);
    }
  }

  return {
    restart() {
      start = null; walkFrom = Infinity; samples = 0;
      for (const l of legs) down[l] = 0;
      atLimit.fill(0); z0 = data.xpos[tb + 2]; h0 = heading();
    },
    startGait(tWalk) { walkFrom = tWalk; },
    sample() {
      if (data.time < walkFrom) return;
      if (!start) { start = [data.xpos[tb], data.xpos[tb + 1]]; z0 = data.xpos[tb + 2]; h0 = heading(); }
      contactsNow();
      samples++;
      for (const l of touching) down[l]++;
      for (let u = 0; u < nu; u++) {
        if (Math.abs(data.actuator_force[u]) >= 0.99 * model.actuator_forcerange[2 * u + 1]) atLimit[u]++;
      }
    },
    render(phase) {
      contactsNow();
      const x = data.xpos[tb], y = data.xpos[tb + 1];
      const h = heading();
      const turn = Math.atan2(h0[0] * h[1] - h0[1] * h[0], h0[0] * h[0] + h0[1] * h[1]) * 180 / Math.PI;
      const walking = start !== null;
      const fwd = walking ? (y - start[1]) * 1000 : 0, side = walking ? (x - start[0]) * 1000 : 0;
      const rows = [
        ['Status', phase],
        ['Forward since walking began', walking ? `${fwd.toFixed(0)} mm` : '–'],
        ['Sideways (right +)', walking ? `${side.toFixed(0)} mm` : '–'],
        ['Turned (left +)', walking ? `${turn.toFixed(1)}°` : '–'],
        ['Body height change', walking ? `${((data.xpos[tb + 2] - z0) * 1000).toFixed(1)} mm` : '–'],
      ];
      table.innerHTML = rows.map(([k, v]) => `<tr><td class="k">${k}</td><td>${v}</td></tr>`).join('');
      for (const l of legs) {
        footEls[l].classList.toggle('down', touching.has(l));
        footEls[l].querySelector('.pct').textContent =
          samples ? `${Math.round(100 * down[l] / samples)}% down` : (touching.has(l) ? 'down' : 'up');
      }
      const loads = [];
      for (let u = 0; u < nu; u++) {
        const a = meta.actuators[u];
        const lag = Math.abs(data.qpos[a.qposadr] - data.ctrl[u]) * 180 / Math.PI;
        const now = Math.abs(data.actuator_force[u]) / model.actuator_forcerange[2 * u + 1];
        loads.push({ name: a.name, now, lag, lim: samples ? atLimit[u] / samples : 0 });
      }
      loads.sort((p, q) => q.now - p.now);
      const cls = (f) => (f >= 0.99 ? 'bad' : f >= 0.8 ? 'warn' : '');
      loadsEl.innerHTML = loads.slice(0, 5).map((r) =>
        `<tr><td class="k">${r.name}</td><td><span class="load ${cls(r.now)}">${Math.round(100 * r.now)}%</span>` +
        ` · ${r.lag.toFixed(1)}°` +
        (samples ? ` <span class="load ${r.lim > 0.05 ? 'bad' : r.lim > 0.005 ? 'warn' : ''}" title="share of walking time spent at the torque limit">(at limit ${(100 * r.lim).toFixed(1)}% of time)</span>` : '') +
        '</td></tr>').join('');
    },
  };
}

// --- on-top visualizers: contacts, contact forces, joints, servo torque ----
function buildVisualizers(scene, cone) {
  const group = new THREE.Group(); scene.add(group);
  const onTop = (color) => new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true });
  const sphere = new THREE.SphereGeometry(1, 12, 8);
  const contactPool = pool(() => { const m = new THREE.Mesh(sphere, onTop(0x21d4fd)); m.renderOrder = 5; group.add(m); return m; });
  const arrow = (color) => () => {
    const a = new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(), 0.05, color, 0.015, 0.008);
    a.line.material.depthTest = false; a.cone.material.depthTest = false; a.renderOrder = 4;
    group.add(a); return a;
  };
  const forcePool = pool(arrow(0x76ff03));
  const jointPool = pool(arrow(0xffd54f));
  const actPool = pool(arrow(0xe040fb));
  const v = new THREE.Vector3();
  const cf = [0, 0, 0];
  const contactFrameForce = (data, c) => {
    const adr = c.efc_address, dim = c.dim, ef = data.efc_force, mu = c.friction;
    if (cone === 1) { cf[0] = ef[adr]; cf[1] = dim > 1 ? ef[adr + 1] : 0; cf[2] = dim > 2 ? ef[adr + 2] : 0; return; }
    let fn = 0; for (let k = 0; k < 2 * (dim - 1); k++) fn += ef[adr + k];
    cf[0] = fn; cf[1] = dim > 1 ? mu[0] * (ef[adr] - ef[adr + 1]) : 0; cf[2] = dim > 2 ? mu[1] * (ef[adr + 2] - ef[adr + 3]) : 0;
  };

  function update(model, data, flags) {
    contactPool.begin(); forcePool.begin();
    if (flags.contacts || flags.forces) {
      for (let i = 0; i < data.ncon; i++) {
        const c = data.contact.get(i), p = c.pos;
        if (flags.contacts) { const s = contactPool.next(); s.position.set(p[0], p[1], p[2]); s.scale.setScalar(0.008); s.visible = true; }
        if (flags.forces) {
          contactFrameForce(data, c); const fr = c.frame;
          v.set(cf[0] * fr[0] + cf[1] * fr[3] + cf[2] * fr[6],
                cf[0] * fr[1] + cf[1] * fr[4] + cf[2] * fr[7],
                cf[0] * fr[2] + cf[1] * fr[5] + cf[2] * fr[8]);
          const mag = v.length();
          if (mag > 1e-6) {
            const a = forcePool.next(); a.position.set(p[0], p[1], p[2]);
            a.setDirection(v.multiplyScalar(1 / mag));
            a.setLength(Math.min(FORCE_MAX_LEN, mag * FORCE_M_PER_N), 0.02, 0.01); a.visible = true;
          }
        }
      }
    }
    contactPool.end(); forcePool.end();

    jointPool.begin(); actPool.begin();
    const xa = data.xanchor, ax = data.xaxis;
    for (let j = 0; flags.joints && j < model.njnt; j++) {
      if (model.jnt_type[j] !== 3) continue;
      const a = jointPool.next();
      v.set(ax[3 * j], ax[3 * j + 1], ax[3 * j + 2]);
      a.position.set(xa[3 * j], xa[3 * j + 1], xa[3 * j + 2]).addScaledVector(v, -0.03);
      a.setDirection(v); a.setLength(0.06, 0.015, 0.008); a.visible = true;
    }
    for (let u = 0; flags.actuators && u < model.nu; u++) {
      const j = model.actuator_trnid[2 * u], f = data.actuator_force[u];
      const a = actPool.next();
      v.set(ax[3 * j], ax[3 * j + 1], ax[3 * j + 2]); if (f < 0) v.multiplyScalar(-1);
      a.position.set(xa[3 * j], xa[3 * j + 1], xa[3 * j + 2]);
      a.setDirection(v); a.setLength(0.02 + Math.min(0.15, Math.abs(f) * 0.015), 0.015, 0.009); a.visible = true;
    }
    jointPool.end(); actPool.end();
  }
  return { update };
}

// --- Shift+drag to push a body (via data.xfrc_applied) ----------------------
function setupPerturb({ renderer, camera, controls, meshGroup, model, data, scene }) {
  const dom = renderer.domElement;
  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  const plane = new THREE.Plane(), target = new THREE.Vector3(), n = new THREE.Vector3();
  const giz = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
    new THREE.LineBasicMaterial({ color: 0xff5252, depthTest: false, transparent: true }));
  giz.renderOrder = 6; giz.visible = false; scene.add(giz);
  let drag = null;
  const setNDC = (e) => { const r = dom.getBoundingClientRect(); ndc.set(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1); };
  const grab = new THREE.Vector3();
  const currentGrab = () => {
    const bx = data.xpos, bm = data.xmat, b = 3 * drag.bodyId, r = 9 * drag.bodyId, o = drag.local;
    return grab.set(bx[b] + bm[r] * o[0] + bm[r + 1] * o[1] + bm[r + 2] * o[2],
      bx[b + 1] + bm[r + 3] * o[0] + bm[r + 4] * o[1] + bm[r + 5] * o[2],
      bx[b + 2] + bm[r + 6] * o[0] + bm[r + 7] * o[1] + bm[r + 8] * o[2]);
  };
  dom.addEventListener('pointerdown', (e) => {
    if (e.button !== 0 || !e.shiftKey) return;
    setNDC(e); ray.setFromCamera(ndc, camera);
    const hit = ray.intersectObjects(meshGroup.userData.items.map((it) => it.mesh), false)[0];
    if (!hit || hit.object.userData.bodyId <= 0) return;
    const bodyId = hit.object.userData.bodyId, bx = data.xpos, bm = data.xmat, b = 3 * bodyId, r = 9 * bodyId;
    const d = [hit.point.x - bx[b], hit.point.y - bx[b + 1], hit.point.z - bx[b + 2]];
    const local = [0, 1, 2].map((k) => bm[r + k] * d[0] + bm[r + 3 + k] * d[1] + bm[r + 6 + k] * d[2]);
    camera.getWorldDirection(n); plane.setFromNormalAndCoplanarPoint(n, hit.point);
    drag = { bodyId, local, target: hit.point.clone() };
    controls.enabled = false; dom.setPointerCapture(e.pointerId); e.preventDefault();
  });
  dom.addEventListener('pointermove', (e) => {
    if (!drag) return;
    setNDC(e); ray.setFromCamera(ndc, camera);
    if (ray.ray.intersectPlane(plane, target)) drag.target.copy(target);
  });
  const up = () => { if (drag) { clear(); controls.enabled = true; } };
  dom.addEventListener('pointerup', up); dom.addEventListener('pointercancel', up);
  const f = new THREE.Vector3(), rv = new THREE.Vector3(), tq = new THREE.Vector3();
  function apply() {
    if (!drag) return;
    const cur = currentGrab();
    f.copy(drag.target).sub(cur).multiplyScalar(PERTURB_STIFFNESS);
    if (f.length() > PERTURB_MAX_N) f.setLength(PERTURB_MAX_N);
    const ci = data.xipos, b = drag.bodyId;
    rv.set(cur.x - ci[3 * b], cur.y - ci[3 * b + 1], cur.z - ci[3 * b + 2]); tq.crossVectors(rv, f);
    const xf = data.xfrc_applied, o = 6 * b;
    xf[o] = f.x; xf[o + 1] = f.y; xf[o + 2] = f.z; xf[o + 3] = tq.x; xf[o + 4] = tq.y; xf[o + 5] = tq.z;
  }
  function updateGizmo() {
    if (!drag) { giz.visible = false; return; }
    const cur = currentGrab(), a = giz.geometry.attributes.position;
    a.setXYZ(0, cur.x, cur.y, cur.z); a.setXYZ(1, drag.target.x, drag.target.y, drag.target.z);
    a.needsUpdate = true; giz.visible = true;
  }
  function clear() {
    if (drag) { const xf = data.xfrc_applied, o = 6 * drag.bodyId; for (let i = 0; i < 6; i++) xf[o + i] = 0; }
    drag = null; giz.visible = false;
  }
  return { apply, updateGizmo, clear };
}

// --- joint target sliders (one per servo), with a tick at the actual angle --
function buildSliders(meta, data) {
  const container = document.getElementById('groups');
  const SWATCH = { lf: '#7e57c2', lm: '#5c6bc0', lh: '#42a5f5', rf: '#ef5350', rm: '#ff7043', rh: '#ffa726' };
  const rows = [];
  const deg = (rad) => `${(rad * 180 / Math.PI).toFixed(0)}°`;
  for (const gr of meta.groups) {
    const acts = meta.actuators.filter((a) => a.group === gr.key);
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    const sw = document.createElement('span'); sw.className = 'swatch'; sw.style.background = SWATCH[gr.key];
    summary.append(sw, document.createTextNode(`${gr.label} (${acts.length})`));
    details.appendChild(summary);
    for (const a of acts) {
      const [lo, hi] = a.ctrlrange;
      const wrap = document.createElement('div'); wrap.className = 'joint';
      const row = document.createElement('div'); row.className = 'row';
      const name = document.createElement('span'); name.textContent = `${a.dofLabel} · ${a.servo}`;
      const valEl = document.createElement('span'); valEl.className = 'val';
      row.append(name, valEl);
      const sld = document.createElement('div'); sld.className = 'sld';
      const tick = document.createElement('div'); tick.className = 'tick';
      const input = document.createElement('input');
      input.type = 'range'; input.min = lo; input.max = hi; input.step = 0.001; input.value = a.neutral;
      input.addEventListener('input', () => {
        const v = parseFloat(input.value); data.ctrl[a.id] = v; valEl.textContent = deg(v);
      });
      valEl.textContent = deg(a.neutral);
      sld.append(tick, input); wrap.append(row, sld); details.appendChild(wrap);
      rows.push({ a, input, valEl, tick, lo, hi });
    }
    container.appendChild(details);
  }
  (function tickLoop() {
    for (const r of rows) {
      const t = Math.max(0, Math.min(1, (data.qpos[r.a.qposadr] - r.lo) / (r.hi - r.lo)));
      r.tick.style.left = `${t * 100}%`;
    }
    requestAnimationFrame(tickLoop);
  })();
  return {
    setEnabled(on) { for (const r of rows) r.input.disabled = !on; },
    syncFromCtrl() {
      for (const r of rows) { const v = data.ctrl[r.a.id]; r.input.value = v; r.valEl.textContent = deg(v); }
    },
  };
}
