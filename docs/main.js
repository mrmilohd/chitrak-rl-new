import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { loadRobot } from './robot.js';
import { LEGS, STANCE, fk, ik, footTarget } from './kinematics.js';

const $ = id => document.getElementById(id);

// [label, [vx, vy, wz], key]. Every command here is one the policy was tested on.
const PADS = [
  ['Turn left', [0, 0, 0.5], 'q'], ['Forward', [0.5, 0, 0], 'w'], ['Turn right', [0, 0, -0.5], 'e'],
  ['Left', [0, 0.5, 0], 'a'], ['Stop', [0, 0, 0], ' '], ['Right', [0, -0.5, 0], 'd'],
  ['Arc', [0.5, 0, 0.5], 'z'], ['Back', [-0.5, 0, 0], 's'], ['Diagonal', [0.35, 0.35, 0], 'c'],
];
let command = PADS[1][1], results = null;

const buttons = PADS.map(([label, cmd]) => {
  const b = document.createElement('button');
  b.type = 'button';
  b.textContent = label;
  b.onclick = () => drive(cmd);
  $('pads').append(b);
  return b;
});

function drive(cmd) {
  command = cmd;
  buttons.forEach((b, i) => b.setAttribute('aria-pressed', PADS[i][1] === cmd));
  const [vx, vy, wz] = cmd, v = Math.hypot(vx, vy), ask = [];
  if (v) ask.push(v.toFixed(2) + ' m/s');
  if (wz) ask.push(Math.abs(wz).toFixed(2) + ' rad/s');
  $('r-ask').textContent = ask.join(' + ') || 'Stand still';
  const r = results?.commands.find(c => c.cmd.every((x, i) => x === cmd[i]));
  if (!r) return;
  $('r-xy').textContent = r.err_xy.toFixed(3) + ' m/s';
  $('r-wz').textContent = r.err_wz.toFixed(3) + ' rad/s';
  $('r-duty').textContent = Math.round(r.duty * 100) + '%';
}
drive(command);

let heroVisible = true;
addEventListener('keydown', e => {
  if (!heroVisible || e.metaKey || e.ctrlKey || e.altKey || e.key === ' ') return;
  const p = PADS.find(p => p[2] === e.key.toLowerCase());
  if (p) drive(p[1]);
});

// Experiment chart
function drawRuns() {
  const svg = $('runs'), W = svg.clientWidth, H = svg.clientHeight, L = 34, B = 30, T = 24;
  const runs = results.runs, x = i => L + 8 + i * (W - L - 24) / (runs.length - 1), y = s => T + (80 - s) / 60 * (H - T - B);
  let out = '';
  for (const s of [20, 40, 60, 80]) out += `<line x1="${L}" x2="${W}" y1="${y(s)}" y2="${y(s)}" stroke="#0b1520" stroke-opacity="${s === 20 ? 1 : .22}"/><text x="0" y="${y(s) + 5}">${s}</text>`;
  let top = -1, path = '';
  runs.forEach((r, i) => { if (r.score > top) { path += path ? `H${x(i)}V${y(r.score)}` : `M${x(i)} ${y(r.score)}`; top = r.score; } });
  out += `<path d="${path}H${x(runs.length - 1)}" fill="none" stroke="#0b1520" stroke-width="2"/>`;
  runs.forEach((r, i) => { const hot = r.best || r.seed2; out += `<circle cx="${x(i)}" cy="${y(r.score)}" r="${hot ? 8 : 5}" fill="${r.best ? '#fff' : r.seed2 ? '#119cf8' : '#0b1520'}" ${r.seed2 ? 'stroke="#fff" stroke-width="3"' : ''}><title>${r.id}: ${r.score.toFixed(1)}</title></circle>`; });
  const b = runs.findIndex(r => r.best), s = runs.findIndex(r => r.seed2);
  out += `<text class="tag" x="${x(b)}" y="${y(runs[b].score) - 16}" text-anchor="end">Best run, ${runs[b].score.toFixed(1)}</text>`;
  out += `<text class="tag" x="${W}" y="${y(33)}" text-anchor="end">Same setup, new seed, ${runs[s].score.toFixed(1)}</text><line x1="${x(s)}" x2="${x(s)}" y1="${y(runs[s].score) + 13}" y2="${y(33) - 18}" stroke="#0b1520"/>`;
  out += `<text x="${L + 8}" y="${H - 6}">First run</text><text x="${W}" y="${H - 6}" text-anchor="end">Latest</text>`;
  svg.innerHTML = out;
}
fetch('assets/results.json').then(r => r.json()).then(r => {
  results = r;
  drive(command);
  drawFrames();
  new ResizeObserver(drawRuns).observe($('runs'));
}).catch(e => console.error('Could not load results', e));

// Simulator frames, cut from the best run's replay
function drawFrames() {
  const way = (v, a, b) => (v ? (v > 0 ? a : b) : '');
  $('frames').replaceChildren(...results.commands.map(({ cmd: [vx, vy, wz] }, i) => {
    const move = [way(vx, 'forward', 'back'), way(vy, 'left', 'right')].filter(Boolean).join(' + ');
    const turn = way(wz, 'turn left', 'turn right'), speed = Math.hypot(vx, vy);
    const text = [move && `${move} ${speed.toFixed(2)} m/s`, turn && `${turn} ${Math.abs(wz).toFixed(2)} rad/s`].filter(Boolean).join(', ') || 'stand still';
    const li = document.createElement('li'), pic = document.createElement('i');
    pic.style.backgroundPosition = `${(i % 9) * 12.5}% ${Math.floor(i / 9) * 50}%`;
    li.append(pic, text[0].toUpperCase() + text.slice(1));
    return li;
  }));
}

// Dimensions over the side view. tools/shot.html renders it at 2800 px per metre,
// with the torso origin at (860, 330).
{
  const X = m => 860 + m * 2800, Z = m => 330 - m * 2800, ground = Z(-0.242);
  const bar = (x1, y1, x2, y2) => { const v = x1 === x2, t = 12; return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>` + [[x1, y1], [x2, y2]].map(([x, y]) => v ? `<line x1="${x - t}" x2="${x + t}" y1="${y}" y2="${y}"/>` : `<line x1="${x}" x2="${x}" y1="${y - t}" y2="${y + t}"/>`).join(''); };
  $('dims').innerHTML = `<line x1="60" x2="1540" y1="${ground}" y2="${ground}"/>`
    + bar(1480, Z(0), 1480, ground) + `<text x="1460" y="${(Z(0) + ground) / 2}" text-anchor="end">242 mm</text>`
    + bar(X(-0.1453), 90, X(0.1255), 90) + `<text x="${X(-0.01)}" y="66" text-anchor="middle">271 mm between hips</text>`;
}

// 3D stage
async function stage() {
  const canvas = $('stage'), hero = canvas.parentElement;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  const BRAND = 0x119cf8, scene = new THREE.Scene();
  scene.background = new THREE.Color(BRAND);
  scene.fog = new THREE.Fog(BRAND, 1.1, 2.6);

  const world = new THREE.Group();          // z-up, like the simulator
  world.rotation.x = -Math.PI / 2;
  scene.add(world);
  const cell = 0.25, pts = [];
  for (let i = -16; i <= 16; i++) pts.push(i * cell, -4, 0, i * cell, 4, 0, -4, i * cell, 0, 4, i * cell, 0);
  const grid = new THREE.LineSegments(new THREE.BufferGeometry().setAttribute('position', new THREE.Float32BufferAttribute(pts, 3)), new THREE.LineBasicMaterial({ color: 0x0b78c4 }));
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(8, 8), new THREE.ShadowMaterial({ color: 0x04284a, opacity: 0.42 }));
  floor.position.z = 0.0006;
  floor.receiveShadow = true;
  world.add(grid, floor);

  scene.add(new THREE.HemisphereLight(0xffffff, 0x6fb9ee, 1.5));
  const key = new THREE.DirectionalLight(0xffffff, 2.6);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -0.45, right: 0.45, top: 0.45, bottom: -0.45, near: 0.1, far: 3 });
  key.shadow.bias = -0.0006;
  key.shadow.normalBias = 0.002;
  scene.add(key, key.target);

  const robot = await loadRobot(), home = {}, q = {};
  world.add(robot.root);
  for (const l of LEGS) { home[l] = fk(l, STANCE[l], robot.tips[l]); q[l] = STANCE[l]; }

  const camera = new THREE.PerspectiveCamera(26, 1, 0.05, 10), orbit = new OrbitControls(camera, canvas);
  orbit.enableZoom = orbit.enablePan = false;
  orbit.minPolarAngle = 0.9; orbit.maxPolarAngle = 1.5;
  canvas.style.touchAction = 'pan-y';
  camera.position.set(0.95, 0.5, 1.05);
  const resize = () => {
    const w = hero.clientWidth, h = hero.clientHeight, tall = w < 860;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    const d = tall ? Math.max(1.9, 1.4 / camera.aspect) : Math.max(1.45, 2.15 / camera.aspect);
    camera.position.sub(orbit.target).setLength(d).add(orbit.target);
    scene.fog.near = d * 0.95; scene.fog.far = d * 2.1;
    // shift the picture so the robot clears the title and the controls
    camera.setViewOffset(w, h, tall ? 0 : -w * 0.17, tall ? h * 0.07 : h * 0.035, w, h);
  };

  const still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (still) drive(PADS[4][1]);   // start standing; the buttons still work
  let x = 0, y = 0, yaw = 0, t = 0, gain = 0, last = performance.now();
  const v = [0, 0, 0], at = new THREE.Vector3(), prev = new THREE.Vector3(0, 0.15, 0);
  orbit.target.copy(prev);
  new ResizeObserver(resize).observe(hero);
  resize();

  const frame = now => {
    const dt = Math.min((now - last) / 1000, 0.04);
    last = now;
    const ease = 1 - Math.exp(-dt * 6), moving = command.some(Boolean);
    for (let i = 0; i < 3; i++) v[i] += (command[i] - v[i]) * ease;
    gain += ((moving ? 1 : 0) - gain) * ease;
    t += dt;
    yaw += v[2] * dt;
    x += (v[0] * Math.cos(yaw) - v[1] * Math.sin(yaw)) * dt;
    y += (v[0] * Math.sin(yaw) + v[1] * Math.cos(yaw)) * dt;
    robot.root.position.x = x; robot.root.position.y = y; robot.root.rotation.z = yaw;
    for (const l of LEGS) { q[l] = ik(l, footTarget(l, home[l], t, v, 0.61, gain).p, q[l], robot.tips[l]); robot.pose(l, q[l]); }
    grid.position.x = floor.position.x = Math.round(x / cell) * cell;
    grid.position.y = floor.position.y = Math.round(y / cell) * cell;
    at.set(x, 0.15, -y);
    camera.position.add(at).sub(prev);
    orbit.target.copy(at);
    prev.copy(at);
    key.target.position.copy(at);
    key.position.set(at.x + 0.5, 1.3, at.z + 0.35);
    orbit.update();
    renderer.render(scene, camera);
  };
  new IntersectionObserver(([e]) => {
    heroVisible = e.isIntersecting;
    last = performance.now();
    renderer.setAnimationLoop(heroVisible ? frame : null);
  }).observe(hero);
}
stage().catch(e => {
  console.error('3D view unavailable', e);
  $('stage').style.display = 'none';
  document.querySelector('.hero').classList.add('flat');
});
