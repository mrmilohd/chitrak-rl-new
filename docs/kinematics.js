// Chitrak's joint tree, copied from mujoco/chitrak_full_mesh.xml, plus a
// kinematic trot. This draws plausible leg motion; it is not the trained policy.
export const LEGS = ['fl', 'fr', 'bl', 'br'];

const side = { fl: 1, fr: -1, bl: 1, br: -1 };   // +1 = left

export const TREE = {
  fl: { hip: [0.1034, 0.0557689, -0.018465],  thigh: [0.021575, 0.021, 0],         calf: [-0.13, -5e-5, 0], roll: 1 },
  fr: { hip: [0.1034, -0.0557689, -0.018465], thigh: [0.022055, -0.021, 0.00041],  calf: [-0.13, 5e-5, 0],  roll: 1 },
  bl: { hip: [-0.1034, 0.055769, -0.018465],  thigh: [-0.041945, 0.021, 0.00041],  calf: [-0.13, -5e-5, 0], roll: -1 },
  br: { hip: [-0.1034, -0.0557689, -0.018465], thigh: [-0.041945, -0.021, 0.00041], calf: [-0.13, 5e-5, 0], roll: -1 },
};
for (const l of LEGS) TREE[l].pitch = side[l];    // pitch + knee axis = (0, pitch, 0)

// Validated stance from chitrak_isaac/robots/chitrak.py: [hip roll, hip pitch, knee]
export const STANCE = Object.fromEntries(LEGS.map(l => [l, [0, -side[l] * 0.722868, side[l] * 1.586182]]));
export const STANCE_HEIGHT = 0.242081;

// Trot clock used by the best policy: 2.5 Hz, diagonal pairs half a cycle apart.
export const FREQ = 2.5;
const PHASE = { fl: 0, br: 0, fr: 0.5, bl: 0.5 };

const rotY = (p, a) => { const c = Math.cos(a), s = Math.sin(a); return [c * p[0] + s * p[2], p[1], -s * p[0] + c * p[2]]; };
const rotX = (p, a) => { const c = Math.cos(a), s = Math.sin(a); return [p[0], c * p[1] - s * p[2], s * p[1] + c * p[2]]; };
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

// Foot position in the torso frame for joint angles q.
export function fk(leg, q, tip) {
  const t = TREE[leg];
  let p = add(rotY(tip, t.pitch * q[2]), t.calf);
  p = add(rotY(p, t.pitch * q[1]), t.thigh);
  return add(rotX(p, t.roll * q[0]), t.hip);
}

// Numeric IK against the real FK. The README warns that the textbook 2-link
// solution is 16 degrees off at the knee on this robot.
export function ik(leg, target, q, tip, iters = 4) {
  q = q.slice();
  for (let k = 0; k < iters; k++) {
    const p = fk(leg, q, tip), e = target.map((v, i) => v - p[i]);
    const J = [0, 1, 2].map(j => { const d = q.slice(); d[j] += 1e-5; return fk(leg, d, tip).map((v, i) => (v - p[i]) / 1e-5); });
    const A = [0, 1, 2].map(r => [0, 1, 2].map(c => J[r][0] * J[c][0] + J[r][1] * J[c][1] + J[r][2] * J[c][2] + (r === c ? 1e-6 : 0)));
    const b = [0, 1, 2].map(r => J[r][0] * e[0] + J[r][1] * e[1] + J[r][2] * e[2]);
    const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    const D = det(A);
    for (let c = 0; c < 3; c++) q[c] += det(A.map((row, r) => row.map((v, i) => (i === c ? b[r] : v)))) / D;
  }
  return q;
}

// Foot target in the torso frame at time t for a body velocity (vx, vy, wz).
export function footTarget(leg, home, t, v, duty, gain) {
  const u = (t * FREQ + PHASE[leg]) % 1, stance = duty / FREQ;
  const vx = v[0] - v[2] * home[1], vy = v[1] + v[2] * home[0];
  if (u < duty) { const s = 0.5 - u / duty; return { p: [home[0] + vx * stance * s, home[1] + vy * stance * s, home[2]], down: true }; }
  const w = (u - duty) / (1 - duty), s = -0.5 + w * w * (3 - 2 * w);
  return { p: [home[0] + vx * stance * s, home[1] + vy * stance * s, home[2] + 0.024 * gain * Math.sin(Math.PI * w) ** 2], down: gain < 0.05 };
}
