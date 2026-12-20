// Packs description/meshes/*.STL and the recorded autoresearch results into the
// files the page loads. Usage: node docs/tools/build_assets.mjs <path to ar_runs>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const docs = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const meshes = path.join(docs, '..', 'description', 'meshes');
const runs = process.argv[2];
const BEST = '1217_0516_2c17bd8', SECOND_SEED = '1217_0557_4f3c6a1';

const parts = [], index = [];
let offset = 0;
const push = arr => { const b = Buffer.from(arr.buffer, arr.byteOffset, arr.byteLength); const at = offset; parts.push(b); offset += b.length; const pad = (4 - offset % 4) % 4; if (pad) { parts.push(Buffer.alloc(pad)); offset += pad; } return at; };
const tips = {};
for (const file of fs.readdirSync(meshes).filter(f => f.endsWith('.STL')).sort()) {
  const b = fs.readFileSync(path.join(meshes, file)), n = b.readUInt32LE(80);
  const map = new Map(), verts = [], idx = [];
  for (let t = 0; t < n; t++) {
    const tri = [];
    for (let v = 0; v < 3; v++) {
      const q = [0, 1, 2].map(k => Math.round(b.readFloatLE(84 + t * 50 + 12 + v * 12 + k * 4) * 1e5)); // 10 micron grid
      const key = q.join();
      if (!map.has(key)) { map.set(key, verts.length / 3); verts.push(...q); }
      tri.push(map.get(key));
    }
    if (new Set(tri).size === 3) idx.push(...tri);
  }
  const name = file.replace('_link.STL', ''), wide = verts.length / 3 > 65535;
  index.push({ name, pos: push(Int16Array.from(verts)), verts: verts.length / 3, idx: push(wide ? Uint32Array.from(idx) : Uint16Array.from(idx)), count: idx.length, wide });
  if (verts.some(v => Math.abs(v) > 32767)) throw new Error('mesh exceeds int16 range: ' + name);
  if (name.endsWith('calf')) { // foot tip: mean of the vertices furthest from the knee
    const P = []; for (let i = 0; i < verts.length; i += 3) P.push([verts[i] / 1e5, verts[i + 1] / 1e5, verts[i + 2] / 1e5]);
    const far = Math.max(...P.map(p => Math.hypot(...p))), end = P.filter(p => Math.hypot(...p) > far - 0.004);
    tips[name.slice(0, 2)] = [0, 1, 2].map(k => +(end.reduce((s, p) => s + p[k], 0) / end.length).toFixed(5));
  }
}
fs.writeFileSync(path.join(docs, 'assets', 'chitrak.bin'), Buffer.concat(parts));
fs.writeFileSync(path.join(docs, 'assets', 'chitrak.json'), JSON.stringify({ scale: 1e-5, tips, meshes: index }));

const read = id => JSON.parse(fs.readFileSync(path.join(runs, id, 'result.json'), 'utf8'));
const best = read(BEST);
const all = fs.readdirSync(runs).sort().filter(id => fs.existsSync(path.join(runs, id, 'result.json')))
  .map(id => ({ id, ...read(id) })).filter(r => r.scorer_version === 2)
  .map(r => ({ id: r.id, score: r.score, ...(r.id === BEST && { best: true }), ...(r.id === SECOND_SEED && { seed2: true }) }));
fs.writeFileSync(path.join(docs, 'assets', 'results.json'), JSON.stringify({
  best: { id: BEST, score: best.score, parts: best.parts },
  commands: best.phases.map(p => ({ cmd: [p.vx, p.vy, p.wz], err_xy: +p.err_xy.toFixed(4), err_wz: +p.err_wz.toFixed(4), duty: +p.duty.toFixed(3), alive: p.alive })),
  runs: all,
}));
console.log('tips', tips, '| runs', all.length, '| bin', (offset / 1e6).toFixed(2), 'MB | tris', index.reduce((s, m) => s + m.count / 3, 0));
