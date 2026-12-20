import * as THREE from 'three';
import { toCreasedNormals } from './vendor/BufferGeometryUtils.js';
import { LEGS, TREE, STANCE, STANCE_HEIGHT } from './kinematics.js';

// Loads the packed CAD and returns { root, pose(leg, q), tips }. root is z-up.
export async function loadRobot(base = 'assets/') {
  const get = async f => { const r = await fetch(base + f); if (!r.ok) throw new Error(f + ' ' + r.status); return r; };
  const [meta, bin] = await Promise.all([get('chitrak.json').then(r => r.json()), get('chitrak.bin').then(r => r.arrayBuffer())]);
  const shell = new THREE.MeshStandardMaterial({ color: 0xf7f4ec, roughness: 0.55, metalness: 0.05 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2b2924, roughness: 0.5, metalness: 0.25 });
  const mesh = {};
  for (const m of meta.meshes) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(Float32Array.from(new Int16Array(bin, m.pos, m.verts * 3), v => v * meta.scale), 3));
    g.setIndex(new THREE.BufferAttribute(m.wide ? new Uint32Array(bin, m.idx, m.count) : new Uint16Array(bin, m.idx, m.count), 1));
    const o = new THREE.Mesh(toCreasedNormals(g, 0.6), m.name.endsWith('hip') ? dark : shell);
    o.castShadow = o.receiveShadow = true;
    mesh[m.name] = o;
  }
  const root = new THREE.Group();
  root.position.z = STANCE_HEIGHT;
  root.add(mesh.torso);
  const joints = {};
  for (const l of LEGS) {
    const t = TREE[l], mk = (parent, pos, name) => { const g = new THREE.Group(); g.position.set(...pos); g.add(mesh[name]); parent.add(g); return g; };
    const hip = mk(root, t.hip, l + '_hip'), thigh = mk(hip, t.thigh, l + '_thigh'), calf = mk(thigh, t.calf, l + '_calf');
    joints[l] = [hip, thigh, calf];
  }
  const pose = (l, q) => {
    joints[l][0].rotation.x = TREE[l].roll * q[0];
    joints[l][1].rotation.y = TREE[l].pitch * q[1];
    joints[l][2].rotation.y = TREE[l].pitch * q[2];
  };
  LEGS.forEach(l => pose(l, STANCE[l]));
  return { root, pose, tips: meta.tips };
}
