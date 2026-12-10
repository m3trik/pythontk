// An indicator light seen from where a person stands.
//
// An indicator is an emissive material with named states (the `render_effects`
// record's `states`: off, green, amber...). A real one is a few millimetres
// across -- at a metre and a half it covers a pixel or two of a headset's
// view, too few for its colour, let alone its blinking, to read, and the
// look keeps bloom off (it would halo every bright surface, not the lights).
// So each indicator light wears a glow card (each island of an indicator mesh:
// one mesh may hold many lights): a soft camera-facing disc in the
// emission's colour, never smaller on screen than MIN_PIXELS, drawn only
// while the emission is on, at the light's centre and depth-tested, so what
// stands before the light hides it, and as faded as its part. Close up it sits inside the light's own glow; far
// off it is what says the light is lit. It is the record's rule for every
// runtime that reads indicators; nothing in the file says to draw it, as an
// indicator always needs to be seen.

import * as THREE from 'three';
import { plural } from './format.js';
import { materialsOf } from './model.js';
import { VISIBILITY } from './records.js';
import { indexNames, resolveName } from './resolve.js';
import { onBeforeDraw, readExtras } from './scene.js';

/** The least a lit indicator's glow covers on screen, in pixels across:
 * enough for its colour and its flashing to read from where a person stands,
 * no more (at 10 a board's LEDs drew as balls several lenses wide; at 6 they read
 * as specks, a step too small: the user, 2026-11-29). */
export const MIN_PIXELS = 8;
/** The glow's width over its light's, close up: a halo just past the lens (at
 * 2.5 the card reached well past the lens, and the panel a light sits flush in
 * cut its far half away). */
const HALO = 1.4;
/** Below this emission (its largest channel, linear) the light reads as off. */
const LIT = 0.01;

/** @type {{mesh: any, material: any, card: any, radius: number, centre: any}[]} */
let cards = [];
let texture = null;

// A soft disc, bright at its centre, gone at its rim (made once, shared).
function glowTexture() {
  if (texture) return texture;
  const size = 64;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  const gradient = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  gradient.addColorStop(0, 'rgba(255,255,255,1)');
  gradient.addColorStop(0.25, 'rgba(255,255,255,0.6)');
  gradient.addColorStop(1, 'rgba(255,255,255,0)');
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, size, size);
  texture = new THREE.CanvasTexture(canvas);
  return texture;
}

/**
 * The names of *gltf*'s materials its `render_effects` record names as
 * indicators (those with states), each bound by the one rule every reader
 * binds a name by (resolveName): exactly, else the one material its leaf
 * after the last ':' matches, as an import may drop the namespace. A leaf
 * several materials share binds none, an issue of the load.
 * @param {object} gltf
 * @param {object[]} [issues] The load's issues, which such a tie joins.
 * @returns {Set<string>}
 */
export function indicatorMaterials(gltf, issues = []) {
  const names = new Set();
  const entries = (readExtras(gltf, VISIBILITY)?.materials || []).filter(
    (entry) => Array.isArray(entry.states) && entry.states.length && entry.material);
  if (!entries.length) return names;
  const worn = new Set();
  gltf.scene?.traverse((mesh) => {
    if (mesh.isMesh) for (const material of materialsOf(mesh)) worn.add(material.name);
  });
  const index = indexNames(worn, (name) => name);
  const tied = [];
  for (const entry of entries) {
    const found = resolveName(index, entry.material);
    for (const name of found.nodes || []) names.add(name);
    if (found.status === 'ambiguous') tied.push(entry.material);
  }
  if (tied.length) {
    const one = tied.length === 1;
    issues.push({
      level: 'warning',
      text: `${plural(tied.length, 'indicator')} ${one ? 'wears' : 'wear'} no glow: nothing tells ${one ? 'its material' : 'their materials'} apart from a namesake`,
      names: tied,
    });
  }
  return names;
}

/** Drop every card (a new model loads). */
export function clearIndicators() {
  for (const { card } of cards) {
    card.removeFromParent();
    card.material.dispose();
  }
  cards = [];
}

// Each light *geometry* holds: an island of its triangles (welded by position:
// a lens's hard edges split its vertices), a sphere in its own space as
// computeBoundingSphere measures one (its box's centre, its farthest vertex).
// One mesh may hold many: a board's fourteen lights combined. A twin in
// another runtime keeps this rule.
function islands(geometry) {
  const position = geometry.attributes.position;
  const index = geometry.index ? geometry.index.array : null;
  const corners = index ? index.length : position.count;
  const vertex = (k) => (index ? index[k] : k);
  const welded = new Int32Array(position.count);
  const at = new Map();
  for (let i = 0; i < position.count; i++) {
    const key = `${Math.round(position.getX(i) * 1e5)},${Math.round(position.getY(i) * 1e5)},${Math.round(position.getZ(i) * 1e5)}`;
    let w = at.get(key);
    if (w === undefined) {
      w = at.size;
      at.set(key, w);
    }
    welded[i] = w;
  }
  const root = Int32Array.from({ length: at.size }, (_, i) => i);
  const find = (x) => {
    while (root[x] !== x) {
      root[x] = root[root[x]];
      x = root[x];
    }
    return x;
  };
  for (let t = 0; t + 2 < corners; t += 3) {
    const a = find(welded[vertex(t)]);
    root[find(welded[vertex(t + 1)])] = a;
    root[find(welded[vertex(t + 2)])] = a;
  }
  const point = new THREE.Vector3();
  const boxes = new Map();
  for (let k = 0; k < corners; k++) {
    const v = vertex(k);
    const island = find(welded[v]);
    if (!boxes.has(island)) boxes.set(island, new THREE.Box3());
    boxes.get(island).expandByPoint(point.fromBufferAttribute(position, v));
  }
  const far = new Map();
  const centres = new Map([...boxes].map(([island, box]) => [island, box.getCenter(new THREE.Vector3())]));
  for (let k = 0; k < corners; k++) {
    const v = vertex(k);
    const island = find(welded[v]);
    const d = centres.get(island).distanceToSquared(point.fromBufferAttribute(position, v));
    if (d > (far.get(island) ?? -1)) far.set(island, d);
  }
  return [...centres].map(([island, centre]) => ({ centre, radius: Math.sqrt(far.get(island)) }));
}

/**
 * Give each light of each mesh of *parts* wearing an indicator material a glow card.
 * @param {{gltf: object}[]} parts The loaded parts, each its own record.
 * @param {any} holder Where the cards hang (the scene).
 * @param {object[]} [issues] The load's issues (indicatorMaterials).
 * @returns {number} How many cards.
 */
export function setupIndicators(parts, holder, issues = []) {
  clearIndicators();
  for (const { gltf } of parts) {
    const names = indicatorMaterials(gltf, issues);
    if (!names.size) continue;
    gltf.scene.traverse((mesh) => {
      if (!mesh.isMesh) return;
      const material = materialsOf(mesh).find((m) => names.has(m.name));
      if (!material) return;
      for (const { centre, radius } of islands(mesh.geometry)) {
        // Depth-tested at the light's centre: what stands before the light (the case it sits in) hides the glow.
        const card = new THREE.Sprite(new THREE.SpriteMaterial({
          map: glowTexture(), blending: THREE.AdditiveBlending, depthTest: true, depthWrite: false, transparent: true,
          toneMapped: false, fog: false,
        }));
        card.name = `${mesh.name} glow`;
        card.visible = false;
        card.renderOrder = 1;  // after the opaque scene: added over it
        holder.add(card);
        cards.push({ mesh, material, card, radius, centre });
      }
    });
  }
  return cards.length;
}

const world = new THREE.Vector3();
const scale = new THREE.Vector3();
const buffer = new THREE.Vector2();

// Each draw: every card at its light, in its emission's colour, at least
// MIN_PIXELS across for this camera (a headset's eye, or the page's).
function place(renderer, drawn, camera) {
  if (!cards.length) return;
  const eye = camera.isArrayCamera && camera.cameras.length ? camera.cameras[0] : camera;
  // A headset's eye is its viewport, in pixels; the page's, what it draws into.
  const height = eye.viewport?.w || renderer.getRenderTarget()?.height || renderer.getDrawingBufferSize(buffer).y || 1;
  // The view's height over its distance, off the projection itself: an XR
  // eye's frustum is the headset's (and asymmetric), its `fov` never set.
  const perspective = eye.isPerspectiveCamera ? 2 / eye.projectionMatrix.elements[5] : 0;
  for (const { mesh, material, card, radius, centre } of cards) {
    const colour = material.emissive;
    const lit = colour ? Math.max(colour.r, colour.g, colour.b) * (material.emissiveIntensity ?? 1) : 0;
    // Shown while lit and in the scene drawn, every node up to it visible.
    let node = mesh;
    let shown = lit > LIT;
    for (; shown && node && node !== drawn; node = node.parent) shown = node.visible;
    shown = shown && node === drawn;
    card.visible = shown;
    if (!shown) continue;
    mesh.getWorldScale(scale);
    const reach = radius * Math.max(scale.x, scale.y, scale.z);
    const size = 2 * reach * HALO;
    // At the light's centre, never moved toward the eye: moved, its lower half stood before the case it sits in.
    mesh.localToWorld(world.copy(centre));
    card.position.copy(world);
    const distance = eye.getWorldPosition(scale).distanceTo(world);
    // The world size MIN_PIXELS spans at that distance (an orthographic view: none).
    const least = perspective ? (MIN_PIXELS / height) * perspective * distance : 0;
    card.scale.setScalar(Math.max(size, least));
    card.material.color.setRGB(colour.r, colour.g, colour.b).multiplyScalar(material.emissiveIntensity ?? 1);
    // A light glows as its part shows: a fade's opacity on its material dims its card too.
    card.material.opacity = Math.min(1, lit) * Math.min(1, material.opacity ?? 1);
    card.updateMatrixWorld();  // the scene's matrices were updated before this hook
  }
}

onBeforeDraw(place);
