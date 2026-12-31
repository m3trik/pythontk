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
// stands before the light hides it, and as faded as its part. A flat light's (a
// lens, a dome) is folded along its middle: the half that would sink behind the
// light's own face, and the panel it is set in, lies on that face. Close up it
// sits inside the light's own glow; far off it is what says the light is lit. It
// is the record's rule for every runtime that reads indicators; nothing in the
// file says to draw it, as an indicator always needs to be seen.

import * as THREE from 'three';
import { plural } from './format.js';
import { materialsOf } from './model.js';
import { VISIBILITY } from './records.js';
import { indexNames, resolveName } from './resolve.js';
import { onBeforeDraw, readExtras, renderer } from './scene.js';

/** The least a lit indicator's glow covers on screen, in pixels across:
 * enough for its colour and its flashing to read from where a person stands,
 * no more (at 10 a board's LEDs drew as balls several lenses wide; at 6 they read
 * as specks, a step too small: the user, 2026-11-29). */
export const MIN_PIXELS = 8;
/** The glow's width over its light's, close up: a halo just past the lens (at
 * 2.5 the card reached well past it). */
const HALO = 1.4;
/** Below this emission (its largest channel, linear) the light reads as off. */
const LIT = 0.01;
/** A light is flat where its box is at most this share as thick as the narrower
 * of its other two sides: a lens or a dome (the course's are 0.38 as thick; half
 * a ball, 0.5), whose card is folded onto its face. */
const FLAT = 0.6;
/** How far past its light's face a folded card lies, a share of its width: off a
 * panel flush with that face, and under a fifth of a pixel far off, where the
 * card is MIN_PIXELS wide. */
const LIFT = 0.02;
/** The most the half on the face is stretched to look whole, however far off
 * that face it is seen: a view 76 degrees off. */
const STRETCH = 4;

/** @type {{mesh: any, material: any, card: any, radius: number, centre: any, half: any, hue: any}[]} */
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
    card.geometry.dispose();
    card.material.dispose();
  }
  cards = [];
}

// Each light *geometry* holds: an island of its triangles (welded by position:
// a lens's hard edges split its vertices), a sphere in its own space as
// computeBoundingSphere measures one (its box's centre, its farthest vertex),
// half its box's size, and the box its UVs of *channel* make: the part of an
// image it wears (the whole of it where the mesh has none). One mesh may hold
// many: a board's fourteen lights combined. A twin in another runtime keeps
// this rule.
function islands(geometry, channel = 0) {
  const position = geometry.attributes.position;
  const uv = geometry.attributes[channel ? `uv${channel}` : 'uv'];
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
  const spot = new THREE.Vector2();
  const boxes = new Map();
  const patches = new Map();
  for (let k = 0; k < corners; k++) {
    const v = vertex(k);
    const island = find(welded[v]);
    if (!boxes.has(island)) {
      boxes.set(island, new THREE.Box3());
      patches.set(island, uv ? new THREE.Box2() : WHOLE);
    }
    boxes.get(island).expandByPoint(point.fromBufferAttribute(position, v));
    if (uv) patches.get(island).expandByPoint(spot.fromBufferAttribute(uv, v));
  }
  const far = new Map();
  const centres = new Map([...boxes].map(([island, box]) => [island, box.getCenter(new THREE.Vector3())]));
  for (let k = 0; k < corners; k++) {
    const v = vertex(k);
    const island = find(welded[v]);
    const d = centres.get(island).distanceToSquared(point.fromBufferAttribute(position, v));
    if (d > (far.get(island) ?? -1)) far.set(island, d);
  }
  return [...centres].map(([island, centre]) => ({
    centre, radius: Math.sqrt(far.get(island)), half: boxes.get(island).getSize(new THREE.Vector3()).multiplyScalar(0.5),
    patch: patches.get(island),
  }));
}

/** The part of an image a light wears where its mesh does not tell: all of it. */
const WHOLE = new THREE.Box2(new THREE.Vector2(0, 0), new THREE.Vector2(1, 1));
/** Reads a part of an image this many times across, each the image's own mean of that step. */
const TAPS = 64;

/**
 * The hue an emission map gives a light, linear: the mean of the part of it the light wears, its largest channel brought
 * to 1 (a mostly dark map is no dimmer a light); white with no map, or where that part is black. Read on the graphics
 * card, as the map is drawn: a delivery's compressed images (KTX2) are ones no canvas draws.
 * @param {any} map A material's `emissiveMap`.
 * @param {any} [patch] The part, a THREE.Box2 in the light's own UVs (the map's transform is applied here): one image may
 *   colour many lights, each its own part of it.
 * @returns {any} A THREE.Color.
 */
export function hueOf(map, patch = WHOLE) {
  const hue = new THREE.Color(1, 1, 1);
  if (!map) return hue;
  if (map.matrixAutoUpdate) map.updateMatrix();
  const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: false });
  const reader = new THREE.ShaderMaterial({
    uniforms: { map: { value: map }, transform: { value: map.matrix }, low: { value: patch.min }, size: { value: patch.getSize(new THREE.Vector2()) } },
    vertexShader: 'void main() { gl_Position = vec4(position.xy * 2.0, 0.0, 1.0); }',
    fragmentShader: `
      uniform sampler2D map; uniform mat3 transform; uniform vec2 low; uniform vec2 size;
      const float TAPS = ${TAPS.toFixed(1)};
      void main() {
        vec2 across = (transform * vec3(size.x / TAPS, 0.0, 0.0)).xy, up = (transform * vec3(0.0, size.y / TAPS, 0.0)).xy;
        vec3 sum = vec3(0.0);
        for (float y = 0.5; y < TAPS; y += 1.0) {
          for (float x = 0.5; x < TAPS; x += 1.0) {
            sum += texture2DGradEXT(map, (transform * vec3(low + size * vec2(x, y) / TAPS, 1.0)).xy, across, up).rgb;
          }
        }
        gl_FragColor = vec4(sum / (TAPS * TAPS), 1.0);
      }`,
    depthTest: false, depthWrite: false, toneMapped: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), reader);
  quad.frustumCulled = false;
  const before = renderer.getRenderTarget();
  const xr = renderer.xr.enabled;
  renderer.xr.enabled = false;
  try {
    renderer.setRenderTarget(target);
    renderer.render(quad, new THREE.Camera());
    const mean = new Float32Array(4);
    renderer.readRenderTargetPixels(target, 0, 0, 1, 1, mean);
    const most = Math.max(mean[0], mean[1], mean[2]);
    if (most > 1e-4) hue.setRGB(mean[0] / most, mean[1] / most, mean[2] / most);
  } finally {
    renderer.setRenderTarget(before);
    renderer.xr.enabled = xr;
    quad.geometry.dispose();
    reader.dispose();
    target.dispose();
  }
  return hue;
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
      const map = material.emissiveMap;
      for (const { centre, radius, half, patch } of islands(mesh.geometry, map?.channel)) {
        // A square of an upper and a lower half, the lower one's edge moved as the light lies (place); culled by all
        // it can reach. Depth-tested: what stands before the light (the case it sits in) hides the glow.
        const square = new THREE.PlaneGeometry(1, 1, 1, 2);
        square.boundingSphere = new THREE.Sphere(new THREE.Vector3(), STRETCH);
        const card = new THREE.Mesh(square, new THREE.MeshBasicMaterial({
          map: glowTexture(), blending: THREE.AdditiveBlending, depthTest: true, depthWrite: false, transparent: true,
          toneMapped: false, fog: false,
        }));
        card.name = `${mesh.name} glow`;
        card.visible = false;
        card.renderOrder = 1;  // after the opaque scene: added over it
        holder.add(card);
        cards.push({ mesh, material, card, radius, centre, half, hue: hueOf(map, patch) });
      }
    });
  }
  return cards.length;
}

const world = new THREE.Vector3();
const scale = new THREE.Vector3();
const buffer = new THREE.Vector2();
const normal = new THREE.Vector3();
const toEye = new THREE.Vector3();
const up = new THREE.Vector3();
const side = new THREE.Vector3();
const axes = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
const lengths = [0, 0, 0];
const basis = new THREE.Matrix4();

// Whether a light whose box is *half* its size each way, in the space
// *matrixWorld* places, is flat as it stands: how far its face is from its
// centre, `normal` set to the way its thin side looks; -1 where it is round.
function faceOf(matrixWorld, half) {
  let thin = 0;
  for (let i = 0; i < 3; i += 1) {
    lengths[i] = axes[i].setFromMatrixColumn(matrixWorld, i).multiplyScalar(half.getComponent(i)).length();
    if (lengths[i] < lengths[thin]) thin = i;
  }
  const a = (thin + 1) % 3;
  const b = (thin + 2) % 3;
  const narrow = Math.min(lengths[a], lengths[b]);
  if (narrow <= 0 || lengths[thin] > FLAT * narrow) return -1;
  normal.crossVectors(axes[a].divideScalar(lengths[a]), axes[b].divideScalar(lengths[b])).normalize();
  return Math.abs(axes[thin].dot(normal));
}

// Turn *card*, *size* wide at its light's centre, and fold it. A round light's
// faces the camera, whole. A flat one's upper half faces the eye as well, and
// its lower half, which would sink behind the light's face and the panel round
// it, lies on that face, stretched as the view foreshortens it (at most
// STRETCH), so the disc looks whole. It goes no further before the light than
// its own face, so what stands before the light hides it still.
function fold(card, size, depth, eye) {
  let low = -0.5;
  let rise = 0;
  eye.getWorldQuaternion(card.quaternion);
  if (depth >= 0) {
    if (eye.isPerspectiveCamera) toEye.sub(card.position).normalize();  // from the eye's place (place)
    else toEye.set(0, 0, 1).applyQuaternion(card.quaternion);
    if (normal.dot(toEye) < 0) normal.negate();
    const cos = normal.dot(toEye);
    up.copy(toEye).multiplyScalar(-cos).add(normal);  // the way the face leans, across the view: the facing half's side
    const sin = up.length();
    if (sin <= 1e-4) up.set(0, 1, 0).applyQuaternion(card.quaternion).projectOnPlane(toEye);  // seen square on: any way
    up.normalize();
    const stretch = Math.min(1 / Math.max(cos, 1e-4), STRETCH);
    low = -0.5 * stretch * cos;
    rise = 0.5 * stretch * sin;
    card.quaternion.setFromRotationMatrix(basis.makeBasis(side.crossVectors(up, toEye), up, toEye));
    card.position.addScaledVector(normal, depth + LIFT * size);
  }
  const corners = card.geometry.attributes.position;
  if (corners.getY(4) !== low || corners.getZ(4) !== rise) {
    corners.setXYZ(4, -0.5, low, rise);
    corners.setXYZ(5, 0.5, low, rise);
    corners.needsUpdate = true;
  }
}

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
  for (const { mesh, material, card, radius, centre, half, hue } of cards) {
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
    const distance = eye.getWorldPosition(toEye).distanceTo(world);
    // The world size MIN_PIXELS spans at that distance (an orthographic view: none).
    const least = perspective ? (MIN_PIXELS / height) * perspective * distance : 0;
    card.scale.setScalar(Math.max(size, least));
    fold(card, card.scale.x, faceOf(mesh.matrixWorld, half), eye);
    card.material.color.setRGB(colour.r, colour.g, colour.b).multiply(hue).multiplyScalar(material.emissiveIntensity ?? 1);
    // A light glows as its part shows: a fade's opacity on its material dims its card too.
    card.material.opacity = Math.min(1, lit) * Math.min(1, material.opacity ?? 1);
    card.updateMatrixWorld();  // the scene's matrices were updated before this hook
  }
}

onBeforeDraw(place);
