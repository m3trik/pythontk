// The deliverable's reflection probe: the room its bake lit, captured by the
// bake as an HDR from one point -- the `lightmaps` record's `probe`, its file
// riding the GLB as the bufferView of its name (records.js GLB_MEDIA) -- what
// a lightmap cannot hold.
//
// A lightmap is diffuse irradiance with no direction in it, so a baked METAL,
// which has no diffuse, showed only what the page's studio environment gave
// it, and every unbaked object took that studio whole. Measured on a
// production soldering table against Arnold's render of the same room
// (2026-10-03): its metal button housing at 0.12 of Arnold's luminance, its
// pedestal 0.60, its trays 0.4, while the unbaked magnifier ran up to 2.8x
// too bright. With the probe as the environment, the reflections on every
// baked surface and all the light on every unbaked one are the room's own:
// through the bake, its GLB and this page, the housing 0.62, the pedestal
// 0.78, the trays 0.89-1.07, the magnifier's parts 0.65-1.45x, the room's own
// walls and floor within 3%. What remains on metal is three.js' metal model
// against Arnold's, not the lighting (the same probe lighting both gave
// 0.8-0.9). The light-grey metal buttons read near-white in both: Arnold
// renders them so in this room too.
//
// Three details decide whether it looks right:
//
//   * Units. A lightmap holds a white card's radiance (irradiance / pi), drawn
//     as stored (texel x albedo, lightmaps.js LIGHTMAP_AS_STORED); the probe
//     holds the room's radiance, so it plays as captured, at
//     `policy.probeIntensity` (1, DEFAULT_PROBE_INTENSITY): the bake, its
//     reflections and every unbaked object in one unit, as an engine's
//     lightmap path and the baking renderer draw them.
//   * Frame. The probe was captured in the deliverable's own axes, and the page
//     re-centres the model (layout) and may spin it (the turntable), so every
//     lookup is made in MODEL space through a world-to-model matrix synced each
//     frame, never along a world direction.
//   * Box projection. One probe stands for a whole room: a reflection ray is
//     followed to where it leaves the probe's box -- the baked room's bounds --
//     and the probe is read toward THAT point from where it was captured, so a
//     wall reflects where it stands rather than as if infinitely far. A probe
//     with no box (an open scene) is read as distant. Diffuse irradiance is
//     read along the normal unprojected, as runtimes do.
//
// And the bake's lights, as highlights. The probe the file carries has them
// drawn in as its capture point sees them, so every surface reflects them. A
// light on the probe's box reflects where it hangs; one hanging inside the
// room (over a bench) is read as if it hung on the wall behind it, so the probe
// ships COMPLETE COPIES of itself for groups of receivers, each with the
// lights drawn where box projection shows them true for that group
// (pythontk's _Highlights, `probe.highlights`), each listing the nodes that
// read it. A copy is prefiltered like the probe, and the materials its nodes
// wear read it as their own envMap -- one lookup, as every other material
// reads the probe, so the highlights cost no shader work. The room's shell
// reads the probe.

import * as THREE from 'three';
import { mediaOf, unfound } from './extras.js';
import { materialsOf } from './model.js';
import { GLB_MEDIA, LIGHTMAPS } from './records.js';
import { onBeforeDraw, policy, prefilter, readExtras, renderer } from './scene.js';

// Both edits land in three.js 0.169's `envmap_physical_pars_fragment` chunk, on
// the two lines that turn a view-space direction into the world direction the
// environment is read along. Checked at boot against the chunk this three.js
// ships: a line it no longer carries makes the edit a silent no-op -- the room
// reflected along world axes from the probe's point, wrong wherever the model
// stands anywhere but where it was captured -- so a miss is an ERROR.
const IRRADIANCE_GLSL = 'vec3 worldNormal = inverseTransformDirection( normal, viewMatrix );';
const RADIANCE_GLSL = 'reflectVec = inverseTransformDirection( reflectVec, viewMatrix );';
for (const line of [IRRADIANCE_GLSL, RADIANCE_GLSL]) {
  if (!THREE.ShaderChunk.envmap_physical_pars_fragment.includes(line)) {
    console.error('three.js changed envmap_physical_pars_fragment: the probe lookup edit no longer applies');
  }
}

// ONE set, shared by every patched program: a load sets the probe's point and
// box, and the frame sync below keeps the matrix current, with no recompile.
const uniforms = {
  probeWorldToModel: { value: new THREE.Matrix4() },
  probePosition: { value: new THREE.Vector3() },
  probeBoxMin: { value: new THREE.Vector3() },
  probeBoxMax: { value: new THREE.Vector3() },
  probeBoxed: { value: 0 },
};

const LOOKUP_GLSL = [
  'uniform mat4 probeWorldToModel;',
  'uniform vec3 probePosition;',
  'uniform vec3 probeBoxMin;',
  'uniform vec3 probeBoxMax;',
  'uniform float probeBoxed;',
  'varying vec3 vProbeWorld;',
  // A world direction as the probe reads it: into the model's axes and, for a
  // reflection in a boxed probe, from where the ray leaves the box as seen from
  // the capture point. A point outside the box (nothing to project onto) keeps
  // the plain direction.
  'vec3 probeLookup( vec3 worldDir, bool reflection ) {',
  '  vec3 d = normalize( mat3( probeWorldToModel ) * worldDir );',
  '  if ( reflection && probeBoxed > 0.5 ) {',
  '    vec3 p = ( probeWorldToModel * vec4( vProbeWorld, 1.0 ) ).xyz;',
  '    vec3 t = max( ( probeBoxMax - p ) / d, ( probeBoxMin - p ) / d );',
  '    float hit = min( min( t.x, t.y ), t.z );',
  '    if ( hit > 0.0 ) d = normalize( p + d * hit - probePosition );',
  '  }',
  '  return d;',
  '}',
].join('\n');

const WORLD_POSITION_GLSL = [
  '#include <worldpos_vertex>',
  '{',
  '  vec4 probeWorld = vec4( transformed, 1.0 );',
  '  #ifdef USE_BATCHING',
  '    probeWorld = batchingMatrix * probeWorld;',
  '  #endif',
  '  #ifdef USE_INSTANCING',
  '    probeWorld = instanceMatrix * probeWorld;',
  '  #endif',
  '  vProbeWorld = ( modelMatrix * probeWorld ).xyz;',
  '}',
].join('\n');

// The probe's model root, its prefiltered environment and what the file says
// of it, while one is loaded; null between loads and for a deliverable
// without one. `on` is this view's switch (the Environment menu): off, the
// studio lights the model and its materials are back on their own programs,
// exactly as a deliverable without a probe draws -- so a frame timed either
// way is the probe's cost, and nothing else's.
let root = null;
let target = null;
let facts = null;
let boxed = false;
let on = true;
const patched = new Set();
// The highlight copies while a probe is loaded: material -> its copy's
// prefiltered target, and the targets themselves. `copied` holds each
// material's own envMap and level from before its copy went on.
let copyOf = new Map();
let copyTargets = [];
const copied = new Map();
// material -> its own onBeforeCompile and cache key from before the probe's
// edit (undefined: none, the prototype's), what unpatchProbeShader restores.
// Not on the material's userData, which three.js clones and serializes.
const restores = new WeakMap();

// The probe's environment texture while it is up, or null -- what
// applyLighting reads to choose between it and the studio.
export function probeEnvironment() {
  return target && on ? target.texture : null;
}

// The probe's prefiltered target while one is loaded, on or off -- what the
// page holds in GPU memory for it (`viewer.environment.maps`).
export function probeTarget() {
  return target;
}

// The highlight copies' prefiltered targets while a probe is loaded, on or
// off -- GPU memory beside the probe's own (`viewer.environment.maps`).
export function probeCopies() {
  return copyTargets;
}

// What the loaded probe is, or null: `{on, width, height, bytes, bufferView,
// position, box, copies, decodeMs, prefilterMs}` -- `position` and `box`
// (`{min, max}`, null when it is read as distant) in meters, as the record
// states them, `copies` how many highlight copies it carries.
export function probeState() {
  return facts ? { on, ...facts } : null;
}

// Every frame, before the draw: the model's world matrix inverted, after the
// scene graph updated it -- layout moves the model, the turntable spins it.
onBeforeDraw(() => {
  if (root && on) uniforms.probeWorldToModel.value.copy(root.matrixWorld).invert();
});

function patchProbeShader(material) {
  const own = (key) => (Object.prototype.hasOwnProperty.call(material, key) ? material[key] : undefined);
  restores.set(material, {
    onBeforeCompile: own('onBeforeCompile'),
    customProgramCacheKey: own('customProgramCacheKey'),
  });
  const previous = material.onBeforeCompile;
  const previousKey = material.customProgramCacheKey.bind(material);
  material.onBeforeCompile = (shader, renderer) => {
    if (previous) previous.call(material, shader, renderer);
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vProbeWorld;')
      .replace('#include <worldpos_vertex>', WORLD_POSITION_GLSL);
    if (!shader.fragmentShader.includes('#include <envmap_physical_pars_fragment>')) {
      console.error('three.js changed its fragment shader: the probe lookup edit no longer applies');
    }
    const chunk = THREE.ShaderChunk.envmap_physical_pars_fragment
      .replace(IRRADIANCE_GLSL, `${IRRADIANCE_GLSL}\nworldNormal = probeLookup( worldNormal, false );`)
      .replace(RADIANCE_GLSL, `${RADIANCE_GLSL}\nreflectVec = probeLookup( reflectVec, true );`);
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <envmap_physical_pars_fragment>', `${LOOKUP_GLSL}\n${chunk}`);
  };
  // A distinct program from the same material unpatched, or the renderer
  // would hand one of them the other's shader.
  material.customProgramCacheKey = () => `${previousKey()}|probe`;
  material.needsUpdate = true;
}

// *material* back on the program it had before the probe's edit.
function unpatchProbeShader(material) {
  const restore = restores.get(material);
  if (!restore) return;
  for (const [key, value] of Object.entries(restore)) {
    if (value === undefined) delete material[key];
    else material[key] = value;
  }
  restores.delete(material);
  material.needsUpdate = true;
}

// The probe as the switch leaves it: its point and box in the shared
// uniforms and every standard material of the model patched to read it, or
// none of that.
function applySwitch() {
  for (const material of patched) {
    if (on) {
      if (!restores.has(material)) patchProbeShader(material);
    } else {
      unpatchProbeShader(material);
    }
  }
  syncProbeCopies();
  uniforms.probeBoxed.value = on && boxed ? 1 : 0;
  if (on && root) {
    root.updateMatrixWorld(true);
    uniforms.probeWorldToModel.value.copy(root.matrixWorld).invert();
  }
}

// Each material a highlight copy names reads it as its own envMap while the
// probe is up -- at the probe's level, as scene.environment plays the probe
// (re-applied with the lighting policy: applyLighting) -- and its own envMap
// again otherwise.
export function syncProbeCopies() {
  for (const material of patched) {
    const copy = on ? copyOf.get(material) : null;
    if (copy) {
      if (!copied.has(material)) {
        copied.set(material, { envMap: material.envMap, envMapIntensity: material.envMapIntensity });
      }
      if (material.envMap !== copy.texture) {
        material.envMap = copy.texture;
        material.needsUpdate = true;
      }
      material.envMapIntensity = policy.probeIntensity;
    } else if (copied.has(material)) {
      const own = copied.get(material);
      material.envMap = own.envMap;
      material.envMapIntensity = own.envMapIntensity;
      copied.delete(material);
      material.needsUpdate = true;
    }
  }
}

// Turn the loaded probe on or off for this view (see `on` above); returns the
// state it ended in -- off when nothing is loaded. The caller re-applies the
// lighting (applyLighting), which puts the probe or the studio up.
export function setProbeOn(state) {
  const next = Boolean(state) && Boolean(target);
  if (next !== on) {
    on = next;
    applySwitch();
  }
  return on;
}

// The model on screen is going: its probe goes with it, and the studio comes
// back on the next applyLighting. The next probe starts on: each load shows
// the deliverable as it ships.
export function releaseProbe() {
  on = false;
  syncProbeCopies();
  for (const material of patched) unpatchProbeShader(material);
  patched.clear();
  if (target) target.dispose();
  for (const copy of copyTargets) copy.dispose();
  copyTargets = [];
  copyOf = new Map();
  target = null;
  root = null;
  facts = null;
  boxed = false;
  on = true;
  uniforms.probeBoxed.value = 0;
}

// Load the deliverable's probe, if it carries one, as the environment for the
// model (`gltf.scene`). Resolves to the loaded probe or null; `issues` collects
// why one the file names did not load (see measureModel). Async -- the
// image's bytes come out of the file's own buffer -- so the caller must
// recheck that its load is still the current one before the probe goes up
// (see load.js). The decode and the prefilter are timed apart: the first is
// the CPU's, the second the GPU's, and a headset pays both inside the load.
// Each copy comes back with its place in the record's `highlights` (`index`):
// the caller names the materials that read it (`readers`, lightmaps.js).
export async function loadProbe(gltf, issues = []) {
  /** @type {import('./records.js').LightmapRecord} */
  const record = readExtras(gltf, LIGHTMAPS);
  const entry = record?.probe;
  const json = gltf.parser?.json;
  if (!entry?.map) return null;
  // A map the record names and the file does not carry is a delivery to
  // export again, said once (extras.js unfound); one several views hold is
  // there, held by none, and said as such by the lightmaps' bind
  // (lightmaps.js bindFile), never as missing.
  const tie = {};
  const media = mediaOf(json, entry.map, tie);
  if (!media) {
    if (!tie.tie) issues.push(unfound(LIGHTMAPS, entry.map));
    return null;
  }
  // The record's lengths are meters in the frame, the GLB's own space.
  const point = (p) => (Array.isArray(p) && p.length === 3 ? p.map(Number) : null);
  const position = point(entry.position);
  const box = entry.box ? { min: point(entry.box.min), max: point(entry.box.max) } : null;
  const placed = (p) => Boolean(p) && p.every((c) => isFinite(c));
  if (!placed(position) || (box && !(placed(box.min) && placed(box.max)))) {
    issues.push({ level: 'warning', text: 'reflection probe not loaded: the file places it nowhere' });
    return null;
  }
  const listed = Array.isArray(entry.highlights) ? entry.highlights : [];
  /** @type {{index: number, media: any}[]} */
  const layers = [];
  listed.forEach((copy, index) => {
    const held = {};
    const found = mediaOf(json, copy?.map, held);
    if (found) layers.push({ index, media: found });
    else if (copy?.map && !held.tie) issues.push(unfound(LIGHTMAPS, copy.map));
  });
  // A probe with highlight copies is decoded at full float, as its copies are.
  const type = layers.length ? THREE.FloatType : THREE.HalfFloatType;
  const decoding = performance.now();
  let parsed;
  try {
    const bytes = await gltf.parser.getDependency('bufferView', media.view);
    parsed = await decodeProbe(bytes, media.mimeType, type);
  } catch (error) {
    issues.push({ level: 'warning', text: `reflection probe not loaded: ${error.message || error}` });
    return null;
  }
  const decoded = [];
  for (const layer of layers) {
    try {
      const bytes = await gltf.parser.getDependency('bufferView', layer.media.view);
      decoded.push({ index: layer.index, image: await decodeProbe(bytes, layer.media.mimeType, THREE.FloatType) });
    } catch (error) {
      issues.push({ level: 'warning', text: `probe highlight copy not loaded: ${error.message || error}` });
    }
  }
  const prefiltering = performance.now();
  const prefiltered = prefilterEquirect(parsed.data, parsed.width, parsed.height, parsed.type);
  // Each copy's `readers` (the materials its nodes wear) is filled in by the
  // load once the lightmaps are bound (load.js, relight.js).
  /** @type {{prefiltered: any, index: number, readers?: any}[]} */
  const copies = [];
  for (const { index, image } of decoded) {
    if (image.width < MIN_COPY_WIDTH) {
      issues.push({
        level: 'warning',
        text: `probe highlight copy skipped: ${image.width} x ${image.height} is too narrow to prefilter (at least ${MIN_COPY_WIDTH} wide)`,
      });
      continue;
    }
    copies.push({ prefiltered: prefilterEquirect(image.data, image.width, image.height, THREE.FloatType), index });
  }
  const done = performance.now();
  return {
    prefiltered,
    copies,
    gltf,
    position,
    box,
    width: parsed.width,
    height: parsed.height,
    bytes: json.bufferViews?.[media.view]?.byteLength ?? 0,
    bufferView: media.view,
    decodeMs: prefiltering - decoding,
    prefilterMs: done - prefiltering,
  };
}

// A probe's or a copy's bytes as an equirect's pixels, RGBA, rows top-down,
// decoded by what its view states (records.js GLB_MEDIA): OpenEXR, or the
// Radiance of a file written before the probe rode as OpenEXR. EXRLoader hands
// its rows bottom-up (its own textures are not flipped) where RGBELoader hands
// them top-down, so an OpenEXR's rows are turned here and both read alike.
// Each decoder is fetched by the first probe that states its format: a page
// whose file carries no probe pays for neither.
async function decodeProbe(bytes, mimeType, type) {
  if (mimeType === GLB_MEDIA.radiance) {
    const { RGBELoader } = await import('three/addons/loaders/RGBELoader.js');
    return new RGBELoader().setDataType(type).parse(bytes);
  }
  if (mimeType !== GLB_MEDIA.exr) {
    throw new Error(`its view states ${mimeType}, not ${GLB_MEDIA.exr}`);
  }
  const { EXRLoader } = await import('three/addons/loaders/EXRLoader.js');
  const image = new EXRLoader().setDataType(type).parse(bytes);
  if (image.format !== THREE.RGBAFormat) throw new Error('its OpenEXR holds no RGB channels');
  const row = image.width * 4;
  const { data } = image;
  const held = data.slice(0, row);
  for (let top = 0, bottom = image.height - 1; top < bottom; top += 1, bottom -= 1) {
    held.set(data.subarray(top * row, (top + 1) * row));
    data.copyWithin(top * row, bottom * row, (bottom + 1) * row);
    data.set(held, bottom * row);
  }
  return image;
}

// An equirect's pixels (rows top-down, RGBA) prefiltered as the environment.
// 32-bit floats go up as half floats where the GPU cannot filter them
// (OES_texture_float_linear, absent on many phone GPUs): sampled linearly
// there, a float texture reads black, and the room and every highlight copy
// reflected nothing. The prefilter renders into half floats either way.
export function prefilterEquirect(data, width, height, type) {
  if (type === THREE.FloatType && !renderer.extensions.has('OES_texture_float_linear')) {
    const half = new Uint16Array(data.length);
    for (let i = 0; i < data.length; i++) half[i] = THREE.DataUtils.toHalfFloat(data[i]);
    data = half;
    type = THREE.HalfFloatType;
  }
  const equirect = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, type);
  equirect.mapping = THREE.EquirectangularReflectionMapping;
  equirect.colorSpace = THREE.LinearSRGBColorSpace;
  equirect.minFilter = THREE.LinearFilter;
  equirect.magFilter = THREE.LinearFilter;
  equirect.generateMipmaps = false;
  // The rows run top-down (decodeProbe); three.js' equirect reads its first
  // row as the nadir, as RGBELoader's own textures are flipped for.
  equirect.flipY = true;
  equirect.needsUpdate = true;
  const prefiltered = prefilter((pmrem) => pmrem.fromEquirectangular(equirect));
  equirect.dispose();
  return prefiltered;
}

// The narrowest equirect three.js' PMREM prefilters: 64 texels is a 16-texel
// cube face, its smallest level. A narrower one came back as no map at all, so
// the copy's materials reflected the probe as captured and nothing said so.
const MIN_COPY_WIDTH = 64;

// A highlight copy's pixels: the probe (float RGBA, box-filtered down to the
// layer's size by a whole factor) plus the layer; null when the sizes do not
// divide or the layer is too narrow to prefilter (MIN_COPY_WIDTH).
export function addProbe(probe, layer) {
  const f = probe.width / layer.width;
  if (layer.width < MIN_COPY_WIDTH) return null;
  if (!Number.isInteger(f) || f < 1 || probe.height !== layer.height * f) return null;
  const out = new Float32Array(layer.width * layer.height * 4);
  const n = f * f;
  for (let y = 0; y < layer.height; y++) {
    for (let x = 0; x < layer.width; x++) {
      const o = (y * layer.width + x) * 4;
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let dy = 0; dy < f; dy++) {
          const row = (y * f + dy) * probe.width;
          for (let dx = 0; dx < f; dx++) sum += probe.data[(row + x * f + dx) * 4 + c];
        }
        out[o + c] = sum / n + layer.data[o + c];
      }
      out[o + 3] = 1;
    }
  }
  return out;
}

// A loaded probe and its copies, freed without going up (a superseded load).
export function disposeProbe(probe) {
  probe.prefiltered.dispose();
  for (const copy of probe.copies || []) copy.prefiltered.dispose();
}

// Put a loaded probe (loadProbe) up for the model `root`: its point and box
// into the shared uniforms, and every standard material of the model patched
// to read it. Each copy goes on its `readers` (materials), and on the model's
// materials of the names it lists (`materials`: a relight's layer).
export function useProbe(probe, model) {
  releaseProbe();
  const { prefiltered, copies = [], gltf: _file, ...rest } = probe;
  target = prefiltered;
  root = model;
  facts = { ...rest, copies: copies.length };
  copyTargets = copies.map((copy) => copy.prefiltered);
  copyOf = new Map();
  for (const copy of copies) {
    for (const material of copy.readers || []) copyOf.set(material, copy.prefiltered);
    if (!copy.materials?.length) continue;
    const named = new Set(copy.materials);
    model.traverse((node) => {
      for (const material of materialsOf(node)) {
        if (named.has(material.name)) copyOf.set(material, copy.prefiltered);
      }
    });
  }
  const [x, y, z] = probe.position;
  uniforms.probePosition.value.set(x, y, z);
  boxed = Boolean(probe.box);
  if (boxed) {
    uniforms.probeBoxMin.value.fromArray(probe.box.min);
    uniforms.probeBoxMax.value.fromArray(probe.box.max);
  }
  model.traverse((node) => {
    for (const material of materialsOf(node)) {
      if (material.isMeshStandardMaterial) patched.add(material);
    }
  });
  applySwitch();
  return patched.size;
}
