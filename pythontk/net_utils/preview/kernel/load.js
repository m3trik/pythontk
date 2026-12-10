// A deliverable's load: fetched, parsed, and put through the per-model passes
// in their one order -- the fades wired, the lighting read and spent, the
// lightmaps bound, the clips set up, the model measured, stood and framed --
// before the scripts are told it is in.
//
// A deliverable is one file or several PARTS (parts.js): each part is
// fetched and parsed, and the passes that belong to a file -- its fades, its
// lightmaps -- run on each; the parts hang under one root, which is the model
// every later pass measures, lights, animates and frames.

import * as THREE from 'three';
import { setupAnimation, wirePointerTracks } from './animation.js';
import { emit } from './api.js';
import { closeDialog } from './dialog.js';
import { environmentLoaded } from './environment.js';
import { formatBytes } from './format.js';
import { clearIndicators, setupIndicators } from './indicators.js';
import {
  applyLighting, applyLightmaps, bindLightmaps, copyReaders, resetLightmaps,
} from './lightmaps.js';
import { bindLods } from './lods.js';
import { syncLookdev } from './lookdev.js';
import { refreshMenus } from './menus.js';
import { current, disposeModel, layout, loader, measureBounds, setModel } from './model.js';
import { composite, setParts } from './parts.js';
import { disposeProbe, loadProbe, releaseProbe, useProbe } from './probe.js';
import { recordsOf, rootIssues, staleBlocks } from './extras.js';
import { RECORDS } from './records.js';
import { readRenderingPolicy, renderingOf, scene } from './scene.js';
import { setupSounds } from './sounds.js';
import { glbJsonBytes, measureModel, setSpecs, showSpecs } from './specs.js';
import { findStart, homeView } from './start.js';
import { setStatus } from './status.js';
import { surfaces } from './surfaces.js';

// Loads can outlive the poll interval — a multi-megabyte GLB takes seconds to
// fetch and parse — and setInterval keeps polling meanwhile, so two loads can
// be in flight at once after a quick pair of pushes. Completion order is not
// publish order: without this token the OLDER load can finish last, replace
// the newer model, and label itself live. Each load claims the token at entry;
// a completion that no longer holds it discards its result and stays silent.
let loadGeneration = 0;

// One part's bytes, named for what failed when it does: "load failed: HTTP
// 404" says nothing about which of four files it was.
async function fetchPart(source, many) {
  const response = await fetch(source.url);
  if (!response.ok) {
    const reason = `HTTP ${response.status} ${response.statusText}`.trim();
    throw new Error(many ? `${source.name}: ${reason}` : reason);
  }
  return response.arrayBuffer();
}

/**
 * Load *sources* -- `[{name, url}]`, the published parts in order (a bare url
 * is one part) -- as version *version*. Resolves true once it is on screen,
 * false when it failed (the status line says why), and null when a newer
 * load superseded it.
 */
export async function load(sources, version) {
  const generation = ++loadGeneration;
  const wanted = typeof sources === 'string' ? [{ name: sources, url: sources }] : sources;
  const many = wanted.length > 1;
  const loaded = [];
  // Fetched and parsed as two steps rather than one `loadAsync`, so each is
  // timed on its own and the file's size is known: "the preview is slow to
  // appear" is a download on a share link and a parse on a big GLB, and the
  // two want different fixes. The parts download together and parse one
  // after another, so each phase is the time the whole set took in it.
  const loadTiming = { bytes: 0, jsonBytes: 0 };
  try {
    const fetching = performance.now();
    const buffers = await Promise.all(wanted.map((source) => fetchPart(source, many)));
    const parsing = performance.now();
    loadTiming.fetchMs = parsing - fetching;
    for (const [index, buffer] of buffers.entries()) {
      const source = wanted[index];
      loadTiming.bytes += buffer.byteLength;
      loadTiming.jsonBytes += glbJsonBytes(buffer);
      let gltf;
      try {
        gltf = await loader.parseAsync(buffer, THREE.LoaderUtils.extractUrlBase(source.url));
      } catch (error) {
        throw many ? new Error(`${source.name}: ${error.message || error}`) : error;
      }
      loaded.push({ name: source.name, url: source.url, gltf });
    }
    loadTiming.parseMs = performance.now() - parsing;
  } catch (error) {
    for (const part of loaded) disposeModel(part.gltf.scene);
    if (generation !== loadGeneration) return null; // superseded — newer load owns the status line
    setStatus(`load failed: ${error.message || error}`, 'error');
    return false;
  }
  const settingUp = performance.now();
  // The LOD groups the file states in MSFT_lod (lods.js), built before every
  // pass that binds by node: the lower levels join the scene inside each
  // group's THREE.LOD, so the lightmaps, the tracks and the parts see them.
  for (const part of loaded) await bindLods(part.gltf);
  // The bake's reflection probe (probe.js) -- the first part's that carries
  // one -- decoded off that file's own buffer BEFORE the check below: it
  // awaits, and a load superseded meanwhile must put neither its model nor
  // its probe up.
  const probeIssues = [];
  let probe = null;
  for (const part of loaded) {
    probe = await loadProbe(part.gltf, probeIssues);
    if (probe) break;
  }
  // The bake's lightmaps, bound onto the parsed scene -- each map decoded off
  // its file's buffer -- before the check below for the same reason, and
  // before the render effects' tracks: an object that lights unlike another
  // wearing its material takes a copy of it here, which its fade or glow must
  // drive (the tracks bind the file's material through the loader's
  // association, which the copy carries).
  const lightmapIssues = [];
  const bake = await bindLightmaps(loaded.map((part) => part.gltf), lightmapIssues);
  if (generation !== loadGeneration) {
    if (probe) disposeProbe(probe);
    // Parsed but never shown; free them rather than leak them.
    for (const part of loaded) disposeModel(part.gltf.scene);
    return null;
  }
  // A prompt is ALWAYS about the deliverable on screen — what to record, what
  // to write into it — so a push that replaces the model invalidates whatever
  // it was asking. Dismissed rather than left standing with a stale summary
  // over a different scene; it resolves as a cancel, which is the safe answer
  // to a question whose subject has gone. (A recording already RUNNING is
  // dropped by the same event, in `playblast.js`.)
  closeDialog(false);
  // One part is its own root, exactly as a single file always loaded; several
  // hang under one, each at its authored place.
  let root = loaded[0].gltf.scene;
  if (many) {
    root = new THREE.Group();
    root.name = 'parts';
    for (const part of loaded) root.add(part.gltf.scene);
  }
  setModel(root);
  // The old model's glow cards go with it: the passes below await, and a
  // card left on a disposed light shows meanwhile (and stays if one throws).
  clearIndicators();
  setParts(loaded, root);

  // A lightmapped material already contains its DIFFUSE lighting, so the viewer's own
  // light is what has to give way: a second rig on top of a bake leaves the baked shadows
  // in place while everything around them lifts, which reads as a washed out model rather
  // than as double lighting and is easy to misdiagnose as a bad bake. Only for the BAKED
  // materials though — see applyLighting and patchBakedShader.
  //
  // Reset before applying, not after: these describe the model now on screen, and a load
  // that failed or was superseded above must not leave the previous model's materials
  // being driven by the toggle.
  resetLightmaps();
  // What this load finds wrong with the deliverable, gathered as the passes run
  // (see measureModel). Local, not module state: a newer load can start while
  // this one awaits, and must not clear what this one found.
  const issues = [];
  for (const part of loaded) {
    issues.push(...rootIssues(part.gltf.parser?.json));
    issues.push(...staleBlocks(recordsOf(part.gltf.parser?.json), RECORDS));
  }
  // Before setupAnimation: the mixer binds a clip's tracks when its action is
  // created, so tracks added afterwards would never be played.
  const animated = { tracks: 0, materials: 0 };
  for (const part of loaded) {
    const wired = await wirePointerTracks(part.gltf);
    animated.tracks += wired.tracks;
    animated.materials += wired.materials;
  }
  // Read before applying: the deliverable's own policy is what applyLighting
  // then spends, so a load that read nothing must fall back BEFORE the lights
  // are set rather than after. The first part that publishes one.
  const recipe = loaded.find((part) => renderingOf(part.gltf));
  readRenderingPolicy((recipe || loaded[0]).gltf);
  issues.push(...lightmapIssues);
  const lightmapped = applyLightmaps(bake);
  // After the lightmaps: the probe's lookup chains onto the baked shader edit,
  // and each highlight copy goes on the materials its record's nodes wear.
  issues.push(...probeIssues);
  if (probe) {
    for (const copy of probe.copies) copy.readers = copyReaders(probe.gltf, copy.index);
    useProbe(probe, root);
  } else releaseProbe();
  applyLighting();
  syncLookdev();
  // The whole set as one deliverable, for the passes that read it whole: the
  // clips of every part in one picker, the model measured across the parts.
  const whole = composite(loaded, root);
  const clipCount = setupAnimation(whole.gltf, whole.shots);
  setupSounds(loaded, issues);
  // Each part's indicator lights, by its own record (indicators.js).
  setupIndicators(loaded, scene, issues);
  // Its start found among the passes (start.js), so a start name nothing
  // tells apart is said with the rest of what the load found.
  findStart(issues);

  measureBounds();

  // What the model is and how much of it is lit by its bake, in objects --
  // invisible from the render, where a mostly-baked room and a fully-baked one
  // look alike until the difference is blamed on the baker. See measureModel
  // for the units, and why the count is no longer a fraction of materials.
  loadTiming.setupMs = performance.now() - settingUp;
  const specs = measureModel(
    whole.gltf, { ...loadTiming, clips: clipCount, animated, primary: loaded[0].gltf }, issues);
  const materialCount = specs.materials.instances;
  setSpecs(specs);
  showSpecs(specs);
  // The Environment menu's switch and window rows, and the probe helpers,
  // for this model.
  environmentLoaded();
  // Laid out, its start found (above), its surfaces read and the view opened
  // BEFORE the event: a 'load' subscriber is told the model is in, and asking
  // `viewer.headset.start` then answered from the model it replaced -- nothing
  // on the first push, the disposed model's node on the next -- or from this
  // one before it stood on the floor.
  layout();
  surfaces.setRoot(current);
  homeView();
  // What applies changed with the model: a clip to caption, a probe to
  // switch, a part to hide.
  refreshMenus();
  emit('load', {
    model: current,
    // The PRIMARY part's: what a script reading the deliverable's extras by
    // node index binds against. `parts` names every part, each with its own.
    gltf: loaded[0].gltf,
    parts: loaded.map((part) => ({ name: part.name, model: part.gltf.scene, gltf: part.gltf })),
    lightmapped,
    materialCount,
    clips: clipCount,
    specs,
  });
  const files = many ? `${loaded.length} files · ` : '';
  setStatus(
    `v${version} · ${files}${formatBytes(loadTiming.bytes)} · updated ${new Date().toLocaleTimeString()}`,
    'live',
  );
  return true;
}
