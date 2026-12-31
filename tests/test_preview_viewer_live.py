# !/usr/bin/python
# coding=utf-8
"""Run the WebXR viewer page and assert what it DOES, not how it is spelled.

Every other assertion about ``preview/viewer.html`` is
``assertIn("<a literal line of JS>", page)``, which pins the spelling rather
than the behavior: reflowing a line fails with no defect, while an inversion
that keeps the same tokens passes green. That is not hypothetical -- the key
light was gated on the wrong condition for part of 2026-08-12 and shipped past
a suite that pinned the inverted line verbatim.

The blocker was always "there is no JS runtime in this workspace". There is one
now: headless Edge, driven through Playwright, running the real page with real
three.js over a real ``PreviewServer``. So these tests load a GLB and ask the
page what it ended up with.

Skipped, never failed, when the runtime is absent -- Playwright is a test-only
tool and the default story stays pure Python:

    python -m pip install playwright     # drives the INSTALLED Edge; no download

This covers the animation transport, the load path, and the lighting policy
-- the last on the pixels the page draws as well as on its materials, because
the policy's baked-material half is a shader edit, and a shader edit that
matches nothing fails silently to every property check.
"""

import json
import math
import os
import pathlib
import struct
import subprocess
import sys
import threading
import types
import unittest
import unittest.mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk  # noqa: E402
from conftest import browser_runtime_available, live_browser, point_gltf, serve_cdn_from_cache  # noqa: E402

#: A 1x1 white PNG, a texture the page's loader decodes.
_PNG_PIXEL = (
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4"
    "nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)

#: An ES module that reports what the page ended up with, through the viewer's
#: own documented script seam -- so what is measured is what a real push shows,
#: rather than a probe reaching into internals the page is free to change.
PROBE_JS = """
export default function probe(viewer) {
  const report = { ready: false, errors: [] };
  window.__probe = report;
  window.__api = viewer;
  // The centre of the fixture's one face, in world space.
  const faceCentre = () => {
    const { THREE } = viewer;
    let mesh = null;
    viewer.model.traverse((n) => { if (!mesh && n.isMesh) mesh = n; });
    const position = mesh.geometry.attributes.position;
    const centroid = new THREE.Vector3();
    for (let i = 0; i < position.count; i += 1) {
      centroid.add(new THREE.Vector3().fromBufferAttribute(position, i));
    }
    centroid.divideScalar(position.count);
    mesh.updateWorldMatrix(true, false);
    return centroid.applyMatrix4(mesh.matrixWorld);
  };
  // Display luminance (0-255) at the centre of the fixture's one face, read
  // back off the page's own canvas after a render -- so what is measured is
  // the picture, tone mapping and all, rather than a material property.
  window.__sample = () => {
    const { renderer, scene, camera } = viewer;
    const ndc = faceCentre().project(camera);
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const x = Math.round((ndc.x + 1) / 2 * gl.drawingBufferWidth);
    const y = Math.round((ndc.y + 1) / 2 * gl.drawingBufferHeight);
    const pixels = new Uint8Array(4 * 9);
    gl.readPixels(x - 1, y - 1, 3, 3, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    let sum = 0;
    for (let i = 0; i < 9; i += 1) {
      sum += 0.2126 * pixels[4 * i] + 0.7152 * pixels[4 * i + 1] + 0.0722 * pixels[4 * i + 2];
    }
    return sum / 9;
  };
  // The same read in colour: [r, g, b] display levels (0-255), for a test
  // whose question is WHAT a surface reflects rather than how much.
  window.__sampleRGB = () => {
    const { renderer, scene, camera } = viewer;
    const ndc = faceCentre().project(camera);
    renderer.render(scene, camera);
    const gl = renderer.getContext();
    const x = Math.round((ndc.x + 1) / 2 * gl.drawingBufferWidth);
    const y = Math.round((ndc.y + 1) / 2 * gl.drawingBufferHeight);
    const pixels = new Uint8Array(4 * 9);
    gl.readPixels(x - 1, y - 1, 3, 3, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    const rgb = [0, 0, 0];
    for (let i = 0; i < 9; i += 1) {
      for (let c = 0; c < 3; c += 1) rgb[c] += pixels[4 * i + c] / 9;
    }
    return rgb;
  };
  // The same face turned to point along `normal` (world) with its +U along
  // `tangent`, then read head-on. The key light stays where the page put it,
  // so this is how a surface facing that way renders under it. The turn rides
  // the pivot, the group every viewer script is handed to spin.
  window.__sampleFacing = (normal, tangent, rgb = false) => {
    const { THREE, camera, pivot } = viewer;
    const n = new THREE.Vector3(...normal).normalize();
    const t = new THREE.Vector3(...tangent).normalize();
    const b = new THREE.Vector3().crossVectors(n, t);
    pivot.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(t, b, n));
    // Clear of the page's floor grid: a turn can leave the face lying in the
    // grid's plane, where the two z-fight, or crossing it edge-on, where a grid
    // line runs through the sample.
    pivot.position.y += 10 - faceCentre().y;
    const centre = faceCentre();
    camera.position.copy(centre).addScaledVector(n, 1);
    camera.up.set(0, 1, 0);
    if (Math.abs(n.y) > 0.99) camera.up.set(0, 0, 1);
    camera.lookAt(centre);
    camera.updateMatrixWorld();
    return rgb ? window.__sampleRGB() : window.__sample();
  };
  viewer.on('load', (detail) => {
    try {
      const select = document.getElementById('clipSelect');
      report.openedOn = select
        ? (select.options[select.selectedIndex] || {}).textContent
        : null;
      report.labels = select ? [...select.options].map((o) => o.textContent) : [];
      report.clipCount = detail.clips;
      report.meshes = 0;
      detail.model.traverse((n) => { if (n.isMesh) report.meshes += 1; });
      // What the HUD SAYS, line by line, and the page's own measurement: the
      // wording is the contract here, since the numbers were once right and
      // the sentence still misled.
      report.specs = detail.specs;
      report.statLines = [...document.getElementById('stats').children].map((n) => n.textContent);
      const issues = document.getElementById('issues');
      report.issueLine = issues.hidden ? null : issues.textContent;
      report.playedNamed = viewer.playClip(report.namedTarget || 'MOVES');
      report.playedMissing = viewer.playClip('__nope__');
      report.hasMixer = !!viewer.mixer;

      // The lighting policy, read off the LIVE objects rather than off the
      // page text. Every one of these is a one-line mistake away from a
      // silently wrong render and invisible to a substring assertion.
      report.lightmapped = detail.lightmapped;
      report.materials = [];
      detail.model.traverse((n) => {
        if (!n.isMesh) return;
        for (const m of [].concat(n.material)) {
          report.materials.push({
            name: m.name,
            hasLightMap: !!m.lightMap,
            lightMapChannel: m.lightMap ? m.lightMap.channel : null,
            lightMapSRGB: m.lightMap
              ? m.lightMap.colorSpace === viewer.THREE.SRGBColorSpace
              : null,
            lightMapIntensity: m.lightMapIntensity,
            hasAoMap: !!m.aoMap,
            aoMapChannel: m.aoMap ? m.aoMap.channel : null,
            aoMapIsLightMap: !!m.aoMap && !!m.lightMap && m.aoMap.image === m.lightMap.image,
            hasNormalMap: !!m.normalMap,
            // The shader patch a baked material declares through its program
            // cache key: 'baked' (environment specular only) or 'baked-relief'
            // (that, plus the normal-map relief). An unpatched material
            // reports the base class's key, which is neither.
            programKey: m.customProgramCacheKey(),
          });
        }
      });
      // The lookdev area and the dial inside it, read separately. The area
      // ships OFF (LOOKDEV_ENABLED), and on this fixture the dial itself would
      // otherwise be showing -- so the pair is what distinguishes "the gate is
      // closed" from "this model gave the dial nothing to do".
      const lookdev = document.getElementById('lookdev');
      const normals = document.getElementById('normals');
      report.lookdevHidden = !lookdev || lookdev.hidden;
      report.normalsHidden = !normals || normals.hidden;

      report.lights = [];
      viewer.scene.traverse((n) => {
        if (n.isLight) {
          report.lights.push({ type: n.type, intensity: n.intensity, visible: n.visible });
        }
      });
      // The session's environment, on the SCENE: it lights every un-baked
      // material and is what every baked one reflects, and a second push
      // must not take it away (see disposeModel).
      report.environment = {
        present: !!viewer.scene.environment,
        intensity: viewer.scene.environmentIntensity,
      };
      // Where a session would start, as a 'load' subscriber is told it -- one
      // entry per load: the model just loaded, laid out on the floor, never
      // the one it replaced.
      const start = viewer.headset.start;
      report.startsAtLoad = (report.startsAtLoad || []).concat([start && start.point.toArray()]);
      // One entry per model swap, so a test can assert what the SECOND push
      // rendered. `disposeModel` frees the outgoing model's textures; a
      // second push rendering unlit is a failure no first-push check can see.
      report.loads = (report.loads || 0) + 1;
      report.ready = true;
    } catch (error) {
      report.errors.push(String(error));
      report.ready = true;
    }
  });
}
"""


#: Drives the SEQUENCE transport: reads what the page opened on, selects the
#: whole-sequence entry a shot deliverable grows, then scrubs it and reads the
#: pose back off the model. The scrub is dispatched on the real slider rather
#: than by calling an internal, so what is measured is the control a reviewer
#: drags. Last, it selects SHOT_B on its own and reads its readout and note.
SEQUENCE_PROBE = """
export default function probe(viewer) {
  const report = { ready: false, errors: [] };
  window.__probe = report;
  viewer.on('load', (detail) => {
    try {
      const select = document.getElementById('clipSelect');
      report.labels = [...select.options].map((o) => o.textContent);
      // BEFORE anything is picked: the clip the page opens the model on.
      report.openedOn = (select.options[select.selectedIndex] || {}).textContent;
      report.selected = viewer.playClip('FULL SEQUENCE');
      // What a recorder is told of the clip the transport is on: its name
      // and its length in seconds (a recorder brings its own rate).
      report.clip = viewer.clip;

      const cube = detail.model.getObjectByName('cube');
      const scrub = document.getElementById('scrub');
      const at = (fraction) => {
        scrub.value = String(Math.round(fraction * 1000));
        scrub.dispatchEvent(new Event('input'));
        return {
          y: Number(cube.position.y.toFixed(4)),
          readout: document.getElementById('clipTime').textContent,
          // Read AFTER the pose, which is the contract: it answers for where
          // the model is now, not for where it is about to be.
          description: viewer.descriptionAt(),
        };
      };
      // At exact SECONDS, through the recorder's own seam (poseAt): the slider
      // addresses a thousandth of the sequence, and a cut is one frame long.
      const atSeconds = (seconds) => {
        viewer.poseAt(seconds);
        return {
          y: Number(cube.position.y.toFixed(4)),
          readout: document.getElementById('clipTime').textContent,
          shot: viewer.shotAt(seconds),
          description: viewer.descriptionAt(),
        };
      };
      // The frame a cut holds: one frame at the record's rate (none without).
      const frame = viewer.clip.fps ? 1 / viewer.clip.fps : 0;
      report.start = at(0);
      report.inShotA = atSeconds(1.0);              // one second into SHOT_A
      report.held = atSeconds(2.0 + frame / 2);      // inside the cut's held frame
      report.cut = atSeconds(2.0 + frame);           // SHOT_B's first frame
      report.inShotB = atSeconds(3.0 + frame);       // one second into SHOT_B
      report.end = at(1);
      report.single = viewer.playClip('SHOT_B')
        ? {
          readout: document.getElementById('clipTime').textContent,
          description: viewer.descriptionAt(),
          clip: viewer.clip,
        }
        : null;
      report.ready = true;
    } catch (error) {
      report.errors.push(String(error));
      report.ready = true;
    }
  });
}
"""


#: Selects a clip by name and reports what the page then says is selected, for
#: the recording tests: the movie's length is asserted against the clip's own
#: duration, so it has to be read from the page rather than assumed.
RECORD_PROBE = """
export default function probe(viewer) {
  const report = { ready: false, errors: [] };
  window.__probe = report;
  window.__select = (name) => {
    const ok = viewer.playClip(name);
    return { ok, clip: viewer.clip };
  };
  // Read before and after a recording: a preset larger than the view raises
  // the pixel ratio for the capture, and it has to be back afterwards.
  window.__pixelRatio = () => viewer.renderer.getPixelRatio();
  viewer.on('load', () => {
    report.buttons = [...document.querySelectorAll('#controls button')]
      .map((b) => b.textContent);
    report.ready = true;
  });
}
"""


#: Same probe, with Worker taken away: the playblast script reads its
#: capabilities when a recording STARTS, so removing it here -- at page init,
#: long before the button is pressed -- is what a browser without workers looks
#: like from the script's point of view.
NO_WORKER_PROBE = RECORD_PROBE.replace(
    "export default function probe(viewer) {",
    "export default function probe(viewer) {\n  window.Worker = undefined;",
).replace(
    "report.ready = true;",
    # Reported so the test can tell the fallback actually ran. Without it, an
    # assignment that silently failed would leave the pool in play and the test
    # would pass while proving nothing.
    "report.workerType = typeof Worker;\n    report.ready = true;",
)


def bake_face_level(texel, albedo=1.0):
    """The 8-bit display level a Lambert face lit by a lightmap *texel* alone lands on.

    The page draws a lightmap as stored, ``texel * albedo`` -- as an engine's
    lightmap path does (three.js' ``BRDF_Lambert`` divides by pi, which the page's
    ``lightMapIntensity`` carries back) -- tone-maps with ACES filmic at
    exposure 1 and writes sRGB, all three pinned by the published rendering
    policy. On a grey value the ACES fit's input and output matrices are the
    identity, so the transfer is the fit alone, ``fit(x / 0.6)``, then the
    sRGB curve.
    """
    v = texel * albedo / 0.6
    fit = (v * (v + 0.0245786) - 0.000090537) / (
        v * (0.983729 * v + 0.4329510) + 0.238081
    )
    fit = min(max(fit, 0.0), 1.0)
    srgb = 12.92 * fit if fit <= 0.0031308 else 1.055 * fit ** (1 / 2.4) - 0.055
    return 255.0 * srgb


def normal_texel_png(degrees):
    """A 1x1 tangent-space normal map leaning *degrees* toward +U, as a data URI.

    0 is a FLAT map. The lean rides red alone, so it tips the normal along the
    fixture's U direction whichever convention the map's green follows.
    """
    import base64

    import cv2
    import numpy as np

    lean = math.radians(degrees)
    rgb = [round((c * 0.5 + 0.5) * 255) for c in (math.sin(lean), 0.0, math.cos(lean))]
    ok, png = cv2.imencode(".png", np.array([[rgb[::-1]]], dtype=np.uint8))
    assert ok, "cv2 could not encode the normal texel"
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode("ascii")


def _unit(vector):
    length = math.sqrt(sum(c * c for c in vector))
    return tuple(c / length for c in vector)


def _yaw_pitch(yaw_deg, pitch_deg):
    """The glTF quaternion ``[x, y, z, w]`` of a yaw about +y, then a pitch.

    R_y(yaw) * R_x(pitch): how both DCCs' cameras arrive in the GLB (a Maya
    camera and a Blender one aimed alike come out as the same quaternion).
    """
    sy, cy = math.sin(math.radians(yaw_deg) / 2), math.cos(math.radians(yaw_deg) / 2)
    sx, cx = (
        math.sin(math.radians(pitch_deg) / 2),
        math.cos(math.radians(pitch_deg) / 2),
    )
    return [cy * sx, sy * cx, -sy * sx, cy * cx]


def _floor(x0, x1, z0, z1, y):
    """Two triangles covering ``[x0, x1] x [z0, z1]`` at height *y*, facing +y
    (counter-clockwise from above)."""
    return [(x0, y, z0), (x0, y, z1), (x1, y, z0),
            (x1, y, z0), (x0, y, z1), (x1, y, z1)]  # fmt: skip


#: Drives the headset through the page's own frame, `headset.step(delta,
#: input)` -- the step the page runs from each XRFrame -- on synthetic input
#: over the walkable fixture (`_walkable_glb`), and reports what the rig did.
#: Poses are in the TRACKED space, as the headset reports them; a stick's y is
#: negative pushed forward. One page for every scenario, each a fresh session
#: (`headset.begin()`).
LOCOMOTION_JS = """
() => {
  const api = window.__api;
  const H = api.headset;
  const R = api.rig;
  const L = api.locomotion;
  const THREE = api.THREE;
  const DT = 1 / 72;
  const out = {};
  // Yaw (about +y, positive turning left) then pitch (positive looking up).
  const quat = (yawDeg, pitchDeg = 0) => new THREE.Quaternion()
    .setFromEuler(new THREE.Euler(
      THREE.MathUtils.degToRad(pitchDeg), THREE.MathUtils.degToRad(yawDeg), 0, 'YXZ'))
    .toArray();
  const run = (frames, input) => {
    const events = [];
    for (let i = 0; i < frames; i++) events.push(...H.step(DT, input));
    return events;
  };
  const rig = () => R.place;
  const inScene = (pose) => R.toScene(pose.position).toArray();
  const boxOf = (object) => {
    const box = new THREE.Box3().setFromObject(object);
    return [box.min.toArray(), box.max.toArray()];
  };

  // --- where the model stands: true scale, centred, on the floor ---------
  out.layout = {
    scaleToggle: !!document.getElementById('scaleToggle'),
    scale: api.model.scale.toArray(),
    box: boxOf(api.model),
  };
  window.dispatchEvent(new KeyboardEvent('keydown', { key: 'r' }));
  out.layout.boxAfterR = boxOf(api.model);

  // --- snap turn: one per flick, about the head ---------------------------
  H.begin();
  const head = { position: [0.4, 1.6, -0.3], orientation: quat(0) };
  const before = inScene(head);
  out.turn = { events: run(20, { head, right: [1, 0] }) };
  out.turn.yaw = rig().yaw;
  out.turn.headBefore = before;
  out.turn.headAfter = inScene(head);
  run(3, { head, right: [0, 0] });
  run(3, { head, right: [-1, 0] });
  out.turn.yawBack = rig().yaw;

  // --- a jump onto the floor ahead ---------------------------------------
  H.begin();
  const aim = { position: [0.2, 1.2, -0.3], orientation: quat(0, -35) };
  out.teleport = { aimEvents: run(3, { head, right: [0, -1], aim }) };
  out.teleport.arcPoints = L.arc.length;
  out.teleport.target = L.target && { point: L.target.point.toArray(), valid: L.target.valid };
  const released = run(2, { head, right: [0, 0], aim });
  out.teleport.fadeWhileLeaving = R.fade;
  out.teleport.rigWhileLeaving = rig();
  out.teleport.events = released.concat(run(40, { head, right: [0, 0], aim }));
  out.teleport.headAfter = inScene(head);
  out.teleport.rigAfter = rig();
  out.teleport.fadeAfter = R.fade;

  // --- a jump onto the raised platform: the first pitch whose arc lands on it
  H.begin();
  const east = { position: [0, 1.6, 0], orientation: quat(-90) };
  let onPlatform = null;
  for (let pitch = -60; pitch <= 30 && !onPlatform; pitch += 1) {
    const ray = { position: [0, 1.2, 0], orientation: quat(-90, pitch) };
    run(1, { head: east, right: [0, -1], aim: ray });
    const found = L.target;
    if (found && found.valid && Math.abs(found.point.y - 0.3) < 1e-3) {
      onPlatform = { ray, point: found.point.toArray() };
    }
    run(1, { head: east, right: [0, 0.9], aim: ray });  // pulled back: cancelled
  }
  out.platform = { found: !!onPlatform };
  if (onPlatform) {
    run(2, { head: east, right: [0, -1], aim: onPlatform.ray });
    run(40, { head: east, right: [0, 0], aim: onPlatform.ray });
    out.platform.point = onPlatform.point;
    out.platform.rig = rig();
    out.platform.headAfter = inScene(east);
  }

  // --- the wall: struck, and no landing ----------------------------------
  H.begin();
  const nearWall = { position: [0, 1.6, -2], orientation: quat(0) };
  const atWall = { position: [0, 1.2, -2.1], orientation: quat(0, 25) };
  run(3, { head: nearWall, right: [0, -1], aim: atWall });
  out.wall = { target: L.target && { point: L.target.point.toArray(), valid: L.target.valid } };
  run(40, { head: nearWall, right: [0, 0], aim: atWall });
  out.wall.rig = rig();

  // --- pulled back: cancelled, no jump -----------------------------------
  H.begin();
  run(3, { head, right: [0, -1], aim });
  out.cancel = { aimedValid: !!(L.target && L.target.valid) };
  run(1, { head, right: [0, 0.8], aim });
  out.cancel.aimingAfterPullBack = L.aiming;
  run(40, { head, right: [0, 0], aim });
  out.cancel.rig = rig();

  // --- walking where the head looks: +z, clear of the step and the ledge ---
  H.begin();
  const south = { position: [0, 1.6, 0], orientation: quat(180) };
  run(1, { head: south, left: [0, -1] });
  out.walk = { firstStep: rig().z };
  run(71, { head: south, left: [0, -1] });
  out.walk.oneSecond = rig();
  out.walk.vignetteMoving = L.vignette;
  run(36, { head: south, left: [0, 0] });
  out.walk.stopped = rig();
  run(72, { head: south, left: [0, 0] });
  out.walk.settled = rig();
  out.walk.vignetteStopped = L.vignette;

  // --- the floor follows a step up, not a ledge --------------------------
  H.begin();
  run(100, { head: east, left: [0, -1] });
  run(60, { head: east, left: [0, 0] });
  out.stepUp = rig();
  H.begin();
  const towardLedge = { position: [-3, 1.6, 0], orientation: quat(180) };
  run(100, { head: towardLedge, left: [0, -1] });
  run(60, { head: towardLedge, left: [0, 0] });
  out.ledge = { rig: rig(), head: inScene(towardLedge) };

  // --- the offset reference space is the rig's inverse --------------------
  H.begin();
  run(3, { head, right: [1, 0] });
  run(3, { head, right: [0, 0] });
  run(40, { head: south, left: [0.5, -1] });
  const off = R.offset();
  const rotation = new THREE.Quaternion(
    off.orientation.x, off.orientation.y, off.orientation.z, off.orientation.w);
  const tracked = [0.7, 1.3, -0.4];
  // WebXR: a pose in the offset space is the offset's INVERSE applied to the
  // tracked one -- which three.js then treats as the scene.
  out.offset = {
    viaOffset: new THREE.Vector3(...tracked)
      .sub(new THREE.Vector3(off.position.x, off.position.y, off.position.z))
      .applyQuaternion(rotation.clone().invert())
      .toArray(),
    toScene: R.toScene(tracked).toArray(),
  };

  // --- a pivot turned since load: the wall is struck where it NOW stands --
  H.begin();
  api.pivot.rotation.y = Math.PI;  // the wall at z -5 now stands at z +5, facing -z
  const turnedHead = { position: [0, 1.6, 2], orientation: quat(180) };
  const turnedAim = { position: [0, 1.2, 2.1], orientation: quat(180, 25) };
  run(3, { head: turnedHead, right: [0, -1], aim: turnedAim });
  out.turnedPivot = { target: L.target && { point: L.target.point.toArray(), valid: L.target.valid } };
  run(1, { head: turnedHead, right: [0, 0.9], aim: turnedAim });
  api.pivot.rotation.y = 0;
  H.begin();
  return out;
}
"""

#: Where a view starts, over the walkable fixture with its start nodes
#: (`_walkable_glb(start=True)`): the desktop view the load opened on, the
#: start the rig reads, and a session's first frames through `update`.
START_JS = """
() => {
  const api = window.__api;
  const H = api.headset;
  const R = api.rig;
  const THREE = api.THREE;
  const DT = 1 / 72;
  const quat = (yawDeg, pitchDeg = 0) => new THREE.Quaternion()
    .setFromEuler(new THREE.Euler(
      THREE.MathUtils.degToRad(pitchDeg), THREE.MathUtils.degToRad(yawDeg), 0, 'YXZ'))
    .toArray();
  const out = {};
  out.desktop = {
    position: api.camera.position.toArray(),
    look: api.camera.getWorldDirection(new THREE.Vector3()).toArray(),
    target: api.controls.target.toArray(),
    fov: api.camera.fov,
    aspect: api.camera.aspect,
    near: api.camera.near,
    far: api.camera.far,
  };
  const start = H.start;
  out.start = start && { point: start.point.toArray(), heading: start.heading };

  // A session's first frame with a head: placed at the start, under black.
  H.begin();
  R.takeChange();  // the begin's own reset, applied
  const head = { position: [0.4, 1.6, -0.3], orientation: quat(30, 10) };
  out.arrive = { events: H.step(DT, { head }), fade: R.fade, changed: R.changed };
  out.arrive.rig = R.place;
  out.arrive.head = R.toScene(head.position).toArray();
  out.arrive.facing = R.directionToScene(head.orientation).toArray();
  const later = [];
  for (let i = 0; i < 30; i++) later.push(...H.step(DT, { head }));
  out.arrive.later = later;
  out.arrive.fadeAfter = R.fade;
  out.arrive.rigAfter = R.place;
  // Re-armed by the next session's begin, and only by it.
  H.begin();
  out.again = H.step(DT, { head });

  // A recenter -- the tracked space reset under the viewer, who may be
  // anywhere in their room, facing anywhere -- while still at the start: put
  // back there, facing its way. Once they have walked off, it keeps them.
  for (let i = 0; i < 20; i++) H.step(DT, { head });
  const elsewhere = { position: [1.2, 1.6, 0.9], orientation: quat(-70) };
  H.recenter();
  out.recenter = { events: H.step(DT, { head: elsewhere }) };
  out.recenter.head = R.toScene(elsewhere.position).toArray();
  out.recenter.facing = R.directionToScene(elsewhere.orientation).toArray();
  for (let i = 0; i < 20; i++) H.step(DT, { head: elsewhere });
  for (let i = 0; i < 36; i++) H.step(DT, { head: elsewhere, left: [0, -1] });
  H.recenter();
  out.recenter.afterWalking = H.step(DT, { head: elsewhere });
  H.begin();
  return out;
}
"""

#: A session's first frame on a page whose manifest names no start node; then a
#: walk, and locomotion switched off under it (restored before returning).
NO_START_JS = """
() => {
  const H = window.__api.headset;
  const R = window.__api.rig;
  const L = window.__api.locomotion;
  H.begin();
  const head = { position: [0.4, 1.6, -0.3], orientation: [0, 0, 0, 1] };
  const events = H.step(1 / 72, { head });
  const out = { events, rig: R.place, fade: R.fade, start: H.start };
  for (let i = 0; i < 72; i++) H.step(1 / 72, { head, left: [0, -1] });
  out.walked = R.place;
  L.enabled = false;
  out.switchedOff = { events: H.step(1 / 72, { head }), rig: R.place, fade: R.fade };
  L.enabled = true;
  H.begin();
  return out;
}
"""

#: A session with locomotion switched off (the server's switch, read on the
#: poll): placed at the start, then every stick every way -- a walk, a flick
#: each way, an aim and its release -- and a recenter from across the room.
#: Then the switch thrown MID-session, on a viewer the sticks had carried off
#: while it was still on. Synchronous throughout, so no poll can land between
#: the scenario's own writes to `enabled`; it ends switched off, as it began.
LOCKED_JS = """
() => {
  const api = window.__api;
  const H = api.headset;
  const R = api.rig;
  const L = api.locomotion;
  const THREE = api.THREE;
  const DT = 1 / 72;
  const quat = (yawDeg, pitchDeg = 0) => new THREE.Quaternion()
    .setFromEuler(new THREE.Euler(
      THREE.MathUtils.degToRad(pitchDeg), THREE.MathUtils.degToRad(yawDeg), 0, 'YXZ'))
    .toArray();
  const head = { position: [0.4, 1.6, -0.3], orientation: quat(30, 10) };
  const aim = { position: [0.2, 1.2, -0.3], orientation: quat(30, -35) };
  const across = { position: [-0.8, 1.6, 1.1], orientation: quat(-120) };
  const out = { enabled: L.enabled };
  H.begin();
  out.arrive = H.step(DT, { head });
  for (let i = 0; i < 20; i++) H.step(DT, { head });
  out.placed = R.place;
  const events = [];
  for (let i = 0; i < 72; i++) events.push(...H.step(DT, { head, left: [0.3, -1] }));
  for (const right of [[1, 0], [0, 0], [-1, 0], [0, 0], [0, -1], [0, -1], [0, 0]]) {
    events.push(...H.step(DT, { head, right, aim }));
  }
  for (let i = 0; i < 40; i++) events.push(...H.step(DT, { head }));
  out.events = events;
  out.after = R.place;
  out.aiming = L.aiming;
  out.arc = L.arc.length;
  out.vignette = L.vignette;
  out.head = R.toScene(head.position).toArray();
  H.recenter();
  out.recenter = H.step(DT, { head: across });
  out.recenterHead = R.toScene(across.position).toArray();
  out.recenterFacing = R.directionToScene(across.orientation).toArray();

  // On while the viewer walks off, then switched off (as the next poll does).
  L.enabled = true;
  H.begin();
  for (let i = 0; i < 21; i++) H.step(DT, { head });
  const mid = { placed: R.place };
  for (let i = 0; i < 72; i++) H.step(DT, { head, left: [0, -1] });
  mid.walked = R.place;
  L.enabled = false;
  mid.events = H.step(DT, { head });
  mid.fade = R.fade;
  mid.head = R.toScene(head.position).toArray();
  mid.later = [];
  for (let i = 0; i < 30; i++) mid.later.push(...H.step(DT, { head }));
  mid.fadeAfter = R.fade;
  H.recenter();
  mid.recenter = H.step(DT, { head: across });
  mid.recenterHead = R.toScene(across.position).toArray();
  out.midSession = mid;
  H.begin();
  return out;
}
"""

#: Two headset sessions over a large ground (`_ground_glb`), begun and ended
#: the way WebXRManager does it -- `isPresenting` set, THEN the event, and the
#: reverse at the end -- on a stand-in for the session's reference space, which
#: is all of a session the page itself touches. Between the two events, what
#: three.js does to the page's camera on every XR frame is done by hand
#: (`WebXRManager.updateUserCamera`: the head's pose, the headset's lens and its
#: projection written in, with the page's loop running `controls.update()` on
#: top). The second session re-frames from the desktop half-way -- the Frame
#: button, or a push landing mid-session.
SESSION_JS = """
() => {
  const api = window.__api;
  const { THREE, camera, controls, renderer } = api;
  const xr = renderer.xr;
  const H = api.headset;
  const R = api.rig;
  const view = () => ({
    position: camera.position.toArray(),
    quaternion: camera.quaternion.toArray(),
    fov: camera.fov,
    near: camera.near,
    far: camera.far,
    target: controls.target.toArray(),
    // The projection as drawn: a lens put back but never rebuilt into the
    // matrix would go on drawing the headset's.
    focal: camera.projectionMatrix.elements[5],
  });
  const heard = [];
  const space = { addEventListener: (type, fn) => heard.push([type, fn]), removeEventListener() {} };
  // three.js holds the session before 'sessionstart'; the page listens on it
  // for a tracked hand's pinch.
  const selects = {};
  const session = { addEventListener: (type, fn) => { selects[type] = fn; }, removeEventListener() {} };
  const ownSpace = xr.getReferenceSpace;
  const ownSession = xr.getSession;
  const begin = () => {
    xr.getReferenceSpace = () => space;
    xr.getSession = () => session;
    xr.isPresenting = true;
    xr.dispatchEvent({ type: 'sessionstart' });
  };
  const finish = () => {
    xr.isPresenting = false;
    xr.dispatchEvent({ type: 'sessionend' });
    xr.getReferenceSpace = ownSpace;
    xr.getSession = ownSession;
  };
  // A tracked hand: no gamepad, so only its pinch can hold.
  const hand = { handedness: 'right', targetRaySpace: {} };
  const handFrame = { session: { inputSources: [hand] }, getViewerPose: () => null, getPose: () => null };
  const pinched = () => H.read(handFrame).squeeze.right;
  const pinch = (type) => selects[type]({ type, inputSource: hand });
  const headsetFrame = () => {
    camera.position.set(4, 1.6, -3);
    camera.quaternion.setFromEuler(new THREE.Euler(0.1, 2.0, 0));
    camera.fov = 101;
    camera.projectionMatrix.makePerspective(-0.05, 0.05, 0.05, -0.05, 0.05, 100);
    controls.update();
  };
  const layerShown = () => {
    const card = api.scene.getObjectByName('controls');
    return card ? card.parent.visible : null;
  };
  const press = (key) => window.dispatchEvent(new KeyboardEvent('keydown', { key }));
  const out = {};
  press('f');
  out.framed = view();
  // The desktop view orbited somewhere of the user's own before entering.
  camera.position.set(60, 45, 90);
  controls.target.set(10, 0, -10);
  controls.update();
  out.orbited = view();
  R.move(2, 3);  // a rig some earlier use left off the origin

  begin();
  out.started = {
    near: camera.near,
    place: R.place,
    heard: heard.map(([type]) => type),
    recenters: heard.length === 1 && heard[0][1] === H.recenter,
    layer: layerShown(),
    selects: Object.keys(selects).sort(),
    pinch: [],
  };
  pinch('selectstart');
  out.started.pinch.push(pinched());
  pinch('selectend');
  out.started.pinch.push(pinched());
  pinch('selectstart');  // still pinching when the session ends
  headsetFrame();
  headsetFrame();
  finish();
  out.ended = { view: view(), layer: layerShown(), place: R.place, pinch: pinched() };

  begin();
  headsetFrame();
  press('f');
  out.reframed = { near: camera.near };
  headsetFrame();
  finish();
  out.reframed.view = view();
  return out;
}
"""

#: A dense rolling ground (`_terrain_glb`) walked and aimed across, counting
#: the triangle tests each headset frame costs. Every triangle a raycast tests
#: goes through `Ray.intersectTriangle` -- three.js's own raycast and anything
#: faster alike -- so the count is the work, independent of how it is found.
#: The heights are checked against three.js's own raycast straight down.
DENSE_JS = """
() => {
  const api = window.__api;
  const { THREE } = api;
  const H = api.headset;
  const R = api.rig;
  const L = api.locomotion;
  const DT = 1 / 72;
  const FRAMES = 60;
  const quat = (yawDeg, pitchDeg = 0) => new THREE.Quaternion()
    .setFromEuler(new THREE.Euler(
      THREE.MathUtils.degToRad(pitchDeg), THREE.MathUtils.degToRad(yawDeg), 0, 'YXZ'))
    .toArray();
  const ground = (x, z) => {
    const down = new THREE.Raycaster(new THREE.Vector3(x, 50, z), new THREE.Vector3(0, -1, 0));
    const hit = down.intersectObject(api.model, true)[0];
    return hit ? hit.point.y : null;
  };
  const proto = THREE.Ray.prototype;
  const stock = proto.intersectTriangle;
  let tests = 0;
  proto.intersectTriangle = function (...args) {
    tests += 1;
    return stock.apply(this, args);
  };
  const out = {};
  try {
    const head = { position: [0, 1.6, 0], orientation: quat(0) };
    H.begin();
    H.step(DT, { head });
    tests = 0;
    let began = performance.now();
    for (let i = 0; i < FRAMES; i++) H.step(DT, { head, left: [0, -1] });
    out.walk = { tests: tests / FRAMES, ms: (performance.now() - began) / FRAMES };
    for (let i = 0; i < 120; i++) H.step(DT, { head });  // coasted to a stop, settled
    const at = R.toScene(head.position);
    out.walk.rig = R.place;
    out.walk.ground = ground(at.x, at.z);

    H.begin();
    H.step(DT, { head });
    tests = 0;
    began = performance.now();
    let aim = null;
    for (let i = 0; i < FRAMES; i++) {  // swept slowly: a new arc every frame
      aim = { position: [0.2, 1.2, -0.3], orientation: quat(15, -30 + i * 0.25) };
      H.step(DT, { head, right: [0, -1], aim });
    }
    out.aim = { tests: tests / FRAMES, ms: (performance.now() - began) / FRAMES };
    const target = L.target;
    out.aim.target = target && { point: target.point.toArray(), valid: target.valid };
    if (target) out.aim.ground = ground(target.point.x, target.point.z);
    H.step(DT, { head, right: [0, 0.9], aim });  // pulled back: cancelled
  } finally {
    proto.intersectTriangle = stock;
    H.begin();
  }
  return out;
}
"""

#: The packaged `turntable` on the desktop and while a headset presents --
#: `renderer.xr.isPresenting` is a plain flag, and the script reads nothing
#: else of a session -- over real frames.
TURNTABLE_JS = """
async () => {
  const api = window.__api;
  const xr = api.renderer.xr;
  const turned = async () => {
    const from = api.pivot.rotation.y;
    await new Promise((resolve) => setTimeout(resolve, 500));
    return api.pivot.rotation.y - from;
  };
  const out = { desktop: await turned() };
  xr.isPresenting = true;
  try {
    out.presenting = await turned();
  } finally {
    xr.isPresenting = false;
  }
  out.after = await turned();
  return out;
}
"""

#: The packaged `inspect` in a session: B on the right controller -- button 5
#: of an xr-standard gamepad -- pressed, held and pressed again, over real
#: frames, through a stand-in session holding just that controller.
INSPECT_XR_JS = """
async () => {
  const api = window.__api;
  const xr = api.renderer.xr;
  const frames = (count) => new Promise((resolve) => {
    let left = count;
    const tick = () => ((left -= 1) <= 0 ? resolve() : requestAnimationFrame(tick));
    requestAnimationFrame(tick);
  });
  const b = { pressed: false };
  const session = {
    frameRate: 90,
    inputSources: [{ handedness: 'right', gamepad: { buttons: [{}, {}, {}, {}, {}, b], axes: [] } }],
  };
  const panel = [...document.querySelectorAll('#panels .panel')]
    .find((node) => node.querySelector('header').textContent === 'Inspect');
  const state = () => {
    const card = api.scene.getObjectByName('inspect');
    return { panel: !panel.hidden, card: card ? card.visible : null };
  };
  const ownSession = xr.getSession;
  xr.getSession = () => session;
  xr.isPresenting = true;
  const out = {};
  try {
    await frames(3);
    out.before = state();
    b.pressed = true;
    await frames(3);
    out.pressed = state();
    await frames(5);
    out.held = state();
    b.pressed = false;
    await frames(3);
    b.pressed = true;
    await frames(3);
    out.again = state();
    b.pressed = false;
  } finally {
    xr.isPresenting = false;
    xr.getSession = ownSession;
  }
  await frames(2);
  out.desktop = state();
  return out;
}
"""

#: `headset.read`, the page's XRFrame reader, on stand-in frames: the head and
#: the right controller's aim in the session's space, and each stick from the
#: axes the controller reports it on.
READ_JS = """
() => {
  const H = window.__api.headset;
  const AIM = {};
  const pose = ([x, y, z]) => ({
    transform: { position: { x, y, z }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
  });
  const frame = (sources) => ({
    session: { inputSources: sources },
    getViewerPose: () => pose([0.1, 1.6, 0.2]),
    getPose: (space) => (space === AIM ? pose([0.3, 1.2, -0.2]) : null),
  });
  const source = (handedness, axes) => ({ handedness, targetRaySpace: AIM, gamepad: { axes, buttons: [] } });
  const plain = (input) => ({
    head: input.head,
    left: input.left,
    right: input.right,
    aim: input.aim,
    hands: Object.keys(input.sources).sort(),
  });
  return {
    standard: plain(H.read(frame([
      source('left', [0.1, 0.2, 0.3, -0.4]),
      source('right', [0.5, 0.6, -0.7, 0.8]),
    ]))),
    touchpad: plain(H.read(frame([source('left', [0.25, -0.5])]))),
    unhanded: plain(H.read(frame([source('none', [1, 1, 1, 1]), source('right', [0.9])]))),
  };
}
"""

#: The model on screen, read after a push: its world box, the page's own
#: measurement of it, and the clip planes the view opened with.
PLACED_JS = """
() => {
  const api = window.__api;
  const { THREE, camera } = api;
  const box = new THREE.Box3().setFromObject(api.model);
  return {
    centre: box.getCenter(new THREE.Vector3()).toArray(),
    min: box.min.toArray(),
    size: api.specs.size,
    position: camera.position.toArray(),
    near: camera.near,
    far: camera.far,
    finite: [camera.near, camera.far, ...camera.projectionMatrix.elements].every(Number.isFinite),
  };
}
"""


@unittest.skipUnless(
    browser_runtime_available(), "needs playwright + an installed Edge/Chrome channel"
)
class TestPreviewViewerLive(unittest.TestCase):
    """The page, loaded and interrogated."""

    FPS = 30.0

    @classmethod
    def setUpClass(cls):
        cls.temp = ptk.TempArtifacts("preview_viewer_live", policy="scoped")
        cls.probe = cls.temp.path(extension=".js")
        with open(cls.probe, "w", encoding="utf-8") as fh:
            fh.write(PROBE_JS)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    # ------------------------------------------------------------------ fixture
    def _animated_glb(self):
        """A GLB whose FIRST declared shot is empty and whose second plays.

        The measured production shape: Maya's split emits an AnimStack per
        declared range but bakes no curve for a range in which nothing moves.
        """
        accessors = [{"type": "SCALAR", "min": [0.0], "max": [2.0]}]
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "scene": 0,
            "nodes": [{"name": "cube", "mesh": 0}, {"name": "data_export"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 1}}]}],
            "accessors": accessors,
            "animations": [
                {"name": "HOLDS", "samplers": [], "channels": []},
                {
                    "name": "MOVES",
                    "samplers": [{"input": 0, "output": 2}],
                    "channels": [
                        {"sampler": 0, "target": {"node": 0, "path": "translation"}}
                    ],
                },
            ],
        }
        shots = {
            "version": ptk.SceneRecords.SHOTS.version,
            "fps": self.FPS,
            "shots": [{"clip": "HOLDS"}, {"clip": "MOVES"}],
        }
        gltf["nodes"][1]["extras"] = {
            "fromFBX": {
                "userProperties": {
                    ptk.SceneRecords.SHOTS.key: {
                        "type": "eFbxString",
                        "value": json.dumps(shots),
                    },
                }
            }
        }
        path = self._write(gltf)
        # What the real conversion always does, and what the page reads: without
        # the block the viewer has only the file's raw animation ORDER to go on,
        # which is the very thing the block exists to make answerable.
        ptk.MeshConvert.apply_glb_animations(path)
        return path

    #: The note the DCC's Shots panel carries for SHOT_B, long enough that a
    #: burn-in of it cannot be mistaken for the shot's name.
    SHOT_B_DESCRIPTION = "hero turns to camera and holds"

    #: A description WIDER than the recorded frame. Prose is what a shot
    #: description is, so this is a shape the burn-in has to survive rather
    #: than an abuse of it: the text scales with the frame, so a line holds
    #: roughly 90 characters of monospace at any preset (2560px at 46px, 1280px
    #: at 23px), and this is well past that.
    LONG_DESCRIPTION = (
        "hero turns to camera, holds for the reaction, then walks out of "
        "frame left while the crowd behind him keeps moving — note the "
        "hand-off on the last eight frames, it is still the old timing"
    )

    def _shots_glb(
        self,
        empty_tail=False,
        described=False,
        metadata=None,
        fps=None,
        extra=False,
        stated=True,
    ):
        """A shot deliverable: one clip per shot, SHOT_A then SHOT_B, each its
        take -- two seconds keyed at :attr:`FPS` (:meth:`_write`), y = t.

        What every export writes: one take per shot, named after it, and no
        whole-timeline take beside them; the ``animation`` record states each
        shot by its clip name and nothing of its timing.

        *empty_tail* adds a third shot, SHOT_C, whose clip bakes no curve -- a
        shot in which nothing moves, handed in without the build's prune.

        *described* gives SHOT_B the description a shot record carries and
        leaves SHOT_A without one -- the mixed case, which is the only one that
        can show a burn-in skipping the shots that state nothing. Pass a string
        to choose the note rather than take the default one. *metadata* is
        SHOT_B's metadata, when given. *fps* keys the clips at that rate
        (default :attr:`FPS`). *extra* puts a clip no shot plays, EXTRA, FIRST
        in the file -- what a set of parts merges when one part has shots and
        another its own clip. *stated* writes the scene's rate (the keys')
        into the record, as every export does; ``False`` is a file that states
        none (a foreign GLB carrying the record without it).
        """
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "scene": 0,
            "nodes": [{"name": "cube", "mesh": 0}, {"name": "data_export"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 1}}]}],
            "accessors": [{"type": "SCALAR", "min": [0.0], "max": [2.0]}],
            "animations": [
                {
                    "name": name,
                    "samplers": [{"input": 0, "output": 2}],
                    "channels": [
                        {"sampler": 0, "target": {"node": 0, "path": "translation"}}
                    ],
                }
                for name in ("SHOT_A", "SHOT_B")
            ],
        }
        shots = [{"clip": "SHOT_A"}, {"clip": "SHOT_B"}]
        if extra:
            gltf["animations"].insert(0, dict(gltf["animations"][0], name="EXTRA"))
        if empty_tail:
            gltf["animations"].append({"name": "SHOT_C", "samplers": [], "channels": []})
            shots.append({"clip": "SHOT_C"})
        if described:
            # Keyed by CLIP, which is how `apply_glb_animations` joins a shot
            # record to the animation it became. SHOT_A states none: a shot
            # with no note is the common case, and the burn-in has to record it
            # without holding an empty line open for one.
            shots[1]["description"] = (
                described if isinstance(described, str) else self.SHOT_B_DESCRIPTION
            )
        if metadata:
            shots[1]["metadata"] = metadata
        record = {"version": ptk.SceneRecords.SHOTS.version, "shots": shots}
        if stated:
            record["fps"] = float(fps or self.FPS)
        gltf["nodes"][1]["extras"] = {
            "fromFBX": {
                "userProperties": {
                    ptk.SceneRecords.SHOTS.key: {
                        "type": "eFbxString",
                        "value": json.dumps(record),
                    },
                }
            }
        }
        path = self._write(gltf, fps=fps or self.FPS)
        ptk.MeshConvert.apply_glb_animations(path)
        if not stated:
            # The record requires the rate, so a conversion carries none
            # without it: a file that states none is another producer's,
            # its record written straight into the root extras.
            with ptk.MeshConvert.open_glb(path) as edit:
                edit.gltf.setdefault("extras", {})[ptk.SceneRecords.SHOTS.key] = record
                edit.dirty = True
        return path

    # The fixture under its old name, for the tests that only need SOME shot
    # deliverable to push (the prompt, the server routes, the caption).
    _shots_only_glb = _shots_glb

    # ------------------------------------------- shots played as a sequence
    # A shot deliverable carries one clip per shot and no whole-timeline clip:
    # the clips played in turn, in the takes' order, ARE the sequence. The page
    # offers that as one entry a reviewer can watch and scrub end to end.

    def test_a_shot_file_offers_the_sequence_first_and_opens_on_its_first_shot(self):
        """FULL SEQUENCE leads the picker, one pick away, but the page opens
        on the first shot's clip that plays -- as before one take per shot,
        when the block's ``default_clip`` named it; now read off the block's
        shots, with no field of its own. Fixed: 2026-11-05 (the rewrite
        opened on the sequence)."""
        found = self._load(self._shots_glb(), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertIn("FULL SEQUENCE", found["labels"][0])
        self.assertIn("2 shots", found["labels"][0])
        self.assertEqual(found["openedOn"], "SHOT_A")
        self.assertIs(found["selected"], True, "playClip must reach the sequence")

    def test_shot_clips_lead_the_picker_and_open_before_any_other_clip(self):
        """A clip no shot plays (EXTRA, first in the file) is listed after the
        shots, and the page opens on the first shot rather than on the file's
        first clip; the glTF's own animation order is left as written. Fixed:
        2026-11-05 (the rewrite listed and opened in file order)."""
        found = self._load(self._shots_glb(extra=True), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertEqual(
            found["labels"], ["FULL SEQUENCE  (2 shots)", "SHOT_A", "SHOT_B", "EXTRA"]
        )
        self.assertEqual(found["openedOn"], "SHOT_A")

    def test_the_clips_play_in_order_as_one_sequence(self):
        """The sequence is the clips in turn, in the record's order: SHOT_A
        for its two seconds, its last frame held one frame at the cut, then
        SHOT_B for its two -- 4.03s at 30 fps, each posed at its OWN time.
        Nothing is placed by frame number: the clips are the takes."""
        found = self._load(self._shots_glb(), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertIn("/ 4.03s", found["end"]["readout"])
        self.assertIn("SHOT_A", found["start"]["readout"])
        self.assertEqual(found["start"]["y"], 0.0)
        # 1.0s: one second into SHOT_A.
        self.assertIn("SHOT_A", found["inShotA"]["readout"])
        self.assertEqual(found["inShotA"]["y"], 1.0)
        # 3.0s: one second into SHOT_B -- its own one-second mark, not three
        # seconds of a two-second clip.
        self.assertIn("SHOT_B", found["inShotB"]["readout"])
        self.assertNotIn("SHOT_A", found["inShotB"]["readout"])
        self.assertEqual(found["inShotB"]["y"], 1.0)
        # The end poses the last clip's last frame.
        self.assertIn("SHOT_B", found["end"]["readout"])
        self.assertEqual(found["end"]["y"], 2.0)

    def test_each_cut_holds_the_clips_last_frame_for_one_frame(self):
        """A clip's duration spans BETWEEN its first and last frames, so the
        clips laid end to end on it played every shot after the first one
        frame early, and its predecessor's last frame was never shown (audit
        row 11). Each cut now holds the clip's last frame for one frame at the
        record's rate: halfway through that frame the model still stands at
        SHOT_A's end, under SHOT_A's name -- not labeled a hold, it is that
        shot's own frame -- and SHOT_B opens on the next. Fixed: 2026-11-05."""
        found = self._load(self._shots_glb(), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertEqual(found["held"]["y"], 2.0, "SHOT_A's last frame")
        self.assertEqual(found["held"]["shot"], "SHOT_A")
        self.assertEqual(found["cut"]["y"], 0.0, "SHOT_B's first frame")
        self.assertEqual(found["cut"]["shot"], "SHOT_B")

    def test_a_file_that_states_no_rate_plays_its_clips_end_to_end(self):
        """An older or a foreign GLB states no rate, so the page cannot say how
        long a frame is: the clips play end to end on their durations, and the
        page guesses no rate (``viewer.clip.fps`` is 0)."""
        found = self._load(self._shots_glb(stated=False), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertIn("/ 4.00s", found["end"]["readout"])
        self.assertEqual(found["clip"]["fps"], 0)
        self.assertEqual(found["cut"]["shot"], "SHOT_B")

    def test_a_shot_whose_clip_is_empty_is_passed_over(self):
        """A shot in which nothing moves bakes no curve: its clip has no length
        to play, so the sequence is the other two -- named for what it plays."""
        found = self._load(
            self._shots_glb(empty_tail=True), probe=self._sequence_probe()
        )

        self.assertEqual(found["errors"], [])
        self.assertIn("2 shots", found["labels"][0], found["labels"])
        self.assertIn("/ 4.03s", found["end"]["readout"])
        self.assertNotIn("SHOT_C", found["end"]["readout"])
        empty = next(label for label in found["labels"] if "SHOT_C" in label)
        self.assertIn("empty", empty)

    def test_a_description_is_read_by_clip_name(self):
        """A shot's description is the record's shot of the clip's NAME: read
        off the segment the sequence stands in, and off the clip itself when it
        plays alone. Only SHOT_B states one, so the readings differ -- an
        assertion about the join, not about the record."""
        found = self._load(
            self._shots_glb(described=True), probe=self._sequence_probe()
        )

        self.assertEqual(found["errors"], [])
        self.assertIsNone(found["inShotA"]["description"], "SHOT_A states none")
        self.assertEqual(found["inShotB"]["description"], self.SHOT_B_DESCRIPTION)
        self.assertEqual(found["single"]["description"], self.SHOT_B_DESCRIPTION)

    def test_a_shot_joins_its_clip_ignoring_case(self):
        """A clip name is matched ignoring case, as the audio and render
        effects records' clips are and a shot's clip is unique so: a file
        whose takes are spelled in another case than its record's shots
        (another producer's) still plays them as its sequence, each shot's
        description read. Bug: the page matched the name exactly, as its
        sounds did not. Fixed: 2026-12-08"""
        path = self._shots_glb(described=True)
        with ptk.MeshConvert.open_glb(path) as edit:
            record = ptk.SceneRecords.glb_block(edit.gltf, ptk.SceneRecords.SHOTS)
            for shot in record["shots"]:
                shot["clip"] = shot["clip"].lower()
            edit.dirty = True
        found = self._load(path, probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertEqual(found["labels"], ["FULL SEQUENCE  (2 shots)", "SHOT_A", "SHOT_B"])
        self.assertEqual(found["inShotB"]["description"], self.SHOT_B_DESCRIPTION)
        self.assertEqual(found["single"]["description"], self.SHOT_B_DESCRIPTION)

    def test_an_animation_off_push_offers_its_shots_as_an_animated_one_does(self):
        """Bug: a push with animation off of a scene with shots gave the page
        one ``Take 001`` -- no shot in the picker, no sequence -- where HEAD
        gave one clip per declared take. Fixed: 2026-11-07 -- the push states
        one clip per take an animated write splits (the ``render_effects``
        record's curves, per take), each spanning its shot, and the build
        makes them: a clip-less file (what such an FBX converts to) whose
        record states them offers the FULL SEQUENCE first,
        opens on SHOT_A, plays the shots in the record's order with each cut
        held one frame, and reads each shot's description by its clip -- as
        the animated shot deliverable above does."""
        found = self._load(self._animation_off_shots_glb(), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertEqual(found["labels"], ["FULL SEQUENCE  (2 shots)", "SHOT_A", "SHOT_B"])
        self.assertEqual(found["openedOn"], "SHOT_A")
        self.assertIn("/ 4.03s", found["end"]["readout"])
        self.assertEqual(found["held"]["shot"], "SHOT_A", "the cut holds SHOT_A's last frame")
        self.assertEqual(found["cut"]["shot"], "SHOT_B")
        self.assertEqual(found["inShotA"]["description"], "the fade out")
        self.assertEqual(found["inShotB"]["description"], self.SHOT_B_DESCRIPTION)

    def test_a_still_shot_keeps_its_place_in_the_picker_and_the_sequence(self):
        """Bug: a take that holds still -- a hold, a title shot -- had no glTF
        animation (glTF forbids an empty one and FBX2glTF drops it), so the
        page lost it from its picker and its FULL SEQUENCE; at HEAD it was a
        window in the whole-timeline take. Fixed: 2026-11-07 -- the build
        makes every declared take a clip spanning its window, a still one by a
        hold. A real FBX through FBX2glTF: SHOT_A moves the cube for two
        seconds, SHOT_B keys nothing for two; the page offers both, plays
        4.03 s, holds SHOT_A's last frame at the cut and stands in SHOT_B,
        described, for its two seconds."""
        if not ptk.MeshConvert.resolve_binary(required=False, auto_install=False):
            self.skipTest("FBX2glTF is not installed (nothing is downloaded here)")
        from test_fbx_media import build_curve_fbx

        fbx = build_curve_fbx(
            self.temp.path(extension=".fbx"),
            {
                "SHOT_A": {
                    ("cube", "Lcl Translation", "d|Y"): [(f, f / self.FPS) for f in range(0, 61)]
                },
                "SHOT_B": {},
            },
            windows={"SHOT_A": (0, 60), "SHOT_B": (61, 121)},
            poses={"cube": {"Lcl Translation": (0.0, 0.0, 0.0)}},
        )
        record = {
            "version": ptk.SceneRecords.SHOTS.version,
            "fps": self.FPS,
            "shots": [
                {"clip": "SHOT_A", "description": "the move"},
                {"clip": "SHOT_B", "description": self.SHOT_B_DESCRIPTION},
            ],
        }
        glb = self.temp.path(extension=".glb")
        ptk.MeshConvert.fbx_to_glb(
            fbx,
            dst=glb,
            overwrite=True,
            prompt=False,
            lightmaps=False,
            data_export={ptk.SceneRecords.SHOTS.key: record},
        )
        found = self._load(glb, probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertEqual(found["labels"], ["FULL SEQUENCE  (2 shots)", "SHOT_A", "SHOT_B"])
        self.assertEqual(found["openedOn"], "SHOT_A")
        self.assertIn("/ 4.03s", found["end"]["readout"])
        self.assertEqual(found["held"]["shot"], "SHOT_A")
        self.assertEqual(found["cut"]["shot"], "SHOT_B")
        self.assertIn("SHOT_B", found["inShotB"]["readout"])
        self.assertEqual(found["inShotB"]["description"], self.SHOT_B_DESCRIPTION)
        self.assertIn("/ 2.00s", found["single"]["readout"], "SHOT_B plays its two seconds")

    def _animation_off_shots_glb(self):
        """What an animation-off push of two shots (SHOT_A frames 1-61, SHOT_B
        61-121 at :attr:`FPS`, each two seconds) builds: the converter's file
        has no clip -- the FBX had no take -- and its carrier holds the shot
        record and a highlight on ``cube``, its curve stated per take. Built through ``fbx_to_glb`` with the converter
        stubbed to that file, so every pass after it is the real one."""
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "scene": 0,
            "nodes": [{"name": "cube", "mesh": 0}, {"name": "data_export"}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 1}, "material": 0}]}],
            "materials": [{"name": "M", "pbrMetallicRoughness": {}}],
        }
        record = {
            "version": ptk.SceneRecords.SHOTS.version,
            "fps": self.FPS,
            "shots": [
                {"clip": "SHOT_A", "description": "the fade out"},
                {"clip": "SHOT_B", "description": self.SHOT_B_DESCRIPTION},
            ],
        }
        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "cube", "highlight_color": [1.0, 0.0, 0.0]}],
            curves=ptk.MeshConvert.clip_effect_curves(
                [{"target": "cube", "channel": "highlight", "keys": [[1, 0.0], [61, 1.0], [121, 0.0]]}],
                [{"name": "SHOT_A", "start": 1, "end": 61}, {"name": "SHOT_B", "start": 61, "end": 121}],
                self.FPS,
            ),
        )
        gltf["nodes"][1]["extras"] = {
            "fromFBX": {
                "userProperties": {
                    key: {"type": "eFbxString", "value": json.dumps(value)}
                    for key, value in (
                        (ptk.SceneRecords.SHOTS.key, record),
                        (ptk.SceneRecords.VISIBILITY.key, effects),
                    )
                }
            }
        }
        converted = self._write(gltf)
        src = self.temp.path(extension=".fbx")
        with open(src, "wb") as fh:
            fh.write(b"fbx")

        def _run(cmd, **_kw):
            import shutil

            shutil.copyfile(converted, cmd[cmd.index("-o") + 1] + ".glb")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with unittest.mock.patch.object(
            ptk.MeshConvert, "resolve_binary", return_value="FBX2glTF"
        ), unittest.mock.patch("subprocess.run", side_effect=_run):
            return ptk.MeshConvert.fbx_to_glb(
                src, overwrite=True, prompt=False, lightmaps=False
            )

    def test_a_single_clip_readout_is_not_labelled(self):
        """The picker already names it; repeating it beside the playhead is
        noise on the only clip where the picker is unambiguous."""
        found = self._load(self._shots_glb(), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertNotIn("·", found["single"]["readout"])

    def test_a_clip_states_its_seconds_and_the_records_rate(self):
        """``viewer.clip`` is the clip in seconds, glTF's unit, and the scene's
        rate as the record states it -- never one read off the keys' spacing
        (a guess: key reduction leaves gaps, and a gap halves the measured
        rate) -- and no frame numbers: a shot is named, and need not start at
        any frame. SHOT_B is two seconds; the sequence four and the one frame
        its cut holds. Fixed: 2026-11-05 (``fps`` restored, read off the
        record)."""
        found = self._load(self._shots_glb(), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        sequence = dict(found["clip"])
        self.assertAlmostEqual(sequence.pop("duration"), 4 + 1 / self.FPS, places=6)
        self.assertEqual(
            sequence, {"name": "FULL SEQUENCE", "fps": self.FPS, "sequence": True}
        )
        self.assertEqual(
            found["single"]["clip"],
            {"name": "SHOT_B", "duration": 2, "fps": self.FPS, "sequence": False},
        )

    def test_a_file_without_shots_plays_its_one_clip(self):
        """A scene with no shots ships one whole-timeline take and no record:
        one clip, no sequence to offer."""
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "scene": 0,
            "nodes": [{"name": "cube", "mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 1}}]}],
            "animations": [
                {
                    "name": "Take 001",
                    "samplers": [{"input": 0, "output": 2}],
                    "channels": [
                        {"sampler": 0, "target": {"node": 0, "path": "translation"}}
                    ],
                }
            ],
        }
        found = self._load(self._write(gltf, fps=self.FPS), probe=self._sequence_probe())

        self.assertEqual(found["errors"], [])
        self.assertIs(found["selected"], False, "one clip is no sequence")
        self.assertEqual(found["labels"], ["Take 001"])
        self.assertIn("Take 001", found["openedOn"])

    def test_a_record_of_another_version_is_refused_and_said(self):
        """A GLB published before the record rode it carries HEAD's block
        under the same key at version 2 (the shots as frame windows, the clips
        by index, ``default_clip``): the record is version 3, so the page
        reads none of it -- no shot, no description, no rate -- and plays its
        clips by name, as it plays any file whose record it does not
        recognize. Fixed: 2026-11-05 (2 was the record's version too, and
        the old block read half-way)."""
        path = self._shots_glb(described=True)
        with ptk.MeshConvert.open_glb(path) as edit:
            edit.gltf["extras"][ptk.SceneRecords.SHOTS.key] = {
                "version": 2,
                "fps": self.FPS,
                "shots": [
                    {"clip": "SHOT_A", "start": 0, "end": 60},
                    {"clip": "SHOT_B", "start": 90, "end": 150,
                     "description": self.SHOT_B_DESCRIPTION},
                ],
                "clips": [
                    {"name": "SHOT_A", "animation": 0, "zero_frame": 0},
                    {"name": "SHOT_B", "animation": 1, "zero_frame": 90},
                ],
                "default_clip": "SHOT_A",
            }
            edit.dirty = True

        def issues(server, page):
            return {
                "status": page.eval_on_selector("#status", "el => el.textContent"),
            }

        found = self._load(path, probe=self._sequence_probe(), then=issues)

        self.assertEqual(found["errors"], [])
        self.assertIs(found["selected"], False, "no shots were read")
        self.assertEqual(found["labels"], ["SHOT_A", "SHOT_B"], "its clips by name")
        self.assertIsNone(found["single"]["description"])
        self.assertEqual(found["single"]["clip"]["fps"], 0, "no rate read")

    # ------------------------------------------------- recording a clip
    # The page's transport can play one shot or the whole sequence; these are
    # the tests that it can also WRITE what it plays, at the scene's frame
    # rate (the record's; the prompt's for a file that states none) rather
    # than at whatever rate the device managed.

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_recording_the_selected_shot_writes_that_shots_frames(self):
        """At the scene's rate the record states, with no rate asked: the
        prompt only asks it of a file that states none. Fixed: 2026-11-05
        (the prompt asked every file)."""
        found, movie = self._record("SHOT_B")

        # SHOT_B is two seconds; at the record's 30 fps, frames 0-60 of its
        # own: 61 frames. Not the sequence's four seconds, and not the two
        # seconds' worth of frames a count that forgot its far bound would
        # produce.
        self.assertIs(found["rateAsked"], False, "the file states its rate")
        self.assertEqual(found["clip"]["duration"], 2)
        self.assertTrue(movie.is_file() and movie.stat().st_size > 0)
        self._assert_not_blank(movie)
        self.assertIn("SHOT_B", movie.name)
        self.assertIn("61 frames", found["status"])
        self.assertAlmostEqual(
            ptk.VidUtils.get_video_frame_rate(str(movie)), self.FPS, places=1
        )

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_recording_the_full_sequence_writes_every_clip_in_turn(self):
        """The movie is the clips in turn: two two-second shots of 61 frames
        each, every frame of both -- 122, the cut's held frame SHOT_A's last."""
        found, movie = self._record("FULL SEQUENCE")

        self.assertAlmostEqual(found["clip"]["duration"], 4 + 1 / self.FPS, places=6)
        self.assertTrue(movie.is_file() and movie.stat().st_size > 0)
        self._assert_not_blank(movie)
        self.assertIn("122 frames", found["status"])

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_a_clip_with_no_length_records_its_one_frame(self):
        """A shot that holds still bakes no curve: its clip is 0 s long, and a
        playblast of it is the one pose it holds -- one frame, as before one
        take per shot. Fixed: 2026-11-05 (the rewrite refused it)."""
        found, movie = self._record("SHOT_C", empty_tail=True)

        self.assertEqual(found["clip"]["duration"], 0)
        self.assertIn("1 frames", found["status"])
        self.assertTrue(movie.is_file() and movie.stat().st_size > 0)

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_a_file_that_states_no_rate_is_asked_one_not_given_the_keys(self):
        """An older or a foreign GLB states no rate. A clip keyed every other
        frame (key reduction) is still two seconds of animation; the page
        measured its rate off the key spacing -- 15 fps here -- and recorded
        31 frames at 15. The rate is asked instead, a prompt choice with a
        stated default (``DEFAULT_RATE``, 24): 49 frames, a 24 fps movie.
        Added: 2026-11-05."""
        found, movie = self._record("SHOT_B", fps=15, stated=False)

        self.assertIs(found["rateAsked"], True, "the file states no rate")
        self.assertIn("49 frames", found["status"])
        self.assertAlmostEqual(
            ptk.VidUtils.get_video_frame_rate(str(movie)), 24, places=1
        )

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_recording_falls_back_when_the_browser_has_no_workers(self):
        """Frames compress on worker threads, and a browser without them still
        records -- more slowly, and to the same movie.

        The fallback is a second encoder implementation that never runs on any
        browser this suite otherwise drives, so without this it would be code
        nothing executes until it is someone's only path.
        """
        found, movie = self._record("SHOT_B", probe=self._no_worker_probe())

        # Frames arrived with no Worker in the page, so the main-thread encoder
        # is the only thing that can have produced them.
        self.assertEqual(found["workerType"], "undefined")
        self.assertIn("61 frames", found["status"])
        self.assertTrue(movie.is_file() and movie.stat().st_size > 0)
        self._assert_not_blank(movie)

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_burn_in_draws_the_shot_name_and_time_into_the_movie(self):
        """Opt-in scene data lands in the PIXELS, not merely in the filename.

        Recorded twice, and the bottom of the frame is compared: everything
        else about the two runs is identical, so a difference there is the
        burn-in and nothing else.
        """
        _, plain = self._record("SHOT_B")
        _, stamped = self._record("SHOT_B", burn_in=True)

        before = self._bottom_strips(plain, 2)
        after = self._bottom_strips(stamped, 2)
        self.assertEqual(len(before[0]), len(after[0]), "frames differ in size")
        changed = sum(1 for a, b in zip(before[0], after[0]) if abs(a - b) > 40)
        self.assertGreater(
            changed,
            200,
            "the burn-in run is indistinguishable from the plain one at the "
            "foot of the frame -- nothing was drawn into the movie",
        )

        # ADJACENT frames, which is the pair that matters. The capture loop
        # issues as many frames per tick as the encoder has room for, so several
        # frames are annotated between one animation frame and the next; if the
        # canvas they are drawn on were reused before its snapshot was taken,
        # they would all carry the LAST one's stamp. Comparing distant frames
        # cannot see that -- they land in different ticks and differ either way.
        moved = sum(1 for a, b in zip(after[0], after[1]) if abs(a - b) > 40)
        self.assertGreater(
            moved,
            80,
            "consecutive frames carry the same burn-in -- the counter is not "
            "advancing per frame, so frames share a stale annotation",
        )

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_burn_in_draws_the_shot_description_into_the_movie(self):
        """The note the DCC's Shots panel carries is the half of a shot record
        a reviewer watching the movie cannot otherwise see -- so it has to
        reach the PIXELS, not merely the page."""
        _, plain = self._record("SHOT_B", described=True)
        _, noted = self._record("SHOT_B", describe=True, described=True)

        before = self._bottom_strips(plain, 1)[0]
        after = self._bottom_strips(noted, 1)[0]
        self.assertEqual(len(before), len(after), "frames differ in size")
        changed = sum(1 for a, b in zip(before, after) if abs(a - b) > 40)
        self.assertGreater(
            changed,
            200,
            "the described run is indistinguishable from the plain one at the "
            "foot of the frame -- the shot description was not drawn",
        )

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_a_shot_with_no_description_records_without_one(self):
        """Most shots carry no note, and asking for the description on one that
        has none must leave the frame alone rather than draw a blank line or a
        placeholder into it.

        The pair with the test above is what makes either meaningful: the same
        option, the same fixture, and the only difference is whether the shot
        the page is on states a description. SHOT_A states none.
        """
        _, plain = self._record("SHOT_A", described=True)
        _, asked = self._record("SHOT_A", describe=True, described=True)

        before = self._bottom_strips(plain, 1)[0]
        after = self._bottom_strips(asked, 1)[0]
        changed = sum(1 for a, b in zip(before, after) if abs(a - b) > 40)
        self.assertLess(
            changed,
            50,
            "asking for a description on a shot that states none drew "
            "something into the frame anyway",
        )

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_a_description_wider_than_the_frame_is_elided(self):
        """A shot description is prose, so it can be longer than the frame --
        and a canvas CLIPS text rather than refusing it, so an untrimmed one
        runs to the last column and reads as a corrupted burn-in.

        Measured at the far right of the strip, past the inset every burn-in
        line is drawn within: ink there is text that overran.
        """
        _, plain = self._record("SHOT_B", described=True)
        _, long = self._record("SHOT_B", describe=True, described=self.LONG_DESCRIPTION)

        before = self._bottom_strips(plain, 1, crop=self.FAR_RIGHT_CROP)[0]
        after = self._bottom_strips(long, 1, crop=self.FAR_RIGHT_CROP)[0]
        self.assertEqual(len(before), len(after), "frames differ in size")
        changed = sum(1 for a, b in zip(before, after) if abs(a - b) > 40)
        self.assertLess(
            changed,
            30,
            "the description reached the far edge of the frame -- it was "
            "clipped by the canvas rather than elided",
        )

    def test_the_export_prompt_can_be_cancelled_without_recording(self):
        """Pressing the button asks before it writes, and the answer 'no' has
        to be a real one: a prompt that records anyway is worse than no prompt,
        because the burn-in it was asked about is already in the file."""
        glb = self._shots_only_glb()
        beside = os.path.dirname(glb)
        before = set(os.listdir(beside))

        def drive(server, page):
            self._press(page, "Export", "Playblast")
            page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
            page.click("#dialogCancel")
            page.wait_for_selector("#dialog", state="hidden", timeout=30_000)
            return {
                "button": page.eval_on_selector(
                    "#menus .menu[data-category='Export'] "
                    ".item:has-text('Playblast') .label",
                    "el => el.textContent",
                ),
                "badge": page.eval_on_selector(
                    "#categories button[data-category='Export']",
                    "el => el.textContent",
                ),
            }

        found = self._load(glb, probe=self._record_probe(), then=drive)

        self.assertEqual(found["errors"], [])
        # The item is the recording's own progress readout, so it saying
        # anything else is this having started one -- and the bar's Export
        # button, which carries a running job's badge.
        self.assertEqual(found["button"], "Playblast…")
        self.assertEqual(found["badge"], "Export")
        self.assertEqual(
            [n for n in set(os.listdir(beside)) - before if n.endswith(".mp4")],
            [],
            "a cancelled prompt wrote a movie anyway",
        )

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_a_still_saved_during_an_encode_leaves_the_encodes_badge(self):
        """REGRESSION (2026-10-04): the still and the playblast share the bar's
        Export button, and each cleared its badge outright -- a still saved
        while a recording encoded took "encoding" off the bar with the encode
        still running. Each job now clears its own, and the button shows the
        newest badge standing. The encode is held at the server (its finish
        waits) so the still lands inside it, whatever the machine's speed."""
        badge = "#categories button[data-category='Export']"
        status = (
            "(pattern) => new RegExp(pattern).test("
            "document.getElementById('status').textContent)"
        )
        release = threading.Event()

        def drive(server, page):
            finish = server.finish_playblast

            def held(**kwargs):
                release.wait(120)
                return finish(**kwargs)

            server.finish_playblast = held
            try:
                page.evaluate("(name) => window.__select(name)", "SHOT_B")
                self._press(page, "Export", "Playblast")
                page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
                page.select_option(
                    "#dialogFields label:has-text('Quality') select", "draft"
                )
                page.click("#dialogConfirm")
                page.wait_for_function(
                    "(sel) => document.querySelector(sel).textContent"
                    " === 'Export · encoding'",
                    arg=badge,
                    timeout=300_000,
                )
                self._press(page, "Export", "Image")
                page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
                page.click("#dialogConfirm")
                page.wait_for_function(
                    status, arg="image (saved|export failed)", timeout=120_000
                )
                still = page.eval_on_selector("#status", "el => el.textContent")
                during = page.eval_on_selector(badge, "el => el.textContent")
            finally:
                release.set()
            page.wait_for_function(
                status, arg="playblast (saved|failed)", timeout=300_000
            )
            return {
                "still": still,
                "during": during,
                "movie": page.eval_on_selector("#status", "el => el.textContent"),
                "after": page.eval_on_selector(badge, "el => el.textContent"),
            }

        found = self._load(
            self._shots_only_glb(),
            probe=self._record_probe(),
            then=drive,
            scripts=["snapshot"],
        )

        self.assertEqual(found["errors"], [])
        self.assertIn("image saved", found["still"])
        self.assertEqual(found["during"], "Export · encoding", "the still cleared it")
        self.assertIn("playblast saved", found["movie"])
        self.assertEqual(found["after"], "Export")

    def test_the_prompt_keeps_the_keyboard_off_the_page_behind_it(self):
        """Blocking the page's shortcuts did not take the keyboard whole: Tab
        still walked focus out of the prompt to the controls behind it, which
        precede it in the document -- and an arrow key on the clip picker
        changed the clip the recording takes, not the one the prompt names.
        The page behind is inert while the prompt is up, and live once it
        closes."""
        glb = self._shots_only_glb()
        picker = "() => document.getElementById('clipSelect').selectedIndex"
        outside = (
            "() => { const a = document.activeElement;"
            " return a && a !== document.body"
            " && !document.getElementById('dialog').contains(a)"
            " ? a.id || a.tagName : null; }"
        )

        def drive(server, page):
            before = page.evaluate(picker)
            self._press(page, "Export", "Playblast")
            page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
            escaped = []
            # Backwards, past the prompt's own controls and twice over the bar
            # and the transport, pressing the key that moves a picker each time.
            for _ in range(24):
                page.keyboard.press("Shift+Tab")
                where = page.evaluate(outside)
                if where:
                    escaped.append(where)
                page.keyboard.press("ArrowDown")
            after = page.evaluate(picker)
            page.keyboard.press("Escape")
            page.wait_for_selector("#dialog", state="hidden", timeout=30_000)
            live = page.eval_on_selector(
                "#clipSelect",
                "s => { s.focus(); return document.activeElement === s; }",
            )
            return {"escaped": escaped, "before": before, "after": after, "live": live}

        found = self._load(glb, probe=self._record_probe(), then=drive)

        self.assertEqual(found["errors"], [])
        self.assertEqual(
            found["escaped"], [], "focus left the prompt for the page behind it"
        )
        self.assertEqual(
            found["after"],
            found["before"],
            "a key pressed in the prompt changed the clip behind it",
        )
        self.assertTrue(found["live"], "the page stayed inert after the prompt closed")

    @unittest.skipUnless(
        ptk.VidUtils.resolve_ffmpeg(required=False), "needs ffmpeg on PATH"
    )
    def test_the_quality_preset_sets_the_size_the_shot_is_rendered_at(self):
        """Draft keeps the old 1280 px frame; the default (High) is a 2560 px
        RENDER -- the headless view is smaller than that, so an upscaled
        capture would pass a size check while adding no detail. The pixel
        ratio the recording raised has to be back once it is done."""
        import cv2

        def long_edge(movie):
            capture = cv2.VideoCapture(str(movie))
            try:
                return max(
                    int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                    int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                )
            finally:
                capture.release()

        draft_found, draft = self._record("SHOT_B", preset="draft")
        high_found, high = self._record("SHOT_B")

        self.assertLess(
            high_found["viewEdge"], 2560, "the view must be smaller than High"
        )
        self.assertEqual(long_edge(draft), 1280)
        self.assertEqual(long_edge(high), 2560)
        for found in (draft_found, high_found):
            self.assertEqual(
                found["pixelRatio"],
                found["pagePixelRatio"],
                "the raised ratio was kept",
            )
        # The status names what was written, so a reviewer can see the size
        # without opening the file.
        self.assertIn("2560×", high_found["status"])
        self._assert_not_blank(high)

    #: The bottom 15% of the frame, full width -- where the burn-in is drawn.
    BOTTOM_CROP = "crop=iw:trunc(ih*0.15):0:ih-trunc(ih*0.15)"

    #: The last 1% of that strip: OUTSIDE the burn-in's own inset, which is
    #: 0.75 of the text size -- and the text scales with the frame, so the
    #: inset holds its share of the width at every preset (35px of 2560 at the
    #: default High preset's 1440p capture, 17px of 1280 at Draft's 720p) and
    #: text reaches ~98.6% at the most. Nothing the burn-in draws may light this
    #: band up -- text that lands here ran off the frame instead of being elided.
    FAR_RIGHT_CROP = (
        "crop=trunc(iw*0.01):trunc(ih*0.15):iw-trunc(iw*0.01):ih-trunc(ih*0.15)"
    )

    def _bottom_strips(self, movie, count, crop=None):
        """The bottom 15% of the first *count* frames, as 8-bit luminance.

        *crop* narrows that to a band (see the CROP constants above).

        Decoded in ONE pass and split, rather than seeking per frame: adjacent
        frames are the interesting pair here, and `-ss` cannot address them
        reliably at that spacing.
        """
        ffmpeg = ptk.VidUtils.resolve_ffmpeg(required=True)
        raw = pathlib.Path(self.temp.path(extension=".gray"))
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(movie),
                "-frames:v",
                str(count),
                "-vf",
                crop or self.BOTTOM_CROP,
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                str(raw),
            ],
            check=True,
        )
        data = raw.read_bytes()
        self.assertEqual(len(data) % count, 0, "raw frames are not equal-sized")
        size = len(data) // count
        return [data[i * size : (i + 1) * size] for i in range(count)]

    def _record(
        self,
        clip_name,
        probe=None,
        burn_in=False,
        describe=False,
        described=False,
        preset=None,
        rate=None,
        fps=None,
        empty_tail=False,
        stated=True,
    ):
        """Select *clip_name* in the real page, press Export Playblast, answer
        the options prompt, and return the findings plus the movie it wrote.

        *burn_in* and *describe* tick the prompt's two boxes -- driven as a user
        drives them (a click on the label), not by reaching into the script's
        state, so the prompt itself is under test on every recording run.
        *described* builds the fixture with a shot description to burn in.
        *preset* picks a Quality preset by key; None leaves the default.
        *rate* picks the prompt's Frame rate (its value, a string); None leaves
        the default. *fps* keys the fixture's clips at that rate (default
        :attr:`FPS`). *empty_tail* adds SHOT_C, a shot whose clip holds no
        curve; *stated* ``False`` builds a file whose record states no rate
        (:meth:`_shots_glb`). The findings say whether the prompt asked a
        rate (``rateAsked``).

        A FRESH fixture per call, so two recordings of the same clip land in
        different directories: the movie is named after the clip, and a second
        one beside the first would overwrite it and leave this looking for a
        file that was never new.
        """
        glb = self._shots_glb(
            described=described, fps=fps, empty_tail=empty_tail, stated=stated
        )
        # The movie lands beside the file that was published; the test looks for
        # it the way its user would, rather than being handed the path.
        beside = os.path.dirname(glb)
        before = set(os.listdir(beside))

        def drive(server, page):
            selection = page.evaluate("(name) => window.__select(name)", clip_name)
            # The page's OWN ratio, read before a recording can raise it rather
            # than re-derived from how the page happens to set it, so the
            # restore check holds whatever the runner's display and clamp.
            page_ratio = page.evaluate("() => window.__pixelRatio()")
            self._press(page, "Export", "Playblast")
            page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
            rate_asked = (
                page.locator("#dialogFields label:has-text('Frame rate')").count() > 0
            )
            if burn_in:
                page.click("#dialogFields label:has-text('shot name')")
            if describe:
                page.click("#dialogFields label:has-text('shot description')")
            if preset is not None:
                page.select_option(
                    "#dialogFields label:has-text('Quality') select", preset
                )
            if rate is not None:
                page.select_option(
                    "#dialogFields label:has-text('Frame rate') select", rate
                )
            page.click("#dialogConfirm")
            # The status line is the page's own completion signal, and waiting
            # on it rather than on a file appearing is what makes a failure read
            # as "the page said why" instead of as a timeout.
            page.wait_for_function(
                "() => /playblast (saved|failed)/.test("
                "document.getElementById('status').textContent)",
                timeout=300_000,
            )
            return {
                "clip": selection["clip"],
                "selected": selection["ok"],
                "status": page.eval_on_selector("#status", "el => el.textContent"),
                "rateAsked": rate_asked,
                "pixelRatio": page.evaluate("() => window.__pixelRatio()"),
                "pagePixelRatio": page_ratio,
                "viewEdge": page.evaluate(
                    "(ratio) => Math.max(innerWidth, innerHeight) * ratio", page_ratio
                ),
            }

        found = self._load(glb, probe=probe or self._record_probe(), then=drive)
        self.assertEqual(found["errors"], [])
        self.assertTrue(found["selected"], f"{clip_name} was not selectable")
        self.assertIn("saved", found["status"], found["status"])
        new = [n for n in set(os.listdir(beside)) - before if n.endswith(".mp4")]
        self.assertEqual(len(new), 1, f"expected one movie, got {new}")
        return found, pathlib.Path(beside, new[0])

    def _assert_not_blank(self, movie):
        """The recorded movie must contain the SCENE, not an empty canvas.

        A capture that snapshots the WebGL canvas one task too late reads a
        drawing buffer the browser has already composited away: every frame
        comes back blank, the recording succeeds, the file is written, and
        nothing about its size or duration says anything is wrong. This is the
        assertion that fails instead -- it decodes a frame and looks at it.
        """
        # required=True: every caller is already gated on ffmpeg being present,
        # so an absent one is a broken test rather than a skip -- and it says so
        # here instead of putting None into an argv.
        ffmpeg = ptk.VidUtils.resolve_ffmpeg(required=True)
        raw = pathlib.Path(self.temp.path(extension=".gray"))
        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(movie),
                "-frames:v",
                "1",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                str(raw),
            ],
            check=True,
        )
        pixels = raw.read_bytes()
        self.assertTrue(pixels, f"no frame could be decoded from {movie.name}")
        # A blank frame is one value everywhere. The fixture is a lit model on a
        # dark background, so a real one covers a wide range.
        self.assertGreater(
            max(pixels) - min(pixels),
            8,
            f"{movie.name} decodes to a near-uniform frame -- the capture "
            "recorded an empty canvas, not the scene",
        )

    def _no_worker_probe(self):
        path = self.temp.path(extension=".js")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(NO_WORKER_PROBE)
        return path

    def _record_probe(self):
        path = self.temp.path(extension=".js")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(RECORD_PROBE)
        return path

    def _sequence_probe(self):
        path = self.temp.path(extension=".js")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(SEQUENCE_PROBE)
        return path

    #: The HDR divisor `apply_glb_lightmaps` records as `intensity`, chosen so
    #: the page's arithmetic is checkable rather than merely present.
    BAKE_VALUE = 4.0

    #: A 1x1 PNG, for a fixture that needs a texture the loader will decode.
    PIXEL_PNG = (
        "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4"
        "2mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )

    def _lightmapped_glb(
        self,
        normal_map=False,
        bake_value=None,
        pbr=None,
        environment=None,
        baked_reflections=None,
        probe=None,
        probe_intensity=None,
        highlights=None,
        occlusion=False,
        exposure=None,
        radiance=False,
    ):
        """A GLB whose material wears a BAKED map, built by the real applier.

        Hand-writing `data_export.lightmaps` would test the page against a
        fixture rather than against the pipeline, and the whole point of these
        assertions is that the two agree. So the record rides the
        `data_export` carrier exactly as an FBX delivers it and
        `apply_glb_lightmaps` carries it and its files, as the viewer reads
        them.

        *exposure* publishes the renderer's ``toneMappingExposure``.
        *occlusion* gives the material an authored occlusion map of its own
        (UV set 0, a stock pixel). *normal_map* also gives the material a normal map, which is what
        turns on the page's bake-relief shader patch: True for a stock pixel,
        or a data URI for a texel of the test's own (`normal_texel_png`).
        *bake_value* is the
        bake's irradiance (default `BAKE_VALUE`); *pbr* a
        `pbrMetallicRoughness` block for the material, which otherwise takes
        glTF's defaults -- a ROUGH METAL, which no lightmap can light, so a
        pixel test says what it wants. *environment* publishes that
        environment intensity in the file's own rendering policy, the way a
        deliverable states its rig, so the page is driven through the read
        path a real GLB uses rather than by poking its materials; and
        *baked_reflections* the level a baked material reflects it at
        (``lightmappedMaterials.envMapIntensity``), the export's choice.
        *probe* gives the bake a reflection probe, as a host's bake records
        one: ``{"image": float (h, w, 3) RGB radiance in the probe's
        equirectangular layout, "position": [x, y, z], "box": [[min], [max]]
        or None}``, in meters; *probe_intensity* publishes
        the level it plays at (``environment.probeIntensity``). *highlights*
        gives that probe highlight copies as the export ships them
        (``probe.highlights``: each a COMPLETE copy riding as the view of its
        name, for the nodes it lists): ``[{"image": float (h, w, 3) RGB layer,
        "materials": [names]}]`` -- each copy the probe box-filtered to the
        layer's size plus the layer (``_Highlights._complete_copy``), for the
        nodes wearing those materials. *radiance* ships the probe and its
        copies as a file written before 2026-12-05 states them: Radiance RGBE
        (``GLB_MEDIA.radiance``), which the page still decodes; otherwise
        OpenEXR, as the export writes them now.
        """
        import cv2
        import numpy as np

        exr_dir = self.temp.dir_path()
        exr = os.path.join(exr_dir, "room_Lightmap.exr")
        if bake_value is None:
            bake_value = self.BAKE_VALUE
        cv2.imwrite(exr, np.full((8, 8, 3), bake_value, dtype=np.float32))
        if probe is not None:
            image = np.asarray(probe["image"], dtype=np.float32)
            cv2.imwrite(os.path.join(exr_dir, "room_Probe.exr"), image[..., ::-1])

        manifest = {
            # Load-bearing: the reader reads the record's declared version
            # alone, an absent or other one refused -- so a fixture without it
            # binds nothing and every assertion below would pass vacuously.
            # That is what the `bound` check catches.
            "version": ptk.SceneRecords.LIGHTMAPS.version,
            "objects": [
                {
                    "name": "room",
                    "map": "room_Lightmap.exr",
                    "scaleOffset": [1.0, 1.0, 0.0, 0.0],
                    "hierarchy": [],
                }
            ],
        }
        if probe is not None:
            manifest["probe"] = {
                "map": "room_Probe.exr",
                "position": list(probe["position"]),
                # The record states a box as {min, max}; a host's [min, max].
                "box": ptk.LightmapRecord.box(probe["box"]),
            }
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0, 1]}],
            "scene": 0,
            "nodes": [
                {"name": "room", "mesh": 0},
                {
                    "name": "data_export",
                    "extras": {
                        "fromFBX": {
                            "userProperties": {
                                "lightmaps": {
                                    "type": "eFbxString",
                                    "value": json.dumps(manifest),
                                }
                            }
                        }
                    },
                },
            ],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {
                                "POSITION": 1,
                                "TEXCOORD_0": 3,
                                "TEXCOORD_1": 3,
                            },
                            "material": 0,
                        }
                    ]
                }
            ],
            "materials": [{"name": "room_MAT"}],
        }
        if pbr:
            gltf["materials"][0]["pbrMetallicRoughness"] = dict(pbr)
        if normal_map:
            uri = normal_map if isinstance(normal_map, str) else self.PIXEL_PNG
            gltf["images"] = [{"name": "room_N", "uri": uri}]
            gltf["textures"] = [{"source": 0}]
            gltf["materials"][0]["normalTexture"] = {"index": 0}
        if occlusion:
            images = gltf.setdefault("images", [])
            textures = gltf.setdefault("textures", [])
            images.append({"name": "room_AO", "uri": self.PIXEL_PNG})
            textures.append({"source": len(images) - 1})
            gltf["materials"][0]["occlusionTexture"] = {"index": len(textures) - 1}
        rendering = {}
        if environment is not None:
            rendering["environment"] = {"intensity": environment}
        if probe_intensity is not None:
            rendering.setdefault("environment", {})["probeIntensity"] = probe_intensity
        if baked_reflections is not None:
            rendering["lightmappedMaterials"] = {"envMapIntensity": baked_reflections}
        if exposure is not None:
            rendering["renderer"] = {"toneMappingExposure": exposure}
        if rendering:
            spec = ptk.SceneRecords.RENDERING
            gltf["extras"] = {spec.key: dict(rendering, version=spec.version)}
        path = self._write(gltf, uvs=True)
        media = ptk.SceneRecords.GLB_MEDIA
        encode, stated = ptk.ImgUtils.encode_hdr_exr_pixels, media.exr
        codec = None
        if radiance:
            # The pass as it encoded a probe before: Radiance bytes.
            encode, stated = ptk.ImgUtils.encode_hdr_radiance_pixels, media.radiance
            codec = types.SimpleNamespace(
                encode_hdr_for_web=ptk.ImgUtils.encode_hdr_for_web,
                encode_hdr_exr=ptk.ImgUtils.encode_hdr_radiance,
            )
        bound = ptk.MeshConvert.apply_glb_lightmaps(path, search_dirs=[exr_dir], hdr_codec=codec)
        # A fixture that silently bound nothing would make every assertion
        # below vacuous, and they would all still pass.
        self.assertTrue(bound, "the fixture itself must carry a bound lightmap")
        if radiance and probe is not None:
            with ptk.MeshConvert.open_glb(path) as edit:
                view = edit.gltf["bufferViews"][media.view(edit.gltf, "room_Probe.exr")]
                view["extras"] = media.extras(stated)
                edit.dirty = True
        if highlights:
            from pythontk.file_utils.mesh_convert._highlights import _Highlights

            raw = np.asarray(probe["image"], dtype=np.float32)
            with ptk.MeshConvert.open_glb(path) as edit:
                copies = []
                for n, layer in enumerate(highlights, 1):
                    image = _Highlights._complete_copy(
                        raw, np.asarray(layer["image"], dtype=np.float32)
                    )
                    name = f"room_Probe_Highlight{n}.exr"
                    (view,) = ptk.MeshConvert._append_bin_views(edit, [encode(image)])
                    edit.gltf["bufferViews"][view].update(
                        {media.name: name, "extras": media.extras(stated)}
                    )
                    worn = set(layer["materials"])
                    objects = [
                        {"name": node["name"], "hierarchy": [node["name"]]}
                        for node in edit.gltf["nodes"]
                        if "mesh" in node
                        and any(
                            edit.gltf["materials"][p["material"]]["name"] in worn
                            for p in edit.gltf["meshes"][node["mesh"]]["primitives"]
                        )
                    ]
                    copies.append({"map": name, "objects": objects})
                record = edit.gltf["extras"][ptk.SceneRecords.LIGHTMAPS.key]
                record["probe"]["highlights"] = copies
                point_gltf(edit.gltf)
                edit.dirty = True
        return path

    def _baked_room_glb(self, objects, maps=None):
        """A room of several objects, baked by the real applier.

        *objects* are ``(name, material indices, map[, rect])``: one mesh node
        per object with one primitive per material, *map* the EXR its bake
        names (``None``: never baked) and *rect* its atlas ``scaleOffset``;
        *maps* ``{file name: value}`` further constant maps beside the room's.
        The bake is stated as a finished file states it: the record, carried
        by the applier with each map it lights as the view of its name -- no
        per-object ``lightmapInfo`` marker, which a finished file no longer
        carries. The page tells what the bake lit from the record.
        """
        import cv2
        import numpy as np

        exr_dir = self.temp.dir_path()
        for name, value in {"room_Lightmap.exr": self.BAKE_VALUE, **(maps or {})}.items():
            cv2.imwrite(
                os.path.join(exr_dir, name), np.full((8, 8, 3), value, dtype=np.float32)
            )
        attrs = {"POSITION": 1, "TEXCOORD_0": 3, "TEXCOORD_1": 3}
        entries, nodes, meshes = [], [], []
        for name, materials, lightmap, *rect in objects:
            node = {"name": name, "mesh": len(meshes)}
            meshes.append(
                {
                    "primitives": [
                        {"attributes": dict(attrs), "material": m} for m in materials
                    ]
                }
            )
            if lightmap:
                entries.append(
                    {
                        "name": name,
                        "map": lightmap,
                        "scaleOffset": rect[0] if rect else [1.0, 1.0, 0.0, 0.0],
                        "hierarchy": [],
                    }
                )
            nodes.append(node)
        manifest = {"version": ptk.SceneRecords.LIGHTMAPS.version, "objects": entries}
        nodes.append(
            {
                "name": "data_export",
                "extras": {
                    "fromFBX": {
                        "userProperties": {
                            "lightmaps": {
                                "type": "eFbxString",
                                "value": json.dumps(manifest),
                            }
                        }
                    }
                },
            }
        )
        count = 1 + max(m for _name, materials, *_rest in objects for m in materials)
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": list(range(len(nodes)))}],
            "scene": 0,
            "nodes": nodes,
            "meshes": meshes,
            "materials": [{"name": f"mat{i}"} for i in range(count)],
        }
        path = self._write(gltf, uvs=True)
        ptk.MeshConvert.apply_glb_lightmaps(path, search_dirs=[exr_dir])
        return path

    def _write(self, gltf, uvs=False, fps=None):
        """A minimal but VALID binary glTF: JSON chunk plus a real BIN chunk.

        The page runs a real GLTFLoader, so a fixture the loader rejects tests
        the fixture rather than the viewer -- hence actual position/time buffers
        rather than dangling accessor indices.

        The one clip curve rises y = t over two seconds. *fps* keys it on every
        frame at that rate, as the converter keys a baked take; ``None`` keys
        it at 0, 1 and 2 s.
        """
        positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        keys = (
            [0.0, 1.0, 2.0]
            if fps is None
            else [i / float(fps) for i in range(int(round(2 * fps)) + 1)]
        )
        times = struct.pack(f"<{len(keys)}f", *keys)
        translations = struct.pack(
            f"<{3 * len(keys)}f", *(v for t in keys for v in (0.0, t, 0.0))
        )
        texcoords = struct.pack("<6f", 0, 0, 1, 0, 0, 1)
        blob = times + positions + translations + (texcoords if uvs else b"")
        gltf["buffers"] = [{"byteLength": len(blob)}]
        gltf["bufferViews"] = [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(times)},
            {"buffer": 0, "byteOffset": len(times), "byteLength": len(positions)},
            {
                "buffer": 0,
                "byteOffset": len(times) + len(positions),
                "byteLength": len(translations),
            },
        ]
        if uvs:
            gltf["bufferViews"].append(
                {
                    "buffer": 0,
                    "byteOffset": len(times) + len(positions) + len(translations),
                    "byteLength": len(texcoords),
                }
            )
        gltf["accessors"] = [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(keys),
                "type": "SCALAR",
                "min": [0.0],
                "max": [2.0],
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": 3,
                "type": "VEC3",
                "min": [0, 0, 0],
                "max": [1, 1, 0],
            },
            {"bufferView": 2, "componentType": 5126, "count": len(keys), "type": "VEC3"},
        ]
        if uvs:
            gltf["accessors"].append(
                {"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}
            )
        # The records a fixture states in the root extras ride the
        # data_export node, as a delivered GLB holds them (glb_dump): the
        # root is a past version's place, which the page refuses. Each points at
        # the fixture's nodes by the ids they carry, as an export's do.
        json_bytes = json.dumps(ptk.SceneRecords.glb_dump(point_gltf(gltf))).encode("utf-8")
        json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
        blob += b"\0" * ((4 - len(blob) % 4) % 4)
        total = 12 + 8 + len(json_bytes) + 8 + len(blob)
        # Its own tracked folder: a still or a recording the page writes
        # BESIDE the deliverable lands in there and goes with cleanup(), and
        # a before/after listing of it sees nothing another process wrote.
        out = os.path.join(self.temp.dir_path(), "fixture.glb")
        with open(out, "wb") as fh:
            fh.write(struct.pack("<4sII", b"glTF", 2, total))
            fh.write(struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes)
            fh.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
        return out

    # ------------------------------------------------- exporting a still
    # The page's Export Image: the view it is showing, rendered at the size the
    # prompt asks for and written beside the deliverable. What these check is
    # the PICTURE -- a readback one task too late saves an empty canvas, and
    # nothing about the file's existence or size says so.

    def test_export_image_saves_the_view_beside_the_deliverable(self):
        """At the default (High) size, which the headless view is smaller than
        -- so a 2560 px file is a raised-ratio RENDER, not an upscale, and the
        raised ratio has to be back once the still is taken."""
        import cv2

        found, image = self._export_image()

        self.assertLess(found["viewEdge"], 2560, "the view must be smaller than High")
        self.assertEqual(image.name, f"{found['stem']}_view_001.png")
        pixels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(max(pixels.shape), 2560)
        self._assert_still_not_blank(pixels, image)
        self.assertEqual(found["pixelRatio"], found["pagePixelRatio"], "ratio kept")
        # The status names what was written, so the reviewer need not go look.
        self.assertIn(image.name, found["status"])
        self.assertIn("2560×", found["status"])

    def test_as_shown_saves_the_drawing_buffer_unscaled(self):
        import cv2

        found, image = self._export_image(preset="view")

        pixels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(
            (pixels.shape[1], pixels.shape[0]), tuple(found["canvas"]), "resized"
        )
        self._assert_still_not_blank(pixels, image)

    def test_the_image_prompt_can_be_cancelled_without_saving(self):
        glb = self._shots_only_glb()
        beside = os.path.dirname(glb)
        before = set(os.listdir(beside))

        def drive(server, page):
            self._press(page, "Export", "Image")
            page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
            page.click("#dialogCancel")
            page.wait_for_selector("#dialog", state="hidden", timeout=30_000)

        found = self._load(
            glb, probe=self._record_probe(), then=drive, scripts=["snapshot"]
        )

        self.assertEqual(found["errors"], [])
        self.assertEqual(
            [n for n in set(os.listdir(beside)) - before if n.endswith(".png")],
            [],
            "a cancelled prompt saved an image anyway",
        )

    def test_a_scene_push_still_is_downloaded_by_the_page(self):
        """With no file on disk to sit beside, the serve root holds the still
        and the page's download is the only copy that outlives the session.

        Under BOTH spellings of the loopback host. A browser honors an
        anchor's `download` only on the page's own origin, and the page is as
        validly open at localhost as at 127.0.0.1 -- so a link spelled the
        server's way navigated a localhost tab to the bare PNG, replacing the
        preview, instead of saving it.
        """
        for host in ("127.0.0.1", "localhost"):
            with self.subTest(host=host):
                glb = self._shots_only_glb()

                def drive(server, page, glb=glb):
                    # What a scene push looks like from here: the published
                    # file is the bridge's scratch, and is gone by the time
                    # anyone presses a button.
                    os.remove(glb)
                    self._press(page, "Export", "Image")
                    page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
                    with page.expect_download(timeout=60_000) as download:
                        page.click("#dialogConfirm")
                    path = pathlib.Path(self.temp.path(extension=".png"))
                    download.value.save_as(str(path))
                    return {
                        "downloaded": download.value.suggested_filename,
                        "saved": str(path),
                        "still_on_page": page.evaluate("() => !!window.__probe"),
                    }

                found = self._load(
                    glb,
                    probe=self._record_probe(),
                    then=drive,
                    scripts=["snapshot"],
                    host=host,
                )

                self.assertEqual(found["errors"], [])
                self.assertTrue(found["still_on_page"], "the tab navigated away")
                # Not named after the scratch payload (a random tag): with no
                # deliverable on disk a still is a plain numbered view.
                self.assertEqual(found["downloaded"], "view_001.png")
                self.assertTrue(
                    pathlib.Path(found["saved"]).read_bytes().startswith(b"\x89PNG"),
                    "the download is not the PNG the page posted",
                )

    def _export_image(self, preset=None):
        """Press Export Image in the real page, answer the prompt, and return
        the findings plus the PNG it wrote beside the deliverable.

        *preset* picks a Size by key; None leaves the default. A fresh fixture
        per call, so a numbered still is the first in its folder.
        """
        glb = self._shots_only_glb()
        beside = os.path.dirname(glb)
        before = set(os.listdir(beside))

        def drive(server, page):
            page_ratio = page.evaluate("() => window.__pixelRatio()")
            self._press(page, "Export", "Image")
            page.wait_for_selector("#dialog:not([hidden])", timeout=30_000)
            if preset is not None:
                page.select_option(
                    "#dialogFields label:has-text('Size') select", preset
                )
            page.click("#dialogConfirm")
            page.wait_for_function(
                "() => /image (saved|export failed)/.test("
                "document.getElementById('status').textContent)",
                timeout=120_000,
            )
            return {
                "status": page.eval_on_selector("#status", "el => el.textContent"),
                "pixelRatio": page.evaluate("() => window.__pixelRatio()"),
                "pagePixelRatio": page_ratio,
                "viewEdge": page.evaluate(
                    "(ratio) => Math.max(innerWidth, innerHeight) * ratio", page_ratio
                ),
                "canvas": page.evaluate(
                    "() => { const c = document.querySelector('canvas');"
                    " return [c.width, c.height]; }"
                ),
            }

        found = self._load(
            glb, probe=self._record_probe(), then=drive, scripts=["snapshot"]
        )
        self.assertEqual(found["errors"], [])
        self.assertIn("image saved", found["status"], found["status"])
        new = [n for n in set(os.listdir(beside)) - before if n.endswith(".png")]
        self.assertEqual(len(new), 1, f"expected one image, got {new}")
        found["stem"] = pathlib.Path(glb).stem
        return found, pathlib.Path(beside, new[0])

    def _assert_still_not_blank(self, pixels, image):
        """The saved still must hold the SCENE, not an empty canvas: the
        fixture is a lit model on a dark background, so a real one covers a
        wide range and a blank readback is one value everywhere."""
        self.assertGreater(
            int(pixels.max()) - int(pixels.min()),
            8,
            f"{image.name} is near-uniform -- the capture read an empty canvas",
        )

    # ------------------------------------------------------------------ driver
    @staticmethod
    def _menu(page, category):
        """Open *category*'s menu from the bar if it is shut, as a user does;
        its dropdown's selector."""
        menu = f"#menus .menu[data-category='{category}']"
        if page.is_hidden(menu):
            page.click(f"#categories button[data-category='{category}']")
        return menu

    @classmethod
    def _press(cls, page, category, label):
        """Press the item of *category*'s menu whose text has *label*,
        opening the menu first as a user does."""
        page.click(f"{cls._menu(page, category)} .item:has-text('{label}')")

    @classmethod
    def _menu_items(cls, page, category):
        """``[label, key]`` of every item *category*'s menu offers now, in
        order -- opened to read, as a user reads it, and shut again."""
        items = page.eval_on_selector_all(
            f"{cls._menu(page, category)} .item",
            "(nodes) => nodes.map((n) => [n.querySelector('.label').textContent,"
            " n.querySelector('.key').textContent])",
        )
        page.keyboard.press("Escape")
        return items

    @classmethod
    def _open_window(cls, page, category):
        """Open *category*'s window from its menu item if it is shut; its
        selector."""
        window = f"#panels .window[data-category='{category}']"
        if page.is_hidden(window):
            page.click(f"{cls._menu(page, category)} .item.window")
        return window

    @staticmethod
    def _window_rows(page, category):
        """The text of every row cell in *category*'s window, in order."""
        return page.evaluate(
            "(category) => [...document.querySelectorAll("
            "`#panels .window[data-category='${category}'] .rows > div`)]"
            ".map((n) => n.textContent)",
            category,
        )

    def _load(
        self,
        glb,
        then_publish=None,
        probe=None,
        then=None,
        scripts=(),
        host=None,
        init=None,
        touch=False,
    ):
        """Serve *glb*, open it in the real page, return the probe's findings.

        *init* is a script the page runs before its own (a device to emulate).
        *touch* gives the page a touch screen (``page.touchscreen``).

        A list of files is published as the parts of one scene
        (``PreviewServer.publish_parts``).

        *scripts* are packaged viewer scripts to activate alongside the probe
        -- the ones a push names, as opposed to those a deliverable turns on
        by itself. *host* opens the page under another loopback spelling
        (``"localhost"``) than the server's own URL uses.

        *then_publish* publishes a SECOND version once the page is up and waits
        for the swap -- the only way to reach `disposeModel`, which frees the
        outgoing model's textures between pushes.

        *then* is the general form: ``then(server, page)`` runs once the page
        is up and may return a dict merged into the findings.

        *probe* overrides the class-wide script for tests that need to measure
        something else (the fade suite drives the playhead); it reports through
        the same ``window.__probe`` handle, so the wait below is unchanged.
        """
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        # port=0: the default is the production port, and a real preview tab
        # the user has open would poll this test server.
        server = ptk.PreviewServer(viewer=True, title="live-test", port=0)
        server.start()
        for name in scripts:
            server.add_script(name)
        server.add_script("probe", probe or self.probe)
        if isinstance(glb, (list, tuple)):
            server.publish_parts(glb)
        else:
            server.publish(glb)
        console = []
        try:
            with live_browser() as browser:
                page = browser.new_page(has_touch=touch)
                serve_cdn_from_cache(page)
                if init:
                    page.add_init_script(init)
                page.on(
                    "console",
                    lambda m: (
                        console.append(f"[{m.type}] {m.text}")
                        if m.type == "error"
                        else None
                    ),
                )
                page.on("pageerror", lambda e: console.append(f"[pageerror] {e}"))
                # What a page that never comes ready still waits on.
                pending = set()
                page.on("request", lambda r: pending.add(r.url))
                for done in ("requestfinished", "requestfailed"):
                    page.on(done, lambda r: pending.discard(r.url))
                url = server.url.replace(server.host, host) if host else server.url
                page.goto(url, wait_until="domcontentloaded", timeout=120_000)
                try:
                    page.wait_for_function(
                        "() => window.__probe && window.__probe.ready === true",
                        timeout=180_000,
                    )
                except PlaywrightTimeoutError as error:
                    raise AssertionError(
                        f"The page never came ready; pending {sorted(pending)}, "
                        f"console {console}"
                    ) from error
                if then_publish is not None:
                    # The page polls for a new version and swaps itself; waiting
                    # on the probe's OWN load counter is what makes this the
                    # second render rather than a re-read of the first.
                    server.publish(then_publish)
                    page.wait_for_function(
                        "() => window.__probe.loads >= 2", timeout=180_000
                    )
                extra = then(server, page) if then is not None else None
                found = page.evaluate("() => window.__probe")
                if extra:
                    found.update(extra)
        finally:
            server.stop()
        found["console_errors"] = console
        return found

    # ------------------------------------------------------------------- tests
    def test_a_superseded_page_reloads_itself(self):
        """The poll swaps the model but never the script running it, so a
        viewer fix reached an open tab only via F5 (2026-09-05: a highlight
        the GLB carried, a page from before the binding existed). The manifest
        now fingerprints the page; when the fingerprint changes under an open
        tab, the tab reloads and comes back ready."""

        def bump(server, page):
            stamp = page.evaluate(
                "() => performance.getEntriesByType('navigation')[0].type"
            )
            with server._lock:
                server._viewer_stamp = "0123456789ab"
            page.wait_for_function(
                "() => performance.getEntriesByType('navigation')[0].type === 'reload'"
                " && window.__probe && window.__probe.ready === true",
                timeout=120_000,
            )
            return {"navigation_before": stamp}

        found = self._load(self._animated_glb(), then=bump)

        self.assertEqual(found["navigation_before"], "navigate")
        self.assertEqual(found["errors"], [])
        self.assertEqual(found["meshes"], 1, "the reloaded page loads the model again")

    def _lod_glb(self, offset=0.0):
        """A LOD group as the pipeline ships it: ``chair`` holds
        ``chair_LOD0..2`` (fewer triangles each), stated in MSFT_lod by the real
        pass with switch heights 0.5 / 0.2 and a 0.01 cull; each level stands
        *offset* meters along x, the group at identity (a DCC's group keeps
        the transform on the mesh)."""
        from test_gltf2fbx import GltfBuilder

        b = GltfBuilder()
        nodes = []
        for level, count in enumerate((64, 16, 4)):
            positions, indices = [], []
            for k in range(count):  # a strip of thin triangles, one meter tall
                x = k / count
                base = len(positions)
                positions += [(x, 0.0, 0.0), (x + 0.5 / count, 0.0, 0.0), (x, 1.0, 0.0)]
                indices += [base, base + 1, base + 2]
            prim = {
                "attributes": {"POSITION": b.accessor(positions, "VEC3")},
                "indices": b.accessor(indices, "SCALAR", ctype=5125),
            }
            b.gltf.setdefault("meshes", []).append({"primitives": [prim]})
            nodes.append({"name": f"chair_LOD{level}", "mesh": level, "translation": [offset, 0.0, 0.0]})
        b.gltf["nodes"] = [{"name": "chair", "children": [1, 2, 3]}] + nodes
        b.gltf["scenes"] = [{"nodes": [0]}]
        b.gltf["scene"] = 0
        path = os.path.join(self.temp.dir_path(), "lods.glb")
        b.write_glb(path)
        ptk.MeshConvert.apply_glb_lods(path, heights={"chair": [0.5, 0.2, 0.01]})
        return path

    def test_a_lod_group_switches_levels_with_the_camera(self):
        """MSFT_lod (2026-11-10): three's loader draws LOD0 alone; the page
        builds a THREE.LOD from the extension, its switch distances from the
        screen heights at the field of view of the camera rendering the frame
        (a start camera or a headset sets its own), and counts the triangles
        LOD0 draws."""

        def probe_lod(server, page):
            return page.evaluate(
                """() => {
                  const api = window.__api;
                  let lod = null;
                  api.model.traverse((n) => { if (n.isLOD) lod = n; });
                  if (!lod) return { lod: null };
                  const eye = (fov, distance) => {
                    const view = new api.THREE.PerspectiveCamera(fov, 1, 0.01, 1e5);
                    view.position.set(0, 0, distance);
                    view.updateMatrixWorld();
                    return view;
                  };
                  const at = (distance) => {
                    lod.update(eye(50, distance));
                    return lod.getCurrentLevel();
                  };
                  lod.update(eye(20, 1));  // a long lens sees the object bigger
                  const narrow = lod.levels[1].distance;
                  lod.update(eye(50, 1));  // tuned to the lens the probe renders with
                  const wide = lod.levels[1].distance;
                  return {
                    lod: lod.levels.map((l) => [l.object.name || '(cull)', l.distance]),
                    near: at(0.5), mid: at(wide * 1.5), far: at(1e4),
                    narrow, wide,
                    triangles: api.specs.triangles,
                  };
                }"""
            )

        found = self._load(self._lod_glb(), then=probe_lod)
        self.assertIsNotNone(found["lod"], "no THREE.LOD built")
        names = [name for name, _ in found["lod"]]
        self.assertEqual(names, ["chair_LOD0", "chair_LOD1", "chair_LOD2", "(cull)"])
        distances = [d for _, d in found["lod"]]
        self.assertEqual(distances[0], 0)
        self.assertEqual(distances, sorted(distances))
        self.assertEqual((found["near"], found["mid"], found["far"]), (0, 1, 3))
        self.assertGreater(found["narrow"], found["wide"], "the switches follow the rendering lens")
        self.assertEqual(found["triangles"], 64, "LOD0's triangles alone")
        self.assertEqual(found["console_errors"], [])

    def test_a_lod_group_switches_by_its_distance_from_the_object(self):
        """The group node sits at identity and the levels carry the transform
        (both DCCs' groups): the switch is measured from the object, not the
        group's origin 20 m away (2026-11-10 review)."""

        def probe_offset(server, page):
            return page.evaluate(
                """() => {
                  const api = window.__api;
                  let lod = null;
                  api.model.traverse((n) => { if (n.isLOD) lod = n; });
                  if (!lod) return { lod: null };
                  // In front of the object, wherever the page placed the model
                  // (it centres it): the group's origin stays 20 m to one side.
                  api.model.updateMatrixWorld(true);
                  const centre = new api.THREE.Box3().setFromObject(lod.levels[0].object).getCenter(new api.THREE.Vector3());
                  const origin = lod.getWorldPosition(new api.THREE.Vector3());
                  const at = (distance) => {
                    const view = new api.THREE.PerspectiveCamera(50, 1, 0.01, 1e5);
                    view.position.set(centre.x, centre.y, centre.z + distance);
                    view.updateMatrixWorld();
                    lod.update(view);
                    return lod.getCurrentLevel();
                  };
                  return { lod: true, near: at(1.5), far: at(1e4), apart: origin.distanceTo(centre) };
                }"""
            )

        found = self._load(self._lod_glb(offset=20.0), then=probe_offset)
        self.assertIsNotNone(found["lod"], "no THREE.LOD built")
        self.assertGreater(found["apart"], 19.0, "the group's origin is not where the object stands")
        self.assertEqual((found["near"], found["far"]), (0, 3), "LOD0 up close, culled far away")
        self.assertEqual(found["console_errors"], [])

    def test_the_page_loads_a_model_and_mounts_its_clips(self):
        """The whole load path, executed: container, loader, scene, mixer."""
        found = self._load(self._animated_glb())

        self.assertEqual(found["errors"], [])
        self.assertEqual(found["meshes"], 1)
        self.assertEqual(found["clipCount"], 2)
        self.assertTrue(found["hasMixer"])

    def test_it_opens_on_a_clip_that_plays_and_says_which_are_empty(self):
        """A deliverable must not open on 0.00s of nothing: with no sequence
        to open on, the page opens on the first clip that has channels, and
        labels the empty one."""
        found = self._load(self._animated_glb())

        self.assertIn("MOVES", found["openedOn"])
        self.assertNotIn("empty", found["openedOn"])
        empty_label = next(lbl for lbl in found["labels"] if "HOLDS" in lbl)
        self.assertIn("empty", empty_label)

    def test_a_named_clip_is_selectable_and_an_unknown_one_is_refused(self):
        """``playClip`` is the consumer-facing contract for shot names."""
        found = self._load(self._animated_glb())

        self.assertIs(found["playedNamed"], True)
        self.assertIs(found["playedMissing"], False)

    def test_a_clean_load_logs_no_console_error(self):
        """Catches the whole class of regression a substring check cannot see.

        A JS exception, a missing viewer script, a 404 for an asset the page
        asks for -- none of which change the page's text.
        """
        found = self._load(self._animated_glb())

        self.assertEqual(found["console_errors"], [])

    def test_a_retired_block_is_said_not_left_to_read_as_a_bad_bake(self):
        """A file published before its record was renamed carries the old
        block key (``lightmap_web``) in its root extras: nothing reads it, and
        the load says so in words, as of every key of ours at the root
        (``rootIssues``) -- never a silently unlit room. Added: 2026-10-24"""
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0]}],
            "scene": 0,
            "nodes": [{"name": "cube", "mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 1}}]}],
            "extras": {"lightmap_web": {"version": 1, "lightmaps": []}},
        }
        found = self._load(self._write(gltf))

        self.assertIn(
            "the file states 'lightmap_web' in its root extras, where a GLB written before its "
            "records rode the data_export node holds them -- export the delivery again",
            found["issueLine"] or "",
        )

    # ------------------------------------------------------- the page's boot
    def test_a_script_named_with_the_asset_is_in_before_the_asset_loads(self):
        """The first manifest names the asset and the scripts together, and
        the page holds the asset until each script has registered: a small GLB
        parses in less time than an ES module takes to arrive, and a script
        that misses the first 'load' -- the only one a single push gives it --
        leaves that model untouched (the shadow rigs stood still). Driven, not
        read: the probe's module is held at the network with the asset ready,
        so the asset must not be asked for until the probe is in, and the
        probe must then be told of the first model. Mutation-checked
        (2026-10-04): with kernel/poll.js not awaiting `loadScripts`, the page
        fetched the asset while the script was still held."""
        import time


        server = ptk.PreviewServer(viewer=True, title="live-test", port=0).start()
        server.add_script("probe", self.probe)
        server.publish(self._animated_glb())
        held, asked = [], []
        try:
            with live_browser() as browser:
                page = browser.new_page()
                serve_cdn_from_cache(page)
                page.route("**/scripts/probe.js", lambda route: held.append(route))
                page.on(
                    "request",
                    lambda r: asked.append(r.url) if "/scene.glb" in r.url else None,
                )
                page.goto(server.url, wait_until="domcontentloaded", timeout=120_000)
                deadline = time.monotonic() + 120
                while not held and time.monotonic() < deadline:
                    page.wait_for_timeout(100)
                # A poll and a half with the module held and the asset ready.
                page.wait_for_timeout(1500)
                fetched_early = list(asked)
                if held:
                    held[0].continue_()
                page.wait_for_function(
                    "() => document.getElementById('status').className === 'live'",
                    timeout=180_000,
                )
                found = page.evaluate("() => window.__probe") or {}
        finally:
            server.stop()

        self.assertTrue(held, "the page never asked for the script")
        self.assertEqual(
            fetched_early, [], "the asset was fetched ahead of a script it shipped with"
        )
        self.assertEqual(found.get("loads"), 1, "the script missed the first 'load'")
        self.assertEqual(found.get("errors"), [])

    def test_a_page_that_cannot_start_says_what_stopped_it(self):
        """REGRESSION (2026-10-04): the boot watchdog blamed the CDN for any
        kernel that did not start ("three.js failed to load — needs
        unpkg.com"), since its flag is set only once every module has run: a
        graphics context that could not be made, a kernel module missing or
        refused for its type, all read as a blocked unpkg.com. The page now
        records what stopped it and says that; the CDN is named when its own
        modules are what failed, or when nothing was recorded at all -- a
        blocked fetch that never answers raises nothing."""

        no_webgl = (
            "const made = HTMLCanvasElement.prototype.getContext;"
            "HTMLCanvasElement.prototype.getContext = function (kind, ...rest) {"
            " return /webgl/i.test(kind) ? null : made.call(this, kind, ...rest); };"
        )
        cases = {
            # A device or a policy with no WebGL: three.js throws building the stage.
            "graphics": {"init": no_webgl},
            "missing module": {
                "route": (
                    "**/kernel/session.js",
                    lambda route: route.fulfill(status=404, body=""),
                )
            },
            # What a registry that types .js as text/plain did to every module.
            "refused module": {
                "route": (
                    "**/kernel/main.js",
                    lambda route: route.fulfill(
                        status=200, content_type="text/plain", body="export {};"
                    ),
                )
            },
            "blocked CDN": {
                "route": ("https://unpkg.com/**", lambda route: route.abort())
            },
        }
        server = ptk.PreviewServer(viewer=True, title="live-test", port=0).start()
        said = {}
        try:
            with live_browser() as browser:
                pages = {}
                for name, case in cases.items():
                    page = browser.new_context().new_page()
                    serve_cdn_from_cache(page)
                    if "init" in case:
                        page.add_init_script(case["init"])
                    if "route" in case:
                        page.route(*case["route"])
                    page.goto(
                        server.url, wait_until="domcontentloaded", timeout=120_000
                    )
                    pages[name] = page
                # Side by side, so one watchdog's wait covers them all.
                for name, page in pages.items():
                    page.wait_for_function(
                        "() => document.getElementById('status').className === 'error'",
                        timeout=60_000,
                    )
                    said[name] = page.eval_on_selector(
                        "#status", "el => el.textContent"
                    )
        finally:
            server.stop()

        with self.subTest(case="graphics"):
            self.assertIn("failed to start", said["graphics"])
            self.assertIn("WebGL context", said["graphics"])
        for name in ("missing module", "refused module"):
            with self.subTest(case=name):
                self.assertIn("kernel failed to load", said[name])
        for name in ("graphics", "missing module", "refused module"):
            with self.subTest(case=name, blames="cdn"):
                self.assertNotIn("unpkg", said[name])
        with self.subTest(case="blocked CDN"):
            self.assertEqual(
                said["blocked CDN"], "three.js failed to load — needs unpkg.com."
            )

    def test_a_runtime_switched_under_the_browser_names_its_cure(self):
        """REGRESSION (2026-10-18): connected through Virtual Desktop, the page
        kept saying "No headset presenting — start Link or SteamVR". Chromium's
        XR service loads the active OpenXR runtime once and never re-reads it;
        Virtual Desktop was the active runtime, but Edge's service had loaded
        Oculus's the day before -- so `immersive-vr` stayed unsupported for
        good, no `devicechange` could cure it, and the hint named two things to
        start, neither of them missing. The page now sees the runtime change
        under it and names the one cure: restart the browser."""

        # The stale XR service: no device, whatever the registry says.
        no_device = (
            "const xr = new EventTarget();"
            "xr.isSessionSupported = () => Promise.resolve(false);"
            "Object.defineProperty(navigator, 'xr', {value: xr, configurable: true});"
        )
        runtimes = {}
        for name in ("Oculus OpenXR", "VirtualDesktopXR (Bundled)"):
            runtimes[name] = self.temp.path(extension=".json")
            with open(runtimes[name], "w", encoding="utf-8") as fh:
                json.dump({"runtime": {"name": name, "library_path": "x.dll"}}, fh)
        active = {"path": runtimes["Oculus OpenXR"]}
        hint = "document.getElementById('hint').textContent"
        server = ptk.PreviewServer(viewer=True, title="live-test", port=0)
        with unittest.mock.patch.object(
            ptk.PreviewServer, "_xr_runtime", classmethod(lambda cls: active["path"])
        ):
            server.start()
            try:
                with live_browser() as browser:
                    page = browser.new_page()
                    serve_cdn_from_cache(page)
                    page.add_init_script(no_device)
                    page.goto(
                        server.url, wait_until="domcontentloaded", timeout=120_000
                    )
                    page.wait_for_function(
                        f"() => {hint}.startsWith('No headset presenting')",
                        timeout=60_000,
                    )
                    before = page.evaluate(f"() => {hint}")
                    active["path"] = runtimes["VirtualDesktopXR (Bundled)"]
                    page.wait_for_function(
                        f"() => {hint}.includes('VirtualDesktopXR')", timeout=30_000
                    )
                    after = page.evaluate(f"() => {hint}")
                    # Switched BACK, the runtime the browser holds is the active
                    # one again: the plain hint, not a restart it does not need.
                    active["path"] = runtimes["Oculus OpenXR"]
                    page.wait_for_function(
                        f"() => !{hint}.includes('VirtualDesktopXR')", timeout=30_000
                    )
                    back = page.evaluate(f"() => {hint}")
            finally:
                server.stop()

        # Virtual Desktop is a way to present, as much as Link and SteamVR are.
        self.assertIn("Virtual Desktop", before)
        self.assertNotIn("after this browser loaded", before)
        # Both runtimes named -- which one the browser holds is the news.
        self.assertIn("Oculus OpenXR", after)
        self.assertIn("restart the browser", after)
        self.assertIn("://restart", after)
        self.assertEqual(back, before)

    #: A WebXR device three can set up a session on end to end -- no `layers`
    #: (the XRWebGLLayer path, the layer faked), a reference space, frames that
    #: never come: setup and the page's own handling are what is under test. It
    #: records every request and every end. `window.__xrFails` picks how
    #: `makeXRCompatible` answers: 'gpu-move' is what Chromium does when the
    #: page's GPU is not the headset's (measured 2026-10-18, Edge on a
    #: hybrid-GPU laptop) -- the context is lost and back a moment later, and
    #: the call rejects with InvalidStateError -- 'gpu-move-once' does it to the
    #: first call only, as the hardware did; 'other' rejects with no loss.
    #: `window.__pressWithoutGesture` has the page itself press Enter VR as it
    #: appears (Playwright's own evaluate runs as a gesture).
    FAKE_XR = r"""
    (() => {
      const log = (window.__xr = { requests: 0, ended: 0, compatible: 0 });
      const space = () => {
        const s = new EventTarget();
        s.getOffsetReferenceSpace = () => space();
        return s;
      };
      const xr = new EventTarget();
      xr.isSessionSupported = () => Promise.resolve(true);
      xr.requestSession = () => {
        log.requests += 1;
        const session = new EventTarget();
        session.renderState = {};
        session.inputSources = [];
        session.updateRenderState = () => {};
        session.requestReferenceSpace = () => Promise.resolve(space());
        session.requestAnimationFrame = () => 1;
        session.cancelAnimationFrame = () => {};
        session.end = () => {
          log.ended += 1;
          setTimeout(() => session.dispatchEvent(new Event('end')));
          return Promise.resolve();
        };
        return Promise.resolve(session);
      };
      Object.defineProperty(navigator, 'xr', { value: xr, configurable: true });
      window.XRWebGLLayer = class {
        constructor() { this.framebufferWidth = 64; this.framebufferHeight = 64; this.framebuffer = null; }
      };
      for (const proto of [WebGLRenderingContext.prototype, WebGL2RenderingContext.prototype]) {
        proto.makeXRCompatible = function () {
          log.compatible += 1;
          const fails = window.__xrFails;
          const moves = fails === 'gpu-move' || (fails === 'gpu-move-once' && log.compatible === 1);
          if (!moves && fails !== 'other') return Promise.resolve();
          if (moves) {
            const lose = this.getExtension('WEBGL_lose_context');
            lose.loseContext();
            setTimeout(() => lose.restoreContext(), 300);
          }
          return Promise.reject(new DOMException(
            'An attempt was made to use an object that is not, or is no longer, usable.',
            'InvalidStateError'));
        };
      }
      if (window.__pressWithoutGesture) {
        new MutationObserver((_, observer) => {
          const button = document.getElementById('VRButton');
          if (!button) return;
          observer.disconnect();
          setTimeout(() => {
            log.gesture = navigator.userActivation.isActive;
            button.click();
          });
        }).observe(document, { childList: true, subtree: true });
      }
    })();
    """

    #: The page's XR state, as the tests below read it.
    XR_STATE = (
        "async () => ({ ...window.__xr,"
        " presenting: (await import('./kernel/scene.js')).renderer.xr.isPresenting,"
        " hint: document.getElementById('hint').textContent })"
    )

    def test_a_session_that_sets_up_presents_and_says_so(self):
        """REGRESSION (2026-10-18): every Enter VR failed with "Cannot read
        properties of undefined (reading 'setFoveation')" -- the entry guard
        called three's `setSession` unbound, and setup reaches its manager
        through `this`. So setup runs to the end here: the session presents,
        the hint says so, and on the way out the device check takes the line
        back (it once kept "Starting session…", and the EXIT VR press re-armed
        the entry time-out)."""

        hint = "document.getElementById('hint').textContent"
        server = ptk.PreviewServer(viewer=True, title="live-test", port=0).start()
        try:
            with live_browser() as browser:
                page = browser.new_page()
                serve_cdn_from_cache(page)
                page.add_init_script(self.FAKE_XR)
                page.goto(server.url, wait_until="domcontentloaded", timeout=120_000)
                page.wait_for_selector("#VRButton", timeout=60_000)
                page.click("#VRButton")
                page.wait_for_function(f"() => {hint} !== 'Starting session…'", timeout=30_000)
                entered = page.evaluate(self.XR_STATE)
                page.click("#VRButton")  # EXIT VR
                page.wait_for_function(f"() => {hint}.startsWith('Headset detected')", timeout=30_000)
                left = page.evaluate(self.XR_STATE)
        finally:
            server.stop()

        self.assertTrue(entered["presenting"], entered)
        self.assertEqual(entered["hint"], "In VR.", entered)
        self.assertEqual((entered["requests"], entered["ended"]), (1, 0), entered)
        self.assertFalse(left["presenting"], left)
        self.assertEqual(left["ended"], 1, left)

    def test_a_session_whose_setup_fails_is_ended_and_entered_again(self):
        """REGRESSION (2026-10-18): Enter VR on a hybrid-GPU laptop left the
        headset black for good. three's `setSession` awaits `makeXRCompatible`
        after taking the session and nothing catches its rejection, so the
        session stayed open with nothing drawing it. The page now ends a
        session whose setup failed, and -- the context being back on the
        headset's GPU -- presses Enter VR again itself, once, while the click
        still counts as a gesture; without one it asks for the press, and a
        failure no GPU move explains is named, not retried."""

        hint = "document.getElementById('hint').textContent"
        settled = (
            f"() => {hint} === 'In VR.' || (window.__xr.ended === window.__xr.requests"
            f" && /again|failed/.test({hint}))"
        )
        cases = {
            # press: (flags, a person's click?)
            "the GPU moves once": ({"__xrFails": "gpu-move-once"}, True),
            "the GPU keeps moving": ({"__xrFails": "gpu-move"}, True),
            "no gesture": ({"__xrFails": "gpu-move", "__pressWithoutGesture": True}, False),
            "no context loss": ({"__xrFails": "other"}, True),
        }
        server = ptk.PreviewServer(viewer=True, title="live-test", port=0).start()
        found = {}
        try:
            with live_browser() as browser:
                for press, (flags, click) in cases.items():
                    page = browser.new_context().new_page()
                    serve_cdn_from_cache(page)
                    page.add_init_script(
                        "".join(f"window.{k} = {json.dumps(v)};" for k, v in flags.items())
                    )
                    page.add_init_script(self.FAKE_XR)
                    page.goto(server.url, wait_until="domcontentloaded", timeout=120_000)
                    page.wait_for_selector("#VRButton", timeout=60_000)
                    if click:
                        page.click("#VRButton")  # a person's press: a gesture
                    page.wait_for_function(settled, timeout=30_000)
                    page.wait_for_timeout(1000)  # no further retry follows
                    found[press] = page.evaluate(self.XR_STATE)
        finally:
            server.stop()

        # The setup itself: the page's own press really had no gesture behind it.
        self.assertIs(found["no gesture"].get("gesture"), False, found["no gesture"])
        # (requests, ended): every failed session ended, none left open over a
        # black headset; one automatic retry per press, never a loop, and none
        # for a failure no GPU move explains, which a retry would only repeat.
        expected = {
            "the GPU moves once": (2, 1),
            "the GPU keeps moving": (2, 2),
            "no gesture": (1, 1),
            "no context loss": (1, 1),
        }
        for press, counts in expected.items():
            with self.subTest(press=press):
                state = found[press]
                self.assertEqual((state["requests"], state["ended"]), counts, state)
        with self.subTest(press="the GPU moves once", says="in VR"):
            self.assertTrue(found["the GPU moves once"]["presenting"])
            self.assertEqual(found["the GPU moves once"]["hint"], "In VR.")
        for press in ("the GPU keeps moving", "no gesture"):
            with self.subTest(press=press, says="the cure"):
                self.assertFalse(found[press]["presenting"])
                self.assertIn("press Enter VR again", found[press]["hint"])
                self.assertIn("High performance", found[press]["hint"])
        with self.subTest(press="no context loss", says="the reason"):
            self.assertIn("Enter VR failed", found["no context loss"]["hint"])
            self.assertIn("no longer, usable", found["no context loss"]["hint"])

    # -------------------------------------------------- the lighting policy
    # glTF has no lightmap slot, so a bake travels DISGUISED as occlusion on
    # TEXCOORD_1 and only the page's rebind turns it back into light. Every
    # step of that was previously asserted by string-matching the page source,
    # which pins the spelling and not the behavior: a genuine inversion that
    # keeps the same tokens passes, and one did -- the key-light gate shipped
    # inverted for part of 2026-08-12 and every partly-baked room rendered
    # blown out, reported as a *baker* regression because the extra light is
    # added downstream of the EXR.

    def _lit(self, found):
        """The one material the fixture bakes."""
        named = [m for m in found["materials"] if m["name"] == "room_MAT"]
        self.assertEqual(len(named), 1, f"fixture material missing: {found}")
        return named[0]

    def test_a_baked_map_is_bound_as_LIGHT_not_as_occlusion(self):
        """The map rides as media and binds as `lightMap` -- never as the
        material's occlusion, or the room renders as dirt instead of light --
        while a material's own occlusion map stays as authored, on its own UV
        set (the bake holds the occlusion; the producer leaves a baked-only
        material's map out, a reader has no rule for it)."""
        found = self._load(self._lightmapped_glb(occlusion=True))

        # A COUNT of bound materials, not a flag -- which is what the key
        # light is gated on, so the distinction is load-bearing rather than
        # cosmetic (the gate that shipped inverted asked whether the model was
        # FULLY baked instead of whether ANYTHING was).
        self.assertEqual(found["lightmapped"], 1)
        material = self._lit(found)
        self.assertTrue(material["hasLightMap"], "the bake never became light")
        self.assertTrue(material["hasAoMap"], "the authored occlusion map was dropped")
        self.assertEqual(material["aoMapChannel"], 0, "the occlusion map left its own UV set")
        self.assertFalse(
            material["aoMapIsLightMap"],
            "the bake also darkens the surface it is lighting: it is bound as occlusion",
        )

    def test_the_rebound_map_samples_the_bake_UV_SET_in_sRGB(self):
        """Two independent ways to render a correct bake wrongly: sampling it
        on UV0 (the material's own layout, so the lighting smears across the
        atlas) and reading it as linear (the encode is sRGB, so every texel
        comes back the wrong brightness)."""
        material = self._lit(self._load(self._lightmapped_glb()))

        self.assertEqual(material["lightMapChannel"], 1)
        self.assertIs(material["lightMapSRGB"], True)

    def test_the_HDR_divisor_reaches_the_material_as_its_intensity(self):
        """The encode divides the bake down into an 8-bit map and records the
        divisor; the page multiplies it back. Dropped, the room renders at a
        fraction of the brightness it was approved at -- and looks plausible,
        which is why it needs a number rather than a presence check. Times pi
        (2026-11-07): the map drawn as stored, texel x albedo, as an
        engine's lightmap path draws it -- three.js reads a lightMap as irradiance."""
        material = self._lit(self._load(self._lightmapped_glb()))

        self.assertAlmostEqual(
            material["lightMapIntensity"], self.BAKE_VALUE * math.pi, places=3
        )

    @unittest.skipUnless(ptk.ImgUtils.ktx2_available(), "needs toktx")
    def test_a_KTX2_lightmap_binds_and_lights_like_the_lossless_one(self):
        """KTX2 delivery encodes the bake as UASTC + sRGB
        (``MeshConvert.LIGHTMAP_BASIS``) -- the map riding as media, its view
        stating ``image/ktx2`` -- which the page's KTX2Loader decodes -- so the
        face it lights must read as the lossless delivery's does, and the
        bind must still land on the bake UV in sRGB."""
        import shutil

        pbr = {"metallicFactor": 0.0, "roughnessFactor": 1.0}
        lossless = self._lightmapped_glb(bake_value=0.5, pbr=pbr, environment=0.0)
        ktx2 = os.path.join(self.temp.dir_path(), "ktx2.glb")
        shutil.copyfile(lossless, ktx2)
        ptk.MeshConvert.optimize_glb_textures(ktx2, max_size=0, image_format="KTX2")
        gltf = ptk.MeshConvert._read_glb(ktx2).gltf
        media = ptk.SceneRecords.GLB_MEDIA
        view = gltf["bufferViews"][media.view(gltf, "room_Lightmap.exr")]
        self.assertEqual(view["extras"][media.mime_type], "image/ktx2")

        def sample(_server, page):
            return {"face": page.evaluate("() => window.__sample()")}

        faces = {}
        for name, glb in (("lossless", lossless), ("ktx2", ktx2)):
            found = self._load(glb, then=sample)
            self.assertEqual(found["console_errors"], [], name)
            self.assertEqual(found["lightmapped"], 1, name)
            material = self._lit(found)
            self.assertTrue(material["hasLightMap"], name)
            self.assertEqual(material["lightMapChannel"], 1, name)
            self.assertIs(material["lightMapSRGB"], True, name)
            faces[name] = found["face"]
        self.assertGreater(faces["lossless"], 20, "the fixture face must be lit")
        self.assertLessEqual(abs(faces["ktx2"] - faces["lossless"]), 3, faces)

    def test_a_baked_scene_turns_the_key_light_OFF(self):
        """A lightmap already CONTAINS its lighting, so a scene-wide key light
        added on top double-lights it. This is the gate that shipped inverted."""
        found = self._load(self._lightmapped_glb())
        keys = [
            light
            for light in found["lights"]
            if light["type"] == "DirectionalLight" and light["intensity"] > 0
        ]
        self.assertEqual(keys, [], f"a baked scene kept a key light: {found['lights']}")

    @staticmethod
    def _with_a_light(glb):
        """*glb* carrying a ``KHR_lights_punctual`` point light of its own."""
        with ptk.MeshConvert.open_glb(glb) as edit:
            gltf = edit.gltf
            gltf.setdefault("extensionsUsed", []).append("KHR_lights_punctual")
            gltf.setdefault("extensions", {})["KHR_lights_punctual"] = {
                "lights": [{"name": "LAMP", "type": "point", "intensity": 5.0}]
            }
            gltf["nodes"].append({"name": "LAMP", "extensions": {"KHR_lights_punctual": {"light": 0}}})
            gltf["scenes"][gltf.get("scene", 0)]["nodes"].append(len(gltf["nodes"]) - 1)
            edit.dirty = True
        return glb

    def test_a_baked_scene_leaves_the_files_own_lights_OFF(self):
        """A file carries the lights it was exported with, and a bake holds
        their light already: lit again by them, a floor read 3x its baked
        value (2026-10-16). Added: 2026-12-08 (a conversion stripped them)"""
        found = self._load(self._with_a_light(self._lightmapped_glb()))
        own = [light for light in found["lights"] if light["type"] == "PointLight"]
        self.assertEqual([light["visible"] for light in own], [False], found["lights"])

    def test_an_UNBAKED_scene_is_lit_by_its_own_lights_too(self):
        """With no bake, the file's lights light it beside the key light.
        Added: 2026-12-08"""
        found = self._load(self._with_a_light(self._animated_glb()))
        own = [light for light in found["lights"] if light["type"] == "PointLight"]
        self.assertEqual([(light["visible"], light["intensity"] > 0) for light in own], [(True, True)], found["lights"])
        self.assertTrue(
            any(light["type"] == "DirectionalLight" and light["intensity"] > 0 for light in found["lights"]),
            found["lights"],
        )

    def test_an_UNBAKED_scene_keeps_its_key_light(self):
        """The other half, and the reason the gate cannot simply be removed:
        geometry carrying no bake has no lighting of its own."""
        found = self._load(self._animated_glb())

        self.assertEqual(found["lightmapped"], 0)
        self.assertTrue(
            any(
                light["type"] == "DirectionalLight" and light["intensity"] > 0
                for light in found["lights"]
            ),
            f"an unbaked scene lost its key light: {found['lights']}",
        )

    def test_the_SECOND_push_is_still_lit(self):
        """`disposeModel` frees the outgoing model's textures between pushes and
        must leave the session's environment alone: it is the scene's, not the
        model's, and once (when baked materials carried it as their own
        `envMap`) a push disposed it. The second push then renders unlit --
        invisible to every first-push check, and the failure an artist hits
        on their second click rather than their first."""
        found = self._load(
            self._lightmapped_glb(), then_publish=self._lightmapped_glb()
        )

        self.assertGreaterEqual(found["loads"], 2, "the page never swapped")
        material = self._lit(found)
        self.assertTrue(material["hasLightMap"], "the second push lost its bake")
        self.assertTrue(
            found["environment"]["present"],
            "the environment was disposed with the outgoing model",
        )
        self.assertGreater(found["environment"]["intensity"], 0)
        self.assertEqual(found["console_errors"], [])

    # ------------------------------------------------------ what the HUD says
    # The HUD once read "51/57 lightmapped materials": a fraction of three.js
    # material INSTANCES -- one per lightmapped object after the applier's
    # copies, one per loader variant -- against a denominator of every
    # material, baked or never meant to be. Right numbers, misleading
    # sentence. It now counts OBJECTS, and says what disagrees with the bake.

    @staticmethod
    def _rewire(path, edit):
        """Rewrite the GLB at *path* in place through ``edit(gltf)``."""
        with ptk.MeshConvert.open_glb(path) as session:
            edit(session.gltf)
            session.dirty = True
        return path

    def test_the_HUD_counts_objects_lightmapped_not_material_instances(self):
        """A baked machine wearing two materials beside an unbaked prop: the old
        line read "2/3 lightmapped materials"; it is one of two OBJECTS."""
        found = self._load(
            self._baked_room_glb(
                [("machine", [0, 1], "room_Lightmap.exr"), ("prop", [2], None)]
            )
        )
        self.assertEqual(found["errors"], [])
        self.assertEqual(found["lightmapped"], 2, "two material instances bound")
        specs = found["specs"]
        self.assertEqual((specs["objects"], specs["meshes"]), (2, 3))
        self.assertEqual(specs["materials"]["file"], 3)
        self.assertEqual(
            {k: specs["lightmaps"][k] for k in ("lit", "objects", "baked", "unlit")},
            {"lit": 1, "objects": 2, "baked": 1, "unlit": []},
        )
        self.assertEqual(
            found["statLines"],
            ["2 objects · 3 tris · 1.00 × 1.00 × 0.00 m", "1 of 2 objects lightmapped"],
        )
        self.assertIsNone(found["issueLine"])
        self.assertEqual(found["console_errors"], [])

    def test_a_fully_baked_room_says_so_in_words(self):
        """Every object lit -- "all 2 objects", never "2/2"."""
        found = self._load(
            self._baked_room_glb(
                [
                    ("floor", [0], "room_Lightmap.exr"),
                    ("wall", [1], "room_Lightmap.exr"),
                ]
            )
        )
        self.assertEqual(found["statLines"][1], "all 2 objects lightmapped")
        self.assertIsNone(found["issueLine"])

    def test_an_unbaked_model_has_no_lightmap_clause(self):
        found = self._load(self._animated_glb())
        self.assertIsNone(found["specs"]["lightmaps"])
        self.assertEqual(found["statLines"][1], "2 clips")
        self.assertFalse(any("lightmap" in line for line in found["statLines"]))

    # ------------------------------------- the record, read by the page
    #: Each mesh as the page leaves it: its node's name, its material
    #: instance and the lightmap bound on it (its image, rect and sampling),
    #: and whether it reads a highlight copy (an envMap of its own).
    MESHES_JS = """() => {
      const out = [];
      window.__api.model.traverse((n) => {
        if (!n.isMesh) return;
        const m = n.material;
        const map = m.lightMap;
        out.push({
          name: n.userData?.name || n.name,
          material: m.uuid,
          map: map ? (map.source?.uuid ?? map.uuid) : null,
          offset: map ? [map.offset.x, map.offset.y] : null,
          repeat: map ? [map.repeat.x, map.repeat.y] : null,
          wrap: map ? [map.wrapS, map.wrapT] : null,
          channel: map ? map.channel : null,
          intensity: map ? m.lightMapIntensity : null,
          copy: Boolean(m.envMap),
        });
      });
      return out;
    }"""

    def _meshes(self, glb, **kw):
        found = self._load(glb, then=lambda _server, page: {"meshes": page.evaluate(self.MESHES_JS)}, **kw)
        self.assertEqual(found["console_errors"], [])
        return found, {m["name"]: m for m in found["meshes"]}

    def test_each_object_reads_its_own_map_on_a_material_it_shares(self):
        """The GLB binds no material: the page binds each object the record
        names to its own map, on a copy of a material it shares with an object
        that lights otherwise -- two bodies baked into two maps on one
        material each read their own, and an unbaked prop wearing it too stays
        unlit, as authored. Added: 2026-11-07"""
        found, meshes = self._meshes(
            self._baked_room_glb(
                [("A", [0], "a_Lightmap.exr"), ("B", [0], "b_Lightmap.exr"), ("prop", [0], None)],
                maps={"a_Lightmap.exr": self.BAKE_VALUE, "b_Lightmap.exr": 2 * self.BAKE_VALUE},
            )
        )
        a, b, prop = meshes["A"], meshes["B"], meshes["prop"]
        self.assertTrue(a["map"] and b["map"])
        self.assertNotEqual(a["map"], b["map"], "one object wears the other's map")
        self.assertIsNone(prop["map"], "the unbaked prop wears a baked object's lighting")
        self.assertEqual(len({a["material"], b["material"], prop["material"]}), 3)
        self.assertEqual((a["channel"], b["channel"]), (1, 1))
        self.assertEqual(found["lightmapped"], 2)
        self.assertEqual(found["specs"]["lightmaps"]["lit"], 2)

    def test_an_unbaked_object_with_a_highlight_copy_wears_no_bake(self):
        """An unbaked prop on a material a baked object wears keeps no
        lightmap where the prop reads a highlight copy of the probe too: its
        copy of the material was taken after the first object's map was bound
        on it, so an opened door wore the room's light, streaked by another
        part's UVs. Added: 2026-12-11"""
        path = self._baked_room_glb(
            [("A", [0], "a_Lightmap.exr"), ("prop", [0], None)],
            maps={"a_Lightmap.exr": self.BAKE_VALUE},
        )
        with ptk.MeshConvert.open_glb(path) as edit:
            record = edit.gltf["extras"][ptk.SceneRecords.LIGHTMAPS.key]
            copy = {"map": "a_Lightmap.exr", "objects": [{"name": "prop", "hierarchy": ["prop"]}]}
            record["probe"] = {"map": "a_Lightmap.exr", "position": [0.0, 0.0, 0.0], "highlights": [copy]}
            point_gltf(edit.gltf)
            edit.dirty = True
        found, meshes = self._meshes(path)
        self.assertTrue(meshes["A"]["map"])
        self.assertIsNone(meshes["prop"]["map"], "the unbaked prop wears a baked object's lighting")
        self.assertEqual(found["specs"]["lightmaps"]["lit"], 1)

    def test_an_atlas_rect_is_read_in_gltf_space_and_clamped(self):
        """Each object reads its rect of a shared atlas -- the record's V-up
        rect V-flipped into glTF's texture space (``ImgUtils.flip_rect_v``) --
        off the one decoded image, sampled clamped at its edges, so a rect
        past [0, 1] never wraps into another object's light. Added: 2026-11-07"""
        _found, meshes = self._meshes(
            self._baked_room_glb(
                [
                    ("A", [0], "room_Lightmap.exr", [0.5, 0.5, 0.0, 0.0]),
                    ("B", [0], "room_Lightmap.exr", [0.5, 0.25, 0.5, 0.5]),
                ]
            )
        )
        a, b = meshes["A"], meshes["B"]
        self.assertEqual(a["map"], b["map"], "one atlas, one image")
        self.assertEqual((a["repeat"], a["offset"]), ([0.5, 0.5], [0.0, 0.5]))
        self.assertEqual((b["repeat"], b["offset"]), ([0.5, 0.25], [0.5, 0.25]))
        clamp = 1001  # THREE.ClampToEdgeWrapping
        self.assertEqual((a["wrap"], b["wrap"]), ([clamp, clamp], [clamp, clamp]))

    def test_an_object_is_lit_by_the_id_it_carries_and_no_name(self):
        """Two nodes of the entry's name: the one that carries its id is lit. Where
        none does, neither is -- a guess puts one object's lighting on another --
        and the page says so with the cure. Added: 2026-12-29"""
        path = self._baked_room_glb([("BODY", [0], "room_Lightmap.exr"), ("BODY", [1], None)])
        self.assertEqual(self._meshes(path)[0]["lightmapped"], 1)
        with ptk.MeshConvert.open_glb(path) as edit:
            for node in edit.gltf["nodes"]:
                (node.get("extras") or {}).pop(ptk.SceneRecords.OBJECT_ID, None)
            edit.dirty = True
        found, _meshes = self._meshes(path)
        self.assertEqual(found["lightmapped"], 0)
        issues = [i["text"] for i in found["specs"]["issues"]]
        self.assertIn(ptk.SceneRecords.unmet(ptk.SceneRecords.LIGHTMAPS, ["BODY"]), issues)

    def test_a_file_two_views_hold_is_left_unread_and_said(self):
        """A map two bufferViews hold -- names that fold alike -- is held by
        neither (``GlbMedia``): the page binds it to nothing and says so by
        the record's name, as ``MeshConvert.verify_glb`` does. Added: 2026-11-07"""
        media = ptk.SceneRecords.GLB_MEDIA
        path = self._baked_room_glb([("BODY", [0], "room_Lightmap.exr")])
        with ptk.MeshConvert.open_glb(path) as edit:
            index = media.view(edit.gltf, "room_Lightmap.exr")
            view = edit.gltf["bufferViews"][index]
            edit.gltf["bufferViews"].append(dict(view, name="ROOM_lightmap.EXR"))
            edit.dirty = True
        found, _meshes = self._meshes(path)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["lightmapped"], 0)
        issues = {i["text"]: i.get("names") for i in found["specs"]["issues"]}
        self.assertEqual(
            issues.get("1 file the record names is held by several bufferViews: none is read"),
            ["room_Lightmap.exr"],
            issues,
        )
        with ptk.MeshConvert.open_glb(path) as edit:
            self.assertTrue(
                any("2 bufferViews hold room_Lightmap.exr" in p for p in ptk.MeshConvert._lightmaps.media_findings(edit.gltf)[0])
            )

    def test_the_page_finds_what_a_record_points_at_as_the_build_does(self):
        """``kernel/extras.js``'s ``nodesOf`` and ``RecordIds.find`` are the one
        rule in two languages, held to the same cases (``Conformance``), and so
        are the media join and the records a file holds. Added: 2026-11-07"""
        cases = ptk.Conformance.cases("record_ids")["cases"]
        asked = []  # each case as the glTF of its objects, and what it asks of them
        for case in cases:
            objects = case["input"]["objects"]
            nodes = [{"extras": {ptk.SceneRecords.OBJECT_ID: held["id"]}} for held in objects]
            for index, held in enumerate(objects):
                if held["parent"] is not None:
                    nodes[held["parent"]].setdefault("children", []).append(index)
            asked.append([{"nodes": nodes}, case["input"]["asks"]])
        expected = [case["expected"] for case in cases]

        def resolve(_server, page):
            return {
                "resolved": page.evaluate(
                    """async (asked) => {
                      const m = await import(new URL('kernel/extras.js', document.baseURI).href);
                      return asked.map(([doc, asks]) => asks.map((ask) => m.nodesOf(doc, ask.id, ask.beside)));
                    }""",
                    asked,
                )
            }

        # Non-ASCII too: both languages lower-case alike (CAFÉ -> café) and
        # neither case-folds (the "fi" ligature never joins FILE).
        views = {"bufferViews": [
            {"name": "a.exr"}, {"name": "dir/A.EXR"}, {"name": "maps\\B.exr"},
            {"name": "FILE.exr"}, {"name": "CAFÉ.exr"},
        ]}
        names = ["A.exr", "b.EXR", "c.exr", "ﬁle.exr", "café.EXR"]
        expected_media = [ptk.SceneRecords.GLB_MEDIA.view(views, n) for n in names]

        def media(_server, page):
            return page.evaluate(
                """async ([doc, names]) => {
                  const m = await import(new URL('kernel/extras.js', document.baseURI).href);
                  return names.map((n) => m.mediaOf(doc, n)?.view ?? null);
                }""",
                [views, names],
            )

        # The records a file holds (recordsOf, SceneRecords.glb_held's twin
        # over the file's carriers): each its scene carrier's -- at the
        # scene's root, a converter's RootNode standing for its children --
        # parsed from its text, else a module's carrier's (one under a group,
        # a namespace's, an import's numbered copy: the first in file order);
        # a handoff on a node is no record. The root extras of a file written
        # before the node held the records are read by no branch: rootIssues
        # refuses them (rule 6), and glb_held reads its root only for an edit
        # session's lifted records.
        records = ptk.SceneRecords.glb_records()
        shot = {"version": ptk.SceneRecords.SHOTS.version, "shots": []}
        lit = {"version": ptk.SceneRecords.LIGHTMAPS.version, "objects": []}
        module_shot = dict(shot, shots=[{"clip": "module"}])
        handoff = {"version": 3, "instructions": "Read me."}
        docs = [
            {  # converted: RootNode's child, beside a module's grouped carrier
                "scenes": [{"nodes": [0]}],
                "nodes": [
                    {"name": "RootNode", "children": [1, 2]},
                    {"name": "Module", "children": [3]},
                    {"name": "data_export", "extras": {"animation": json.dumps(shot)}},
                    {"name": "data_export", "extras": {
                        "lightmaps": json.dumps(lit), "animation": json.dumps(module_shot),
                    }},
                ],
            },
            {  # native: the node over a released root copy, its handoff no record
                "scenes": [{"nodes": [0]}],
                "nodes": [{"name": "data_export", "extras": {
                    "animation": json.dumps(shot), "lightmaps": "not json", "handoff": "{}",
                }}],
                "extras": {"animation": {"version": 1}, "handoff": handoff},
            },
            {"nodes": [{"name": "box"}], "extras": {"lightmaps": lit}},  # released
            {"nodes": [{"name": "NS:data_export", "extras": {"animation": json.dumps(shot)}}]},
            {  # modules alone: the first in file order, under the root's copy
                "nodes": [
                    {"name": "data_export.001", "extras": {
                        "animation": json.dumps(shot), "lightmaps": json.dumps(dict(lit, objects=[{}])),
                        "handoff": json.dumps(handoff),
                    }},
                    {"name": "data_export1", "extras": {"animation": json.dumps(module_shot)}},
                ],
                "extras": {"lightmaps": lit},
            },
        ]
        expected_records = [
            {
                k: v
                for k, v in ptk.SceneRecords.glb_held({k: v for k, v in doc.items() if k != "extras"}).items()
                if k in {s.key for s in records}
            }
            for doc in docs
        ]

        def held(_server, page):
            return page.evaluate(
                """async ([docs, keys]) => {
                  const m = await import(new URL('kernel/extras.js', document.baseURI).href);
                  return docs.map((doc) => {
                    const all = m.recordsOf(doc);
                    return {
                      records: Object.fromEntries(Object.entries(all).filter(([k]) => keys.includes(k))),
                      handoff: all.handoff ?? null,
                    };
                  });
                }""",
                [docs, [s.key for s in records]],
            )

        # A block of another version is refused with a warning, as the guide
        # says: never an error.
        def stale(_server, page):
            return page.evaluate(
                """async () => {
                  const m = await import(new URL('kernel/extras.js', document.baseURI).href);
                  const r = await import(new URL('kernel/records.js', document.baseURI).href);
                  const extras = { [r.SHOTS.key]: { version: r.SHOTS.version + 1 },
                                   [r.LIGHTMAPS.key]: { version: 1 } };
                  return m.staleBlocks(extras, r.RECORDS).map((issue) => issue.level);
                }"""
            )

        # A file stating records of ours in its root extras (a record, a
        # retired block, the note) is a past version: one warning, and none
        # of it read (rule 6). Another tool's keys are no concern of the
        # page's, one of our words among them that holds no versioned object
        # as every block of ours does: the page warned of a vendor file's
        # root 'animation'. Fixed: 2026-12-09
        def past(_server, page):
            return page.evaluate(
                """async (docs) => {
                  const m = await import(new URL('kernel/extras.js', document.baseURI).href);
                  const r = await import(new URL('kernel/records.js', document.baseURI).href);
                  const retired = { nodes: [], extras: { [r.RETIRED_BLOCK_KEYS[0]]: { version: 1 } } };
                  const foreign = { nodes: [], extras: { author: 'another tool' } };
                  const vendor = { nodes: [], extras: { animation: 'walk', audio: { tracks: [] }, handoff: 'notes' } };
                  return [...docs, retired, foreign, vendor].map((doc) => m.rootIssues(doc).map((issue) => issue.level));
                }""",
                docs,
            )

        found = self._load(
            self._lightmapped_glb(),
            then=lambda server, page: {
                **resolve(server, page), "media": media(server, page), "held": held(server, page),
                "stale": stale(server, page), "past": past(server, page),
            },
        )
        self.assertEqual([h["records"] for h in found["held"]], expected_records)
        self.assertEqual(
            expected_records,
            [
                {"animation": shot, "lightmaps": lit},
                {"animation": shot, "lightmaps": "not json"},
                {},
                {"animation": shot},
                {"animation": shot, "lightmaps": dict(lit, objects=[{}])},
            ],
        )
        self.assertIsNone(found["held"][1]["handoff"])
        self.assertEqual(found["stale"], ["warning"] * 2)
        self.assertEqual(found["past"], [[], ["warning"], ["warning"], [], ["warning"], ["warning"], [], []])
        self.assertEqual(found["resolved"], expected)
        # The media join too: by file name on both sides, lower-cased, a tie
        # holding neither (GlbMedia.view).
        self.assertEqual(found["media"], expected_media)
        self.assertEqual(expected_media, [None, 2, None, None, 4])

    def test_a_copy_is_read_by_the_nodes_it_names_alone(self):
        """A highlight copy names NODES: of two baked objects wearing one
        material and one map, only the one the copy lists reads it, on a
        material of its own; the other reads the probe. And no light lights
        the model beside its probe. Added: 2026-11-07"""
        import numpy as np

        grey = {
            "image": self._probe_image([], base=(0.5, 0.5, 0.5), width=128),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        red = np.zeros((32, 64, 3), np.float32)
        red[...] = (1.5, 0.0, 0.0)
        glb = self._lightmapped_glb(
            pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3},
            probe=grey,
            highlights=[{"image": red, "materials": ["room_MAT"]}],
        )

        def twin(gltf):
            held = ptk.SceneRecords.OBJECT_ID
            gltf["nodes"].append({"name": "twin", "mesh": 0, "extras": {held: "aa.9"}})
            gltf["scenes"][0]["nodes"].append(len(gltf["nodes"]) - 1)
            record = gltf["extras"][ptk.SceneRecords.LIGHTMAPS.key]
            record["objects"].append(dict(record["objects"][0], name="twin", name_id="aa.9", hierarchy=[]))

        def look(_server, page):
            return {
                "meshes": page.evaluate(self.MESHES_JS),
                "lights": page.evaluate(
                    "() => { let n = 0; window.__api.scene.traverse((o) => { if (o.isLight && o.intensity > 0) n += 1; }); return n; }"
                ),
            }

        found = self._load(self._rewire(glb, twin), then=look)
        self.assertEqual(found["console_errors"], [])
        meshes = {m["name"]: m for m in found["meshes"]}
        self.assertTrue(meshes["room"]["copy"], "the node the copy names reads it")
        self.assertFalse(meshes["twin"]["copy"], "a copy reached a node it does not name")
        self.assertNotEqual(meshes["room"]["material"], meshes["twin"]["material"])
        self.assertEqual(meshes["room"]["map"], meshes["twin"]["map"])
        self.assertEqual(found["lights"], 0, "a baked light lit the model beside its probe")

    def test_a_baked_object_whose_lightmap_did_not_bind_is_named(self):
        """Its map was lost: it renders exactly like an object never baked,
        which is why the page -- not the render -- has to say which. The file
        says what its bake lit by its record, so an object whose map rides
        the file but cannot be read is named, and so is the map."""

        def spoil_the_walls_map(gltf):
            media = ptk.SceneRecords.GLB_MEDIA
            view = gltf["bufferViews"][media.view(gltf, "wall_Lightmap.exr")]
            view["extras"][media.mime_type] = "image/ktx2"  # bytes that are no KTX2

        glb = self._rewire(
            self._baked_room_glb(
                [
                    ("floor", [0], "room_Lightmap.exr"),
                    ("wall", [1], "wall_Lightmap.exr"),
                ],
                maps={"wall_Lightmap.exr": 2 * self.BAKE_VALUE},
            ),
            spoil_the_walls_map,
        )
        found = self._load(glb)
        self.assertEqual(found["specs"]["lightmaps"]["unlit"], ["wall"])
        issues = {i["text"]: i.get("names") for i in found["specs"]["issues"]}
        self.assertEqual(
            issues.get("1 baked object renders unlit — no lightmap bound"),
            ["wall"],
            issues,
        )
        self.assertEqual(
            issues.get("1 lightmap the file carries could not be read"),
            ["wall_Lightmap.exr"],
            issues,
        )
        self.assertEqual(found["console_errors"], [], "a warning, not an error")

    def test_a_map_whose_scale_is_not_finite_and_positive_is_refused_and_named(self):
        """A picture of an HDR map times its view's ``extras.scale`` is the
        map, the scale a finite positive number (``GlbMedia``): a view
        stating zero or less, or no number, is refused as an unreadable map
        and named, never drawn black or negative. A view stating none binds
        at 1. Bug: the page took any finite scale. Fixed: 2026-12-08"""
        stated = {"wall_Lightmap.exr": 0, "door_Lightmap.exr": -2.0, "lid_Lightmap.exr": "4"}

        def spoil_the_scales(gltf):
            media = ptk.SceneRecords.GLB_MEDIA
            for name, scale in stated.items():
                gltf["bufferViews"][media.view(gltf, name)]["extras"][media.scale] = scale

        glb = self._rewire(
            self._baked_room_glb(
                [("floor", [0], "room_Lightmap.exr")]
                + [(name.split("_")[0], [i + 1], name) for i, name in enumerate(stated)],
                maps={name: 2 * self.BAKE_VALUE for name in stated},
            ),
            spoil_the_scales,
        )
        found = self._load(glb)
        self.assertEqual(sorted(found["specs"]["lightmaps"]["unlit"]), ["door", "lid", "wall"])
        issues = {i["text"]: i.get("names") for i in found["specs"]["issues"]}
        self.assertEqual(
            sorted(issues.get("3 lightmaps the file carries could not be read") or []),
            sorted(stated),
            issues,
        )
        self.assertEqual(found["console_errors"], [], "a warning, not an error")

    @staticmethod
    def _drop_second_uv(gltf):
        for mesh in gltf["meshes"]:
            for primitive in mesh["primitives"]:
                primitive["attributes"].pop("TEXCOORD_1", None)

    def test_a_mesh_without_its_bakes_uv_set_is_named(self):
        """The other half: the set the binding names (the second, here)
        missing from the mesh reads one texel of the bake, and the load says
        so."""
        found = self._load(self._rewire(self._lightmapped_glb(), self._drop_second_uv))
        self.assertEqual(self._lit(found)["lightMapChannel"], 1)
        self.assertIn("no second UV set", found["issueLine"])
        self.assertIn("room", found["issueLine"])

    def test_the_page_measures_the_file_and_its_load(self):
        """Download and parse are timed apart -- a share link's slow first view
        is the download, a big GLB's is the parse -- and the first frame after
        the load, where the programs compile, once it has drawn."""
        glb = self._lightmapped_glb()

        def after_a_frame(server, page):
            page.wait_for_function(
                "() => window.__api.specs && window.__api.specs.load.firstFrameMs !== null",
                timeout=60_000,
            )
            return {
                "later": page.evaluate("() => window.__api.specs.load"),
                "status": page.evaluate(
                    "() => document.getElementById('status').textContent"
                ),
            }

        found = self._load(glb, then=after_a_frame)
        specs = found["specs"]
        self.assertEqual(specs["file"]["bytes"], os.path.getsize(glb))
        self.assertGreater(specs["file"]["jsonBytes"], 0)
        for phase in ("fetchMs", "parseMs", "setupMs"):
            self.assertGreaterEqual(specs["load"][phase], 0, phase)
        self.assertGreater(found["later"]["firstFrameMs"], 0)
        self.assertRegex(found["status"], r"^v1 · \d+(\.\d)? KB · updated ")

    def test_inspect_measures_frames_memory_and_the_file(self):
        """The packaged profiler, opened as a user opens it (the `i` key). The
        atlas both objects bake into is ONE image in GPU memory: each object
        samples it through its own rect, on its own texture, and counted per
        texture one atlas read as two."""
        glb = self._baked_room_glb(
            [
                ("left", [0], "room_Lightmap.exr", [0.5, 1.0, 0.0, 0.0]),
                ("right", [0], "room_Lightmap.exr", [0.5, 1.0, 0.5, 0.0]),
            ]
        )

        def open_inspect(server, page):
            page.keyboard.press("i")
            page.wait_for_function(
                "() => [...document.querySelectorAll('#panels .panel')]"
                ".some((p) => !p.hidden && p.textContent.includes('fps'))",
                timeout=60_000,
            )
            return {"panel": self._window_rows(page, "Inspect")}

        found = self._load(glb, scripts=["inspect"], then=open_inspect)
        self.assertEqual(found["console_errors"], [])
        rows = found["panel"]
        pairs = dict(zip(rows, rows[1:]))  # each label cell, to the cell after it
        for heading in ("Frame", "Model", "GPU memory (estimated)", "File", "Load"):
            self.assertIn(heading, rows)
        self.assertIn("2 of 2 objects lit", pairs["lightmaps"])
        self.assertIn("1 map", pairs["lightmaps"])
        self.assertRegex(pairs["textures"], r"· 1 image$")
        self.assertRegex(pairs["rate"], r"^\d+ fps")

    def test_copy_report_without_a_clipboard_logs_it_instead(self):
        """The clipboard exists only in a secure context, and the page is as
        validly opened over a plain-HTTP LAN address (where it says WebXR needs
        HTTPS). There `navigator.clipboard` is undefined: Copy Report threw in
        its click handler and said nothing. It logs the report and says so."""
        panel = "document.querySelector(\"#panels .window[data-category='Inspect']\")"

        def copy_without_a_clipboard(server, page):
            page.evaluate(
                "() => Object.defineProperty(navigator, 'clipboard',"
                " { value: undefined, configurable: true })"
            )
            page.keyboard.press("i")
            page.wait_for_function(f"() => !{panel}.hidden", timeout=30_000)
            page.click("#panels .window[data-category='Inspect'] footer button")
            page.wait_for_function(
                f"() => {panel}.querySelector('footer button').textContent"
                " !== 'Copy report'",
                timeout=10_000,
            )
            return {
                "label": page.evaluate(
                    f"() => {panel}.querySelector('footer button').textContent"
                )
            }

        found = self._load(
            self._lightmapped_glb(), scripts=["inspect"], then=copy_without_a_clipboard
        )
        self.assertEqual(found["label"], "Logged to console")
        self.assertEqual(found["console_errors"], [])

    #: Display levels (0-255) a BAKED rough dielectric's face may sit above or
    #: below the level the bake alone dictates (`bake_face_level`). With the
    #: environment published at zero that is the bake path itself -- divisor,
    #: sRGB decode, Lambert, ACES -- and 8-bit rounding is all that moves it.
    BAKE_PATH_TOLERANCE = 6
    #: With the environment at full, only its specular is left to move the same
    #: face, and at roughness 1 that is a few levels (measured: 5). With the
    #: environment's diffuse added on top -- the washed-out bake reported
    #: 2026-09-21 -- the face sat 44 levels above the bake at a QUARTER of the
    #: environment.
    ENV_SPECULAR_TOLERANCE = 20
    #: And the least a baked glossy METAL's face must move by between the two,
    #: its reflections at full strength: it has no diffuse for a bake to carry,
    #: so the environment is all it shows.
    ENV_REFLECTION_FLOOR = 60
    #: The least that metal's face must drop between each published
    #: baked-reflection level and the next one down (full -> quarter -> off).
    REFLECTION_LEVEL_STEP = 8

    def _face_with_and_without_environment(self, pbr, reflections=1.0):
        """Sample the fixture's face lit by the full environment, then again
        after republishing the same fixture with the environment published
        at zero in its own rendering policy. Returns (lit, unlit). Both
        publish *reflections* as the baked-reflection level (full, unless a
        test says otherwise -- the recipe's own default is a quarter)."""
        dark = self._lightmapped_glb(
            bake_value=1.0, pbr=pbr, environment=0.0, baked_reflections=reflections
        )

        def republish_dark(server, page):
            lit = page.evaluate("() => window.__sample()")
            server.publish(dark)
            page.wait_for_function("() => window.__probe.loads >= 2", timeout=180_000)
            return {"lit": lit, "unlit": page.evaluate("() => window.__sample()")}

        found = self._load(
            self._lightmapped_glb(
                bake_value=1.0, pbr=pbr, baked_reflections=reflections
            ),
            then=republish_dark,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["lightmapped"], 1, "fixture lost its bake")
        return found["lit"], found["unlit"]

    def test_a_baked_dielectric_takes_no_DIFFUSE_from_the_environment(self):
        """A lightmap already holds the surface's diffuse lighting, every light
        and the sky included, so the environment's irradiance added on top
        lights it twice. Measured on a production room: a quarter of the
        environment on top of the bake doubled every shadow and lifted every
        surface -- the washed-out look that gets reported as a bake regression.
        The environment stays (see the metal below) and is confined to the
        specular term, so the face of a rough dielectric barely moves with it.
        Asserted on the PIXELS the page draws: the fix is a shader edit, and
        the two ways a shader edit goes wrong -- a replace that matches nothing,
        a chunk that changed under it -- are silent to every property check."""
        lit, unlit = self._face_with_and_without_environment(
            {"metallicFactor": 0.0, "roughnessFactor": 1.0}
        )
        expected = bake_face_level(1.0)

        # The bake path itself, with nothing else in the render: what the file
        # says the surface receives is what reaches the screen.
        self.assertLess(
            abs(unlit - expected),
            self.BAKE_PATH_TOLERANCE,
            f"the bake alone lands at {unlit:.0f}, not the {expected:.0f} its "
            "irradiance dictates",
        )
        # Absolute rather than relative to `unlit`, because the defect this
        # pins was unreachable from the file: the old per-material dimming held
        # a baked material at a quarter of the environment whatever the policy
        # published, so lit and unlit agreed with each other while both sat
        # well above the bake.
        self.assertLess(
            abs(lit - expected),
            self.ENV_SPECULAR_TOLERANCE,
            f"the environment moved a baked matte face to {lit:.0f} from the "
            f"{expected:.0f} its bake dictates: its diffuse is landing on the bake",
        )

    def test_a_baked_metal_still_REFLECTS_the_environment(self):
        """The other half, and why the environment cannot simply go off for a
        baked model (as it once did): a lightmap carries no specular and no
        direction, so without the environment every metal, every gloss and
        every normal map on a baked surface renders dead flat. A glossy metal
        has no diffuse for the bake to hold; the environment is all it shows."""
        lit, unlit = self._face_with_and_without_environment(
            {"metallicFactor": 1.0, "roughnessFactor": 0.3}
        )

        self.assertGreater(
            lit - unlit,
            self.ENV_REFLECTION_FLOOR,
            f"a baked metal shows no environment ({unlit:.0f} -> {lit:.0f})",
        )

    def test_the_published_level_scales_a_baked_materials_reflections(self):
        """REGRESSION (2026-09-21): the export's Baked Reflections level reaches
        the pixels. A studio environment is brighter than the room a bake lit,
        so its reflections at full strength lifted the darkest baked surfaces
        of a production room from 0.06 to 0.22 of display. The level scales
        everything the environment gives a baked material -- measured on a
        glossy metal, which shows nothing else -- and at zero the face is the
        bake path alone, exactly as with the environment published off."""
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}
        steps = [
            (
                "quarter",
                self._lightmapped_glb(bake_value=1.0, pbr=pbr, baked_reflections=0.25),
            ),
            (
                "off",
                self._lightmapped_glb(bake_value=1.0, pbr=pbr, baked_reflections=0.0),
            ),
            ("dark", self._lightmapped_glb(bake_value=1.0, pbr=pbr, environment=0.0)),
        ]

        def republish(server, page):
            faces = {"full": page.evaluate("() => window.__sample()")}
            for loads, (name, glb) in enumerate(steps, start=2):
                server.publish(glb)
                page.wait_for_function(
                    f"() => window.__probe.loads >= {loads}", timeout=180_000
                )
                faces[name] = page.evaluate("() => window.__sample()")
            return faces

        found = self._load(
            self._lightmapped_glb(bake_value=1.0, pbr=pbr, baked_reflections=1.0),
            then=republish,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertGreater(
            found["full"] - found["quarter"],
            self.REFLECTION_LEVEL_STEP,
            f"full {found['full']:.0f} vs quarter {found['quarter']:.0f}",
        )
        self.assertGreater(
            found["quarter"] - found["off"],
            self.REFLECTION_LEVEL_STEP,
            f"quarter {found['quarter']:.0f} vs off {found['off']:.0f}",
        )
        self.assertLess(
            abs(found["off"] - found["dark"]),
            self.BAKE_PATH_TOLERANCE,
            f"level 0 left {found['off']:.0f} against the env-less "
            f"{found['dark']:.0f}: something still reflects",
        )

    def test_a_baked_reflection_follows_the_bake(self):
        """Lightmap-normalized reflections: a shadow reflects next to nothing.

        The environment is a studio, not the room the bake lit, so one level
        for every baked texel either lifts the shadows (full) or flattens the
        lit surfaces (a quarter -- measured on a production table, 2026-10-01:
        no visible reflection on its lit plastic and metal). Each texel's
        reflection is scaled by its bake against the studio's own irradiance,
        so a glossy metal -- which shows nothing BUT its reflections -- reads
        bright under a lit bake and dark under a shadowed one at one level.
        """
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}
        shadow = self._lightmapped_glb(bake_value=0.02, pbr=pbr, baked_reflections=1.0)

        def republish(server, page):
            lit = page.evaluate("() => window.__sample()")
            server.publish(shadow)
            page.wait_for_function("() => window.__probe.loads >= 2", timeout=180_000)
            return {"lit": lit, "shadow": page.evaluate("() => window.__sample()")}

        found = self._load(
            self._lightmapped_glb(bake_value=1.0, pbr=pbr, baked_reflections=1.0),
            then=republish,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertGreater(
            found["lit"] - found["shadow"],
            self.ENV_REFLECTION_FLOOR,
            f"a shadowed bake reflects like a lit one "
            f"({found['shadow']:.0f} vs {found['lit']:.0f})",
        )

    # ----------------------------------------------------- the reflection probe
    @staticmethod
    def _probe_image(directions, base=(0.5, 0.5, 0.5), width=64):
        """An equirectangular probe (the layout the page reads: u = 0.5 +
        atan2(z, x) / 2pi, v = 0.5 + asin(y) / pi, its top row +Y): *base*
        radiance everywhere, and each ``(direction, rgb)`` in *directions*
        painted over the 40-degree cap around that direction."""
        import numpy as np

        h, w = width // 2, width
        v = 1.0 - (np.arange(h) + 0.5) / h
        u = (np.arange(w) + 0.5) / w
        phi = (u - 0.5) * 2 * np.pi
        lat = (v - 0.5) * np.pi
        y = np.sin(lat)[:, None].repeat(w, 1)
        x = np.cos(lat)[:, None] * np.cos(phi)[None, :]
        z = np.cos(lat)[:, None] * np.sin(phi)[None, :]
        image = np.empty((h, w, 3), dtype=np.float32)
        image[...] = base
        for direction, rgb in directions:
            d = np.asarray(direction, dtype=float)
            d /= np.linalg.norm(d)
            cos = x * d[0] + y * d[1] + z * d[2]
            image[cos > np.cos(np.radians(40))] = rgb
        return image

    #: The exposure a probe test reads its colour at: the probes' radiances
    #: were chosen for a probe played at 1/pi, and it plays at 1 since
    #: 2026-11-07 (every lightmap drawn as stored), which puts a red room's
    #: reflection in the tone map's shoulder, near white. Read at 1/pi the
    #: frame is the one those thresholds were set on; the hue is the question.
    PROBE_EXPOSURE = 1 / math.pi

    def _probe_face(self, probe, facing=((0, 0, 1), (1, 0, 0)), **kw):
        """The fixture's baked GLOSSY METAL face, read head-on in colour and
        luminance -- its reflection is all a metal shows -- with *probe*, at
        :attr:`PROBE_EXPOSURE`."""
        kw.setdefault("exposure", self.PROBE_EXPOSURE)
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}
        glb = self._lightmapped_glb(
            bake_value=self.BAKE_VALUE, pbr=pbr, probe=probe, **kw
        )
        normal, tangent = facing

        def read(server, page):
            return {
                "rgb": page.evaluate(
                    f"() => window.__sampleFacing({list(normal)}, {list(tangent)}, true)"
                ),
            }

        found = self._load(glb, then=read)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["lightmapped"], 1, "fixture lost its bake")
        return found

    def test_a_baked_metal_reflects_the_rooms_own_probe_not_the_studio(self):
        """REGRESSION (2026-10-03): a baked metal showed only the page's studio.

        A lightmap is diffuse irradiance and a metal has no diffuse, so all a
        baked metal shows is what it reflects -- and it reflected a studio the
        bake never saw, at a level picked to keep that studio off the bake's
        shadows: a production table's metal housing rendered at 0.12 of
        Arnold's render of the same room. The bake now captures the room it
        lit as a probe, and the page reflects THAT: a room whose walls the
        face sees are red reflects red off a metal, where the studio is grey.
        """
        red_room = {
            "image": self._probe_image([], base=(1.5, 0.1, 0.1)),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        found = self._probe_face(red_room)
        r, g, b = found["rgb"]
        self.assertGreater(
            r - b, 40, f"the metal does not reflect the probe: {found['rgb']}"
        )
        self.assertTrue(
            found["specs"]["lightmaps"]["probe"],
            "the page does not say the probe is up",
        )
        self.assertIn("probe", found["statLines"][-1])
        # As captured, at 1: the probe holds radiance and every lightmap is
        # drawn as stored, texel x albedo (2026-11-07; 1/pi before).
        self.assertAlmostEqual(found["environment"]["intensity"], 1.0, places=4)
        self.assertTrue(
            all(m["programKey"].endswith("|probe") for m in found["materials"]),
            [m["programKey"] for m in found["materials"]],
        )

        studio = self._probe_face(None)
        r, g, b = studio["rgb"]
        self.assertLess(abs(r - b), 12, f"the studio is not grey: {studio['rgb']}")
        self.assertFalse(studio["specs"]["lightmaps"]["probe"])

    def test_a_probes_reflections_play_whole_whatever_the_studios_level(self):
        """The export's Baked Reflections level exists because the studio is
        brighter than the room the bake lit. The probe IS that room: published
        at 0 or 1, a baked metal reflects it the same."""
        room = {
            "image": self._probe_image([], base=(0.9, 0.9, 0.9)),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        full = self._probe_face(room, baked_reflections=1.0)["rgb"]
        off = self._probe_face(room, baked_reflections=0.0)["rgb"]
        self.assertGreater(sum(full) / 3, 60, f"no reflection at all: {full}")
        self.assertLess(
            max(abs(a - b) for a, b in zip(full, off)),
            self.BAKE_PATH_TOLERANCE,
            f"the studio's level reached the probe's reflections: {full} vs {off}",
        )

    def test_a_probe_reflection_is_box_projected_onto_the_room(self):
        """One probe stands for a whole room, so a reflection ray is followed
        to where it leaves the probe's box and the probe read toward THAT point
        from where it was captured. Here the face sits at the model's origin
        reflecting +Z, the probe far off along -X: unprojected it reads the
        probe's +Z (blue); projected, the ray leaves the box half a meter
        ahead of the face, which the probe sees almost along +X (red). The
        projection is a shader edit, silent if its line moves -- hence pixels.
        """
        image = self._probe_image(
            [((1, 0, 0), (2.0, 0.05, 0.05)), ((0, 0, 1), (0.05, 0.05, 2.0))]
        )
        boxed = {
            "image": image,
            "position": [-3.0, 0.0, 0.0],
            "box": [[-4.0, -0.5, -0.5], [0.5, 0.5, 0.5]],
        }
        r, g, b = self._probe_face(boxed)["rgb"]
        self.assertGreater(r - b, 40, f"the boxed probe did not project: {[r, g, b]}")
        distant = dict(boxed, box=None)
        r, g, b = self._probe_face(distant)["rgb"]
        self.assertGreater(
            b - r, 40, f"the distant probe was projected anyway: {[r, g, b]}"
        )

    #: The fixture's face read from in front of it and *rise* above (or, negative,
    #: below) its normal, in the model's own axes: a mirror seen from below
    #: shows what is above it. The face is turned to its own axes first
    #: (``__sampleFacing`` along +Z), where the probe's axes are the world's.
    SLANT_JS = """(rise) => {
      window.__sampleFacing([0, 0, 1], [1, 0, 0], true);
      const { camera } = window.__api;
      const centre = camera.position.clone();
      centre.z -= 1;
      camera.position.set(centre.x, centre.y + rise, centre.z + 1);
      camera.lookAt(centre);
      camera.updateMatrixWorld();
      return window.__sampleRGB();
    }"""

    def test_a_probe_is_read_the_right_way_up_from_either_encoding(self):
        """The probe rides as OpenEXR (2026-12-05), which three.js' EXRLoader
        hands rows bottom-up where its RGBELoader handed Radiance top-down: the
        page turns an OpenEXR's rows (``decodeProbe``), so a metal seen from
        below reflects the probe's sky and one seen from above its floor --
        and a file written before, whose view states Radiance, reads the same.
        A flip swaps the two, which no probe test's level or side cap shows."""
        import numpy as np

        image = np.empty((32, 64, 3), dtype=np.float32)
        image[:16] = (0.05, 0.05, 2.0)  # the top rows: +Y, the sky, blue
        image[16:] = (2.0, 0.05, 0.05)  # the floor, red
        room = {"image": image, "position": [0.0, 0.0, 0.0], "box": None}
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}

        def read(server, page):
            return {
                "below": page.evaluate(self.SLANT_JS, -1),
                "above": page.evaluate(self.SLANT_JS, 1),
            }

        for radiance in (False, True):
            with self.subTest(radiance=radiance):
                glb = self._lightmapped_glb(
                    bake_value=self.BAKE_VALUE,
                    pbr=pbr,
                    probe=room,
                    exposure=self.PROBE_EXPOSURE,
                    radiance=radiance,
                )
                found = self._load(glb, then=read)
                self.assertEqual(found["console_errors"], [])
                self.assertTrue(found["specs"]["lightmaps"]["probe"], "the probe is not up")
                r, g, b = found["below"]
                self.assertGreater(b - r, 40, f"seen from below, the metal does not reflect the sky (blue): {[r, g, b]}")
                r, g, b = found["above"]
                self.assertGreater(r - b, 40, f"seen from above, the metal does not reflect the floor (red): {[r, g, b]}")

    def test_a_probe_the_page_cannot_read_is_reported_and_the_studio_stays(self):
        """Damaged bytes in the probe's view: the load says so, and the model
        renders under the studio as before rather than going unlit."""
        glb = self._lightmapped_glb(
            pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3},
            probe={"image": self._probe_image([]), "position": [0, 0, 0], "box": None},
        )
        with ptk.MeshConvert.open_glb(glb) as edit:
            record = edit.gltf["extras"][ptk.SceneRecords.LIGHTMAPS.key]
            view = edit.gltf["bufferViews"][
                ptk.SceneRecords.GLB_MEDIA.view(edit.gltf, record["probe"]["map"])
            ]
            start, length = int(view.get("byteOffset", 0)), int(view["byteLength"])
            data = bytearray(edit.bin_data)
            data[start : start + length] = bytes(length)
            edit.replace_rest(bytes(data))
        found = self._load(glb)
        self.assertEqual(found["console_errors"], [])
        self.assertFalse(found["specs"]["lightmaps"]["probe"])
        self.assertIn("reflection probe not loaded", found["issueLine"] or "")
        self.assertAlmostEqual(found["environment"]["intensity"], 1.0, places=4)

    def test_a_probe_two_views_hold_is_said_once_as_held(self):
        """A probe map two bufferViews hold is held by neither (``GlbMedia``):
        the lightmaps' bind says so by the record's name, and the probe's load
        does not say it again as a file the delivery does not carry -- the file
        is there, twice, and exporting again is not its cure. Added: 2026-12-05"""
        glb = self._lightmapped_glb(
            pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3},
            probe={"image": self._probe_image([]), "position": [0, 0, 0], "box": None},
        )
        media = ptk.SceneRecords.GLB_MEDIA
        with ptk.MeshConvert.open_glb(glb) as edit:
            name = edit.gltf["extras"][ptk.SceneRecords.LIGHTMAPS.key]["probe"]["map"]
            view = edit.gltf["bufferViews"][media.view(edit.gltf, name)]
            edit.gltf["bufferViews"].append(dict(view, name=name.upper()))
            edit.dirty = True
        found = self._load(glb)
        self.assertEqual(found["console_errors"], [])
        self.assertFalse(found["specs"]["lightmaps"]["probe"])
        issues = {i["text"]: i.get("names") for i in found["specs"]["issues"]}
        self.assertEqual(
            issues.get("1 file the record names is held by several bufferViews: none is read"),
            [name],
            issues,
        )
        self.assertFalse([text for text in issues if "does not carry" in text], issues)

    # -------------------------------------------- the Environment window
    #: The page's read of what lights the model, after the last change.
    ENVIRONMENT_LOOK_JS = """() => {
      const api = window.__api;
      const keys = [];
      api.model.traverse((n) => {
        if (n.isMesh) for (const m of [].concat(n.material)) keys.push(m.customProgramCacheKey());
      });
      return {
        rgb: window.__sampleFacing([0, 0, 1], [1, 0, 0], true),
        maps: api.environment.maps.map((m) => [m.name, m.active]),
        keys,
        hud: [...document.getElementById('stats').children].map((n) => n.textContent),
        on: api.environment.probe ? api.environment.probe.on : null,
        specsOn: api.specs.probe ? api.specs.probe.on : null,
        intensity: api.scene.environmentIntensity,
      };
    }"""

    def _flip_probe(self, page):
        """The Environment menu's probe switch, flipped as a user flips it --
        and the menu shut again, as a user leaves it."""
        self._press(page, "Environment", "Reflection probe")
        page.keyboard.press("Escape")

    def test_the_environment_window_turns_the_probe_off_and_on(self):
        """The switch the probe belongs behind -- not Inspect's: off, a baked
        metal reflects the page's studio and its materials draw on the
        programs a file without a probe gets, which is a preview the export
        can produce (the bake's own switch) and what makes a frame timed
        either way the probe's cost alone. The studio is built for the off
        state and freed again with the probe back: held beside a probe it
        lit nothing, at 6.3 MB. Added: 2026-10-04"""
        red_room = {
            "image": self._probe_image([], base=(1.5, 0.1, 0.1)),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        glb = self._lightmapped_glb(
            bake_value=self.BAKE_VALUE,
            pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3},
            probe=red_room,
            exposure=self.PROBE_EXPOSURE,
        )

        def flip(server, page):
            looks = {"on": page.evaluate(self.ENVIRONMENT_LOOK_JS)}
            self._flip_probe(page)
            looks["off"] = page.evaluate(self.ENVIRONMENT_LOOK_JS)
            looks["offRows"] = self._window_rows(page, "Environment")
            self._flip_probe(page)
            looks["again"] = page.evaluate(self.ENVIRONMENT_LOOK_JS)
            return looks

        found = self._load(glb, then=flip)
        self.assertEqual(found["console_errors"], [])
        on, off, again = found["on"], found["off"], found["again"]
        for look in (on, again):
            r, g, b = look["rgb"]
            self.assertGreater(r - b, 40, f"the probe is not up: {look['rgb']}")
            self.assertEqual(look["maps"], [["probe", True]], "the studio was kept")
            self.assertTrue(
                all(k.endswith("|probe") for k in look["keys"]), look["keys"]
            )
            self.assertIn("probe", look["hud"][-1])
            self.assertAlmostEqual(look["intensity"], 1.0, places=4)
            self.assertIs(look["on"], True)
        r, g, b = off["rgb"]
        self.assertLess(
            abs(r - b), 12, f"the studio is not what lights it: {off['rgb']}"
        )
        self.assertEqual(sorted(off["maps"]), [["probe", False], ["studio", True]])
        self.assertFalse(any(k.endswith("|probe") for k in off["keys"]), off["keys"])
        self.assertIn("probe off", off["hud"][-1])
        self.assertAlmostEqual(off["intensity"], 1.0, places=4)
        self.assertEqual((off["on"], off["specsOn"]), (False, False))
        self.assertIn("the studio (probe off)", found["offRows"])

    def test_a_highlight_copy_is_the_probe_its_materials_reflect(self):
        """The bake's lights reach a deliverable as highlights drawn into copies
        of its probe (``probe.highlights``): a copy is complete -- the probe
        box-filtered to its size plus its layer -- and the materials the nodes
        it names wear reflect it as their own envMap while the probe is up --
        one lookup, as every other material reads the probe. Here the room is
        grey and the copy's layer (half the probe's size, as an unbaked
        object's is) red: the face its node wears reads red; a copy naming no
        node of it leaves it grey; switched off, the studio lights it, and
        back on, the copy.
        Added: 2026-10-19"""
        import numpy as np

        grey = {
            "image": self._probe_image([], base=(0.5, 0.5, 0.5), width=128),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        red = np.zeros((32, 64, 3), np.float32)
        red[...] = (1.5, 0.0, 0.0)
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}

        def flip(server, page):
            looks = {"on": page.evaluate(self.ENVIRONMENT_LOOK_JS)}
            self._flip_probe(page)
            looks["off"] = page.evaluate(self.ENVIRONMENT_LOOK_JS)
            self._flip_probe(page)
            looks["again"] = page.evaluate(self.ENVIRONMENT_LOOK_JS)
            looks["copies"] = page.evaluate(
                "async () => (await import(new URL('kernel/probe.js', document.baseURI).href)).probeState().copies"
            )
            return looks

        found = self._load(
            self._lightmapped_glb(
                pbr=pbr, probe=grey,
                highlights=[{"image": red, "materials": ["room_MAT"]}],
                exposure=self.PROBE_EXPOSURE,
            ),
            then=flip,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["copies"], 1)
        for look in (found["on"], found["again"]):
            r, g, b = look["rgb"]
            self.assertGreater(r - b, 40, f"the copy is not what the face reflects: {look['rgb']}")
            self.assertEqual(look["maps"], [["probe", True], ["probe copy", True]])
        r, g, b = found["off"]["rgb"]
        self.assertLess(abs(r - b), 12, f"the copy outlived the probe: {found['off']['rgb']}")
        self.assertIn(["probe copy", False], found["off"]["maps"])

        other = self._probe_face(grey, highlights=[{"image": red, "materials": ["other_MAT"]}])
        r, g, b = other["rgb"]
        self.assertLess(abs(r - b), 12, f"a copy reached a material it does not name: {other['rgb']}")

    #: A device whose WebGL cannot filter 32-bit float textures
    #: (``OES_texture_float_linear``, absent on many phone GPUs): such a
    #: texture sampled with linear filtering reads black.
    NO_FLOAT_FILTERING_JS = """
      for (const proto of [WebGL2RenderingContext.prototype, WebGLRenderingContext.prototype]) {
        const getExtension = proto.getExtension;
        proto.getExtension = function (name) {
          return name === 'OES_texture_float_linear' ? null : getExtension.call(this, name);
        };
        const supported = proto.getSupportedExtensions;
        proto.getSupportedExtensions = function () {
          return (supported.call(this) || []).filter((name) => name !== 'OES_texture_float_linear');
        };
      }
    """

    def test_a_highlight_copy_lights_a_device_that_cannot_filter_float(self):
        """REGRESSION (2026-10-19): a probe with highlight copies went up as
        32-bit float textures (decoded so, to sum each copy exactly), which a
        GPU without ``OES_texture_float_linear`` samples as black: on such a
        device the room and every copy reflected nothing. Where floats do not
        filter, the probe and its copies go up as half floats, as a probe
        without copies always has."""
        import numpy as np

        grey = {
            "image": self._probe_image([], base=(0.5, 0.5, 0.5), width=128),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        red = np.zeros((32, 64, 3), np.float32)
        red[...] = (1.5, 0.0, 0.0)
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}

        def read(server, page):
            return {
                "rgb": page.evaluate("() => window.__sampleFacing([0, 0, 1], [1, 0, 0], true)"),
                "floatLinear": page.evaluate(
                    "() => window.__api.renderer.extensions.has('OES_texture_float_linear')"
                ),
            }

        found = self._load(
            self._lightmapped_glb(
                pbr=pbr, probe=grey,
                highlights=[{"image": red, "materials": ["room_MAT"]}],
                exposure=self.PROBE_EXPOSURE,
            ),
            then=read,
            init=self.NO_FLOAT_FILTERING_JS,
        )
        self.assertFalse(found["floatLinear"], "the device emulation did not take")
        self.assertEqual(found["console_errors"], [])
        r, g, b = found["rgb"]
        self.assertGreater(r - b, 40, f"the copy reflects nothing on this device: {found['rgb']}")

    def test_a_highlight_copy_too_narrow_to_prefilter_is_reported(self):
        """three.js' PMREM prefilters nothing narrower than a 16-texel cube
        face (a 64-wide equirect): a narrower copy came back as no map, and
        its materials reflected the probe as captured with nothing said. It
        is skipped and the load says why. Added: 2026-10-19"""
        import numpy as np

        grey = {
            "image": self._probe_image([], base=(0.5, 0.5, 0.5), width=64),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        red = np.zeros((16, 32, 3), np.float32)
        red[...] = (1.5, 0.0, 0.0)
        found = self._probe_face(grey, highlights=[{"image": red, "materials": ["room_MAT"]}])
        texts = [issue["text"] for issue in found["specs"]["issues"]]
        self.assertTrue(any("probe highlight copy skipped" in t for t in texts), texts)

    def test_the_studio_comes_back_for_a_file_without_a_probe(self):
        """Freed while a probe lit the model, the studio is built again when
        the next push carries none -- and the window says so, the menu's
        switches gone with the probe."""
        room = {"image": self._probe_image([]), "position": [0, 0, 0], "box": None}
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}

        def after(server, page):
            return {
                "maps": page.evaluate(
                    "() => window.__api.environment.maps.map((m) => [m.name, m.active])"
                ),
                "rows": self._window_rows(page, "Environment"),
                "items": self._menu_items(page, "Environment"),
            }

        found = self._load(
            self._lightmapped_glb(pbr=pbr, probe=room),
            then_publish=self._lightmapped_glb(pbr=pbr),
            then=after,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["maps"], [["studio", True]])
        self.assertIn("the studio (three.js RoomEnvironment)", found["rows"])
        # The probe's switches apply only while there is a probe.
        self.assertEqual(found["items"], [["Lighting details", ""]])

    #: A relight's half-float image (relight.js `HalfImage`): 1.0 everywhere.
    HALF_ONE_JS = "(w, h) => ({width: w, height: h, data: new Uint16Array(w * h * 4).fill(0x3c00)})"

    def test_a_restore_takes_down_a_probe_the_file_does_not_carry(self):
        """REGRESSION (2026-10-19): ``viewer.lighting.restore()`` put back only
        a probe the file carries, so a file without one kept the probe a
        relight swapped in -- "the file as it ships" (``LookCapture.file_frame``)
        lit by the swap's room."""

        def swap_then_restore(server, page):
            return page.evaluate(
                f"""async () => {{
                  const half = {self.HALF_ONE_JS};
                  const {{lighting, environment}} = window.__api;
                  const before = Boolean(environment.probe);
                  lighting.relight({{maps: {{}}, probe: {{...half(4, 2), position: [0, 0, 0], box: null}}}});
                  const swapped = Boolean(environment.probe);
                  await lighting.restore();
                  return {{probeBefore: before, probeSwapped: swapped, probeAfter: Boolean(environment.probe)}};
                }}"""
            )

        found = self._load(self._lightmapped_glb(), then=swap_then_restore)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(
            (found["probeBefore"], found["probeSwapped"], found["probeAfter"]),
            (False, True, False),
        )

    def test_a_restore_outrun_by_a_new_model_leaves_it_alone(self):
        """REGRESSION (2026-10-19): ``restore()`` decodes the file's probe
        (async) and then put it up for whatever model was current by then --
        a push that landed meanwhile got the OLD file's probe and copies over
        its own, and a probe decoded for no model freed its prefiltered map
        but not its highlight copies. Outrun, the restore frees what it
        decoded and leaves the page to the newer load."""
        import numpy as np

        grey = {
            "image": self._probe_image([], base=(0.5, 0.5, 0.5), width=128),
            "position": [0.0, 0.0, 0.0],
            "box": None,
        }
        red = np.zeros((32, 64, 3), np.float32)
        red[...] = (1.5, 0.0, 0.0)

        def outrun(server, page):
            return page.evaluate(
                f"""async () => {{
                  const half = {self.HALF_ONE_JS};
                  const api = window.__api;
                  const model = await import(new URL('kernel/model.js', document.baseURI).href);
                  api.lighting.relight({{maps: {{}}, probe: {{...half(64, 32), position: [0, 0, 0], box: null}}}});
                  const swapped = api.environment.probe.width ?? null;
                  const restoring = api.lighting.restore();
                  model.setModel(new api.THREE.Group());  // a newer load takes the page
                  await restoring;
                  return {{swapped, after: api.environment.probe ? api.environment.probe.width ?? null : 'none'}};
                }}"""
            )

        found = self._load(
            self._lightmapped_glb(
                probe=grey,
                highlights=[{"image": red, "materials": ["room_MAT"]}],
            ),
            then=outrun,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertIsNone(found["swapped"], "a relight's probe carries no file width")
        self.assertIsNone(found["after"], "the outrun restore put the old file's probe up")

    def test_a_material_a_relight_leaves_out_wears_its_own_map_again(self):
        """REGRESSION (2026-10-19): a material one relight named and the next
        did not kept the first swap's texture after that swap was freed -- its
        light, re-uploaded on the next draw and never freed again. Left out of
        a swap, a material wears the file's own map."""

        def swap_twice(server, page):
            return page.evaluate(
                f"""() => {{
                  const half = {self.HALF_ONE_JS};
                  const api = window.__api;
                  let material = null;
                  api.model.traverse((n) => {{ if (n.isMesh && !material) material = n.material; }});
                  const own = material.lightMap;
                  const level = material.lightMapIntensity;
                  const first = api.lighting.relight({{maps: {{[material.name]: 'a'}}, images: {{a: half(2, 2)}}}});
                  const swapped = material.lightMap !== own;
                  const second = api.lighting.relight({{maps: {{}}}});
                  return {{
                    swaps: [first, second],
                    swapped,
                    ownBack: material.lightMap === own && material.lightMapIntensity === level,
                  }};
                }}"""
            )

        found = self._load(self._lightmapped_glb(), then=swap_twice)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["swaps"], [1, 0])
        self.assertTrue(found["swapped"], "the first relight must take the map")
        self.assertTrue(found["ownBack"], "left out, the material kept the freed swap")

    def test_an_uncapped_shot_reflects_the_environment_whole(self):
        """``LookCapture.shoot(uncap=[...])``: a baked material the patterns
        name reflects its environment whole for the frame, without the
        lightmap's per-texel normalization -- a dim bake under the studio
        reflects next to nothing capped and its full reflection uncapped --
        and the next frame is capped again. Read off the binding the page
        holds (its ``lightMap``): a flag nothing sets left it inert.
        Added: 2026-11-07"""
        glb = self._lightmapped_glb(
            bake_value=0.02, pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3}
        )

        # Head-on to the fixture's one face (the XY plane), in model space.
        camera = {"pos": [0.3333, 0.3333, 1.0], "target": [0.3333, 0.3333, 0.0], "up": [0, 1, 0], "vfov": 20}

        def shoot(server, page):
            url = next(u for u in server.manifest()["scripts"] if "look_capture" in u)
            frames = {}
            for label, uncap in (("capped", []), ("uncapped", [".*"]), ("again", [])):
                frames[label] = page.evaluate(
                    """async ([url, uncap, camera]) => {
                      const m = await import(new URL(url, document.baseURI).href);
                      const shot = m.shot({ mode: 'linear', uncap, camera, scale: 0.25 });
                      const b64 = shot.split(':')[2];
                      const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
                      const half = new Uint16Array(bytes.buffer);
                      const THREE = window.__api.THREE;
                      let sum = 0;
                      for (let i = 0; i < half.length; i++) sum += THREE.DataUtils.fromHalfFloat(half[i]);
                      return sum / half.length;
                    }""",
                    [url, uncap, camera],
                )
            return frames

        found = self._load(glb, scripts=("look_capture",), then=shoot)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["lightmapped"], 1, "fixture lost its bake")
        capped, uncapped, again = (found[k] for k in ("capped", "uncapped", "again"))
        # Measured: 0.009 capped, 0.46 uncapped.
        self.assertGreater(uncapped, capped * 10, (capped, uncapped))
        self.assertAlmostEqual(again, capped, places=4)

    def test_the_environment_window_states_the_level_the_probe_plays_at(self):
        """REGRESSION (2026-10-04): the window named the bake's unit whatever
        the deliverable published, while the page plays its
        `environment.probeIntensity` -- a producer's own level was reported as
        the unit. It now gives the level played, named as the bake's unit
        only when it is that one: 1, as captured (2026-11-07; 1/π before)."""
        room = {"image": self._probe_image([]), "position": [0, 0, 0], "box": None}
        pbr = {"metallicFactor": 1.0, "roughnessFactor": 0.3}

        def read(server, page):
            return {
                "rows": self._window_rows(page, "Environment"),
                "intensity": page.evaluate(
                    "() => window.__api.scene.environmentIntensity"
                ),
            }

        for published, level, played in (
            (None, "1.00 (as captured: the bake's units)", 1.0),
            (0.5, "0.50", 0.5),
        ):
            with self.subTest(published=published):
                glb = self._lightmapped_glb(
                    pbr=pbr, probe=room, probe_intensity=published
                )
                found = self._load(glb, then=read)
                self.assertEqual(found["console_errors"], [])
                rows = found["rows"]
                self.assertEqual(rows[rows.index("level") + 1], level, rows)
                self.assertAlmostEqual(found["intensity"], played, places=4)

    def test_inspect_counts_the_probe_in_memory_the_file_and_the_load(self):
        """The probe's cost where Inspect reads cost: its environment map in
        GPU memory (and the studio's, while the probe is switched off), its
        bytes in the file, its decode and prefilter inside the load's setup,
        and whether it is on. Before, the bytes fell into an unshown "other",
        no environment map was counted, and the load folded it into setup."""
        room = {
            "image": self._probe_image([]),
            "position": [0.0, 0.0, 0.0],
            "box": [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]],
        }
        glb = self._lightmapped_glb(
            pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3}, probe=room
        )

        def values(rows, key):
            return [b for a, b in zip(rows, rows[1:]) if a == key]

        def read(server, page):
            page.keyboard.press("i")
            page.wait_for_function(
                "() => !document.querySelector(\"#panels .window[data-category='Inspect']\").hidden",
                timeout=30_000,
            )
            # It repaints at most every 250 ms: wait for the paint that says so.
            painted = (
                "(text) => [...document.querySelectorAll("
                "\"#panels .window[data-category='Inspect'] .rows > div\")]"
                ".some((n) => n.textContent.includes(text))"
            )
            page.wait_for_function(painted, arg="reflection probe on", timeout=30_000)
            on = self._window_rows(page, "Inspect")
            self._flip_probe(page)
            page.wait_for_function(painted, arg="(idle)", timeout=30_000)
            off = self._window_rows(page, "Inspect")
            sizes = page.evaluate(
                "() => window.__api.environment.maps.map((m) =>"
                " [m.name, m.texture.image.width, m.texture.image.height])"
            )
            return {"on": on, "off": off, "sizes": sizes}

        found = self._load(glb, scripts=["inspect"], then=read)
        self.assertEqual(found["console_errors"], [])
        on, off = found["on"], found["off"]
        model, memory = values(on, "environment")
        self.assertEqual(model, "reflection probe on · 64 × 32")
        self.assertRegex(memory, r"^\d+(\.\d)? KB · probe \d+(\.\d)? KB$")
        self.assertRegex(
            values(on, "reflection probe")[0], r"^\d+(\.\d)? (B|KB|MB) \(\d+%\)$"
        )
        self.assertRegex(
            values(on, "probe")[0],
            r"^[\d.]+ ms of setup · decode [\d.]+ ms · prefilter [\d.]+ ms$",
        )
        model, memory = values(off, "environment")
        self.assertEqual(model, "reflection probe off (studio) · 64 × 32")
        self.assertIn("probe ", memory)
        self.assertIn("(idle)", memory)
        self.assertIn("studio 6.0 MB", memory)
        # three.js' PMREM target: 3 x max(cube, 112) by 4 x cube, the studio's
        # cube 256 and a 64-texel equirect's a quarter of its width.
        self.assertEqual(
            sorted(found["sizes"]), [["probe", 336, 64], ["studio", 768, 1024]]
        )

    def test_the_bar_carries_one_menu_per_category(self):
        """What the page offers, sorted: one bar button per category, each a
        dropdown of its items, rather than a button per script -- the
        turntable's switch in View beside the page's own Frame model,
        the still in Export beside the GLB, the profiler's window in Inspect,
        the lighting window in Environment. A key an item owns drives it with
        the menu shut, a window shuts from its own header too, and an item
        that asks puts its prompt up with the menu gone."""
        turntable = "#menus .menu[data-category='View'] .item:has-text('Turntable')"

        def drive(server, page):
            bar = page.evaluate(
                "() => [...document.querySelectorAll('#controls button')]"
                ".filter((b) => !b.closest('[hidden]')).map((b) => b.textContent.trim())"
            )
            menus = {
                category: self._menu_items(page, category)
                for category in ("View", "Environment", "Inspect", "Export")
            }
            spinning = page.get_attribute(turntable, "aria-checked")
            page.keyboard.press("t")
            after_t = page.get_attribute(turntable, "aria-checked")
            inspect = self._open_window(page, "Inspect")
            opened = page.is_visible(inspect)
            page.click(f"{inspect} header .close")
            closed = page.is_hidden(inspect)
            self._press(page, "Export", "Image")
            prompt = page.is_visible("#dialog:not([hidden])")
            dropdown = page.is_visible("#menus .menu[data-category='Export']")
            page.click("#dialogCancel")
            return {
                "bar": bar,
                "menus": menus,
                "spinning": spinning,
                "afterT": after_t,
                "opened": opened,
                "closed": closed,
                "prompt": prompt,
                "dropdown": dropdown,
            }

        found = self._load(
            self._lightmapped_glb(),
            scripts=["turntable", "inspect", "snapshot"],
            then=drive,
        )
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(found["bar"], ["View", "Environment", "Inspect", "Export"])
        self.assertEqual(
            found["menus"],
            {
                "View": [["Frame model", "F"], ["Turntable", "T"]],
                "Environment": [["Lighting details", ""]],
                "Inspect": [["Performance", "I"]],
                "Export": [["GLB", ""], ["Image…", ""]],
            },
        )
        self.assertEqual((found["spinning"], found["afterT"]), ("true", "false"))
        self.assertTrue(found["opened"])
        self.assertTrue(found["closed"])
        self.assertTrue(found["prompt"], "Export image did not ask for its size")
        self.assertFalse(found["dropdown"], "the menu stayed open behind the prompt")

    def test_a_menu_is_walked_and_shut_from_the_keyboard(self):
        """The menubar's keys: arrows walk the open dropdown and step to the
        next category's, Escape shuts it back onto its bar button, a press
        outside shuts it -- and a key a second item claims stays the first
        one's, the second left without it rather than both firing."""
        view = "#menus .menu[data-category='View']"
        environment = "#menus .menu[data-category='Environment']"

        def drive(server, page):
            focused = "() => document.activeElement.textContent"
            page.click("#categories button[data-category='View']")
            page.keyboard.press("ArrowDown")
            first = page.evaluate(focused)
            page.keyboard.press("ArrowDown")
            second = page.evaluate(focused)
            page.keyboard.press("ArrowRight")
            stepped = (page.is_hidden(view), page.is_visible(environment))
            page.keyboard.press("Escape")
            shut = page.is_hidden(environment)
            on_button = page.evaluate("() => document.activeElement.dataset.category")
            page.click("#categories button[data-category='View']")
            page.mouse.click(5, 300)  # the canvas: outside the dropdown
            outside = page.is_hidden(view)
            page.evaluate(
                """() => window.__api.menu('View').add('action', {
                  label: 'Second claim', key: 'f', run: () => { window.__second = true; },
                })"""
            )
            page.keyboard.press("f")
            return {
                "first": first,
                "second": second,
                "stepped": stepped,
                "shut": shut,
                "onButton": on_button,
                "outside": outside,
                "secondRan": page.evaluate("() => window.__second === true"),
                "items": self._menu_items(page, "View"),
            }

        found = self._load(self._lightmapped_glb(), scripts=["turntable"], then=drive)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(
            (found["first"], found["second"]), ("Frame modelF", "TurntableT")
        )
        self.assertEqual(found["stepped"], (True, True))
        self.assertTrue(found["shut"])
        self.assertEqual(found["onButton"], "Environment")
        self.assertTrue(found["outside"])
        self.assertFalse(found["secondRan"], "a second claim on 'f' fired")
        self.assertIn(["Second claim", ""], found["items"])

    def test_the_parts_of_a_scene_load_together_and_each_can_be_hidden(self):
        """Several files are the parts of one scene: loaded together under one
        model, each at its authored place, its bake bound by its own manifest
        and its clips in the one picker -- bound to ITS nodes by uuid, since a
        name is unique within a file only. View hides a part (and a push
        keeps it hidden, by name); Export saves each under its own name."""
        parts = [self._lightmapped_glb(), self._animated_glb()]

        def drive(server, page):
            state = page.evaluate(
                """() => {
                  const api = window.__api;
                  const second = api.parts[1];
                  const ids = new Set();
                  second.model.traverse((n) => ids.add(n.uuid));
                  return {
                    names: api.parts.map((p) => p.name),
                    under: api.parts.every((p) => p.model.parent === api.model),
                    rebound: second.gltf.animations.every((clip) => clip.tracks.every(
                      (t) => ids.has(viewer_node(t.name)))),
                    status: document.getElementById('status').textContent,
                  };
                  function viewer_node(name) {
                    return api.THREE.PropertyBinding.parseTrackName(name).nodeName;
                  }
                }"""
            )
            menus = {c: self._menu_items(page, c) for c in ("View", "Export")}
            self._press(page, "View", state["names"][1])
            page.keyboard.press("Escape")
            hidden = page.evaluate(
                "() => window.__api.parts.map((p) => p.model.visible)"
            )
            server.publish_parts(parts)
            page.wait_for_function("() => window.__probe.loads >= 2", timeout=180_000)
            kept = page.evaluate("() => window.__api.parts.map((p) => p.model.visible)")
            stem = pathlib.Path(state["names"][0]).stem
            with page.expect_download() as download:
                self._press(page, "Export", f"GLB: {stem}.glb")
            # What the probe found of the two parts, before the push below
            # replaces it with the lone file's.
            state = {**page.evaluate("() => window.__probe"), **state}
            # The first hidden too, then pushed ALONE: one file has no View
            # switch to bring it back, so a name hidden among parts must not
            # hide it.
            self._press(page, "View", state["names"][0])
            page.keyboard.press("Escape")
            server.publish_parts(parts[:1])
            page.wait_for_function("() => window.__probe.loads >= 3", timeout=180_000)
            alone = page.evaluate(
                "() => window.__api.parts.map((p) => p.model.visible)"
            )
            state.update(
                menus=menus,
                hidden=hidden,
                kept=kept,
                alone=alone,
                saved=download.value.suggested_filename,
                stem=stem,
            )
            return state

        found = self._load(parts, then=drive)
        self.assertEqual(found["console_errors"], [])
        # Both fixtures are called alike, so the second is numbered: the page
        # tells parts apart by name.
        first = pathlib.Path(parts[0]).name
        self.assertEqual(pathlib.Path(parts[1]).name, first)
        stem, suffix = first.rsplit(".", 1)
        names = [first, f"{stem} (2).{suffix}"]
        self.assertEqual(found["names"], names)
        self.assertTrue(found["under"])
        self.assertTrue(found["rebound"], "a part's clip is bound by a shared name")
        self.assertIn("2 files", found["status"])
        self.assertEqual(found["lightmapped"], 1, "the first part's bake is unbound")
        self.assertEqual(found["clipCount"], 2, "the second part's clips are missing")
        self.assertEqual(
            found["menus"]["View"],
            [["Frame model", "F"], [names[0], ""], [names[1], ""]],
        )
        # Beside the playblast the animated part activates.
        self.assertEqual(
            [
                label
                for label, _key in found["menus"]["Export"]
                if label.startswith("GLB")
            ],
            [f"GLB: {pathlib.Path(name).stem}.glb" for name in names],
        )
        self.assertEqual(found["hidden"], [True, False])
        self.assertEqual(found["kept"], [True, False], "a push showed the hidden part")
        self.assertEqual(found["alone"], [True], "a lone file stayed hidden")
        self.assertEqual(found["saved"], f"{found['stem']}.glb")

    def test_the_playing_shots_description_is_captioned_on_request(self):
        """View ▸ Clip descriptions: the note the DCC's Shots panel recorded for
        the shot on screen, over the view -- offered only when a clip has one,
        on until switched off, and gone on a shot that states none."""

        def drive(server, page):
            items = self._menu_items(page, "View")
            page.evaluate("() => window.__api.playClip('SHOT_B')")
            page.wait_for_selector("#caption:not([hidden])", timeout=30_000)
            shown = page.eval_on_selector("#caption", "el => el.textContent")
            self._press(page, "View", "Clip descriptions")
            page.wait_for_selector("#caption", state="hidden", timeout=30_000)
            self._press(page, "View", "Clip descriptions")
            page.keyboard.press("Escape")
            page.wait_for_selector("#caption:not([hidden])", timeout=30_000)
            page.evaluate("() => window.__api.playClip('SHOT_A')")
            page.wait_for_selector("#caption", state="hidden", timeout=30_000)
            return {"items": items, "shown": shown}

        found = self._load(self._shots_only_glb(described=True), then=drive)
        self.assertEqual(found["console_errors"], [])
        self.assertIn(["Clip descriptions", ""], found["items"])
        self.assertEqual(found["shown"], self.SHOT_B_DESCRIPTION)

    #: What the page asks of Web Audio: each source started, and how many stopped.
    HEARD_JS = """
      window.__heard = [];
      window.__stopped = 0;
      const { start, stop } = AudioBufferSourceNode.prototype;
      AudioBufferSourceNode.prototype.start = function (when, offset, duration) {
        window.__heard.push({ offset, duration, length: this.buffer.duration });
        return start.call(this, when, offset, duration);
      };
      AudioBufferSourceNode.prototype.stop = function () { window.__stopped += 1; return stop.call(this); };
    """

    def _sounding_glb(self, cues):
        """The two-shot deliverable carrying one sound, ``knock.wav`` (two
        seconds), as a delivery does, played by *cues*."""
        import io
        import wave

        data = io.BytesIO()
        with wave.open(data, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(struct.pack("<16000h", *(int(9000 * math.sin(i / 4)) for i in range(16000))))
        path = self._shots_only_glb()
        with ptk.MeshConvert.open_glb(path) as edit:
            spec = ptk.SceneRecords.AUDIO
            edit.gltf.setdefault("extras", {})[spec.key] = {"version": spec.version, "cues": cues}
            (view,) = edit.append_bin_views(edit, [data.getvalue()])
            edit.gltf["bufferViews"][view].update(name="knock.wav", extras={"mimeType": "audio/wav"})
            edit.dirty = True
        return path

    def test_the_files_sounds_play_where_the_playhead_stands(self):
        """A delivery's cues, off its ``audio`` record: the page was silent, and
        a sound could be judged in the engine alone. A cue starts where the
        playhead stands in it, ends with it, and is silent while paused, once
        switched off, and in a clip that has none."""
        cue = {"clip": "shot_b", "sound": "knock.wav", "time": 0.5, "offset": 0.25, "stop": 1.75}

        def drive(server, page):
            at = "(seconds) => { window.__api.setPlaying(false); window.__api.poseAt(seconds); window.__api.setPlaying(true); }"
            sounding = "() => window.__api.sounds.playing.length === 1"
            quiet = "() => window.__api.sounds.playing.length === 0"
            found = {"items": self._menu_items(page, "View")}  # a press: the page may sound
            page.evaluate("() => window.__api.playClip('SHOT_A')")
            page.evaluate(at, 0.8)
            page.wait_for_timeout(300)
            found["other"] = page.evaluate("() => window.__heard.length")
            page.evaluate("() => window.__api.playClip('SHOT_B')")
            page.evaluate(at, 1.0)
            page.wait_for_function(sounding, timeout=30_000)
            found["joined"] = page.evaluate("() => window.__heard.at(-1)")
            page.evaluate("() => window.__api.setPlaying(false)")
            page.wait_for_function(quiet, timeout=30_000)
            found["stopped"] = page.evaluate("() => window.__stopped")
            page.evaluate(at, 0.2)  # plays into the cue, and out of it
            page.wait_for_function(sounding, timeout=30_000)
            found["reached"] = page.evaluate("() => window.__heard.at(-1)")
            page.wait_for_function(quiet, timeout=30_000)
            self._press(page, "View", "Sounds")
            page.keyboard.press("Escape")
            heard = page.evaluate("() => window.__heard.length")
            page.evaluate(at, 1.0)
            page.wait_for_timeout(300)
            found["off"] = page.evaluate("() => window.__heard.length") - heard
            return found

        found = self._load(self._sounding_glb([cue]), then=drive, init=self.HEARD_JS)
        self.assertEqual(found["console_errors"], [])
        self.assertIn(["Sounds", ""], found["items"])
        self.assertEqual((found["other"], found["off"]), (0, 0))
        self.assertGreaterEqual(found["stopped"], 1)
        joined, reached = found["joined"], found["reached"]
        self.assertAlmostEqual(joined["length"], 2.0, places=2)
        self.assertAlmostEqual(joined["offset"], 0.75, delta=0.2)
        self.assertAlmostEqual(reached["offset"], 0.25, delta=0.2)
        for start in (joined, reached):  # each to the cue's stop
            self.assertAlmostEqual(start["offset"] + start["duration"], 0.25 + 1.25, places=5)

    def test_a_sound_the_file_lacks_is_an_issue_of_the_load(self):
        cue = {"clip": "SHOT_B", "sound": "gone.wav", "time": 0.0, "offset": 0.0, "stop": 1.0}
        found = self._load(
            self._sounding_glb([cue]),
            then=lambda server, page: {
                "issues": page.evaluate("() => window.__api.specs.issues.map((i) => i.text)"),
                "items": self._menu_items(page, "View"),
            },
        )
        self.assertTrue(any("gone.wav" in text for text in found["issues"]), found["issues"])
        self.assertNotIn(["Sounds", ""], found["items"])

    def test_the_parts_of_a_scene_sound_each_cue_once(self):
        """The ``audio`` record is the timeline's, shipped whole by every
        write (never ``RecordSpec.export_scoped``), so each part of one scene
        carries the same cues: the page sounded each cue once per part, two
        voices of one sound, and said a sound no part carries once per part.
        Fixed: 2026-12-09"""
        cue = {"clip": "shot_b", "sound": "knock.wav", "time": 0.5, "offset": 0.25, "stop": 1.75}
        gone = {"clip": "shot_b", "sound": "gone.wav", "time": 0.0, "offset": 0.0, "stop": 1.0}

        def drive(server, page):
            self._menu_items(page, "View")  # a press: the page may sound
            page.evaluate("() => window.__api.playClip('SHOT_B')")
            page.evaluate(
                "() => { const api = window.__api; api.setPlaying(false); api.poseAt(1.0); api.setPlaying(true); }"
            )
            # The voices of the first frame that sounds: every copy of a cue
            # starts in that one frame.
            voices = page.wait_for_function(
                "() => window.__api.sounds.playing.length", timeout=30_000
            ).json_value()
            issues = page.evaluate("() => window.__api.specs.issues.map((i) => i.text)")
            return {"voices": voices, "issues": issues}

        parts = [self._sounding_glb([cue, gone]) for _ in range(2)]
        found = self._load(parts, then=drive, init=self.HEARD_JS)
        self.assertEqual([e for e in found["console_errors"] if "gone.wav" not in e], [])
        self.assertEqual(found["voices"], 1, "a cue sounded once per part")
        self.assertEqual(sum("gone.wav" in text for text in found["issues"]), 1, found["issues"])

    #: The browser's rule for when a page may sound, made exact: a context
    #: stays suspended until resumed inside an activation-triggering input
    #: event (the HTML standard's list: a keydown, a mousedown, a mouse's
    #: pointerdown, any other pointer's pointerup, a touchend). The browser's
    #: own policy cannot tell a tap's landing from its lift here: the test's
    #: ``page.evaluate`` calls count as gestures to it.
    GATED_AUDIO_JS = """
      const Real = window.AudioContext;
      const triggers = (e) => Boolean(e && e.isTrusted) && (
        e.type === 'keydown' || e.type === 'mousedown' || e.type === 'touchend'
        || (e.type === 'pointerdown' && e.pointerType === 'mouse')
        || (e.type === 'pointerup' && e.pointerType !== 'mouse'));
      window.AudioContext = class extends Real {
        #allowed = false;
        get state() { return this.#allowed ? super.state : 'suspended'; }
        resume() {
          if (triggers(window.event)) this.#allowed = true;
          return super.resume();
        }
      };
    """

    def test_a_touch_screens_first_tap_wakes_the_sounds(self):
        """A touch activates a page as it lifts (pointerup, touchend), never
        as it lands: the page woke its sounds on a press alone, so a phone's
        first tap left them silent until a second. Fixed: 2026-12-09"""
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

        cue = {"clip": "shot_b", "sound": "knock.wav", "time": 0.5, "offset": 0.25, "stop": 1.75}

        def drive(server, page):
            page.touchscreen.tap(5, 300)  # the canvas
            page.evaluate("() => window.__api.playClip('SHOT_B')")
            page.evaluate(
                "() => { const api = window.__api; api.setPlaying(false); api.poseAt(0.6); api.setPlaying(true); }"
            )
            try:
                page.wait_for_function("() => window.__api.sounds.playing.length > 0", timeout=15_000)
            except PlaywrightTimeoutError:
                return {"sounded": False}
            return {"sounded": True}

        found = self._load(self._sounding_glb([cue]), then=drive, init=self.GATED_AUDIO_JS, touch=True)
        self.assertEqual(found["console_errors"], [])
        self.assertTrue(found["sounded"], "one tap left the sounds asleep")

    def test_the_probes_capture_point_and_box_are_drawn_on_request(self):
        """Where the bake put its probe, over the model: the check that it can
        see the room. Drawn in the model's frame but never part of the model
        -- Frame and the HUD measure without it -- and an open face, recorded
        a kilometer out, drawn at the model's reach and named in the rows."""
        room = {
            "image": self._probe_image([]),
            "position": [0.25, 0.5, -0.25],
            "box": [[-2.0, 0.0, -1.5], [2.0, 1000.0, 1.5]],
        }
        glb = self._lightmapped_glb(
            pbr={"metallicFactor": 1.0, "roughnessFactor": 0.3}, probe=room
        )

        def show(server, page):
            self._press(page, "Environment", "Show capture point")
            return {
                "rows": self._window_rows(page, "Environment"),
                "helpers": page.evaluate(
                    """() => {
                      const api = window.__api;
                      const { THREE } = api;
                      const out = [];
                      api.scene.traverse((n) => {
                        if (n.name !== 'probeHelper') return;
                        n.geometry.computeBoundingBox();
                        let inModel = false;
                        api.model.traverse((m) => { if (m === n) inModel = true; });
                        out.push({
                          kind: n.type,
                          visible: n.visible,
                          inModel,
                          min: n.geometry.boundingBox.min.toArray(),
                          max: n.geometry.boundingBox.max.toArray(),
                          centre: n.geometry.boundingBox.getCenter(new THREE.Vector3()).toArray(),
                        });
                      });
                      return out;
                    }"""
                ),
            }

        found = self._load(glb, then=show)
        self.assertEqual(found["console_errors"], [])
        kinds = {h["kind"]: h for h in found["helpers"]}
        self.assertEqual(sorted(kinds), ["LineSegments", "Mesh"])
        self.assertTrue(
            all(h["visible"] and not h["inModel"] for h in found["helpers"])
        )
        for got, want in zip(kinds["Mesh"]["centre"], room["position"]):
            self.assertAlmostEqual(got, want, places=4)
        lines = kinds["LineSegments"]
        for got, want in zip(lines["min"], [-2.0, 0.0, -1.5]):
            self.assertAlmostEqual(got, want, places=4)
        self.assertAlmostEqual(lines["max"][0], 2.0, places=4)
        self.assertLess(lines["max"][1], 100.0, "the open ceiling drawn a kilometre up")
        reflections = found["rows"][found["rows"].index("reflections") + 1]
        self.assertIn("open (read as distant): ceiling", reflections)

    def test_a_baked_normal_mapped_material_relieves_the_bake_and_compiles(self):
        """A lightmap is direction-free irradiance that never consults the
        normal, so on a baked surface the normal map reached the picture only
        through the environment's specular -- measured on a production room as
        ~1% of pixels moving by ~0.4/255 between normalScale 1 and 4. The page
        patches the bake by the map through `onBeforeCompile`.

        Asserted on the program key the patch declares AND on a clean console,
        because the two ways this patch has already gone wrong are both silent
        to everything else: a replace aimed inside an `#include` the hook never
        sees is a no-op, and a GLSL reserved word (`flat`) fails the compile
        with the material falling back to nothing -- both logged, neither
        thrown.
        """
        found = self._load(self._lightmapped_glb(normal_map=True))

        material = self._lit(found)
        self.assertTrue(material["hasNormalMap"], "fixture lost its normal map")
        self.assertEqual(
            material["programKey"], "baked-relief", "the relief patch is not installed"
        )
        self.assertEqual(found["console_errors"], [])
        # And NOT on a baked material without a normal map: there is nothing
        # to relieve by, and the pure bake must stay the pure bake. It still
        # carries the baked patch that keeps the environment off its diffuse.
        plain = self._lit(self._load(self._lightmapped_glb()))
        self.assertEqual(plain["programKey"], "baked")

    #: The key light the relief takes a bake's light to arrive along, as the
    #: published recipe states it (`test_preview_server` pins the page to it).
    KEY_LIGHT = tuple(ptk.HandoffRecord.RENDERING_POLICY["keyLight"]["position"])
    #: A matte dielectric: with the environment published at zero, the bake --
    #: and the relief on it -- is the whole picture.
    MATTE = {"metallicFactor": 0.0, "roughnessFactor": 1.0}
    #: The least a 20-degree bump must move a face that faces the key light,
    #: so a relief made inert cannot pass the symmetry check by moving nothing
    #: anywhere (measured: 6 levels on the floor, 10-12 on the walls).
    RELIEF_FLOOR = 3

    def _turn(self, direction):
        """(normal, tangent) that turn the fixture face to point along
        *direction*, its +U along the key light's component in the face's
        plane -- so a bump toward +U leans toward the light's side on every
        face, and a face and its mirror image across the light's horizon wear
        it alike. Straight at or away from the light, any horizontal
        perpendicular does."""
        normal = _unit(direction)
        key = _unit(self.KEY_LIGHT)
        facing = sum(k * n for k, n in zip(key, normal))
        along = tuple(k - facing * n for k, n in zip(key, normal))
        if math.hypot(*along) < 1e-3:
            along = (normal[2], 0.0, -normal[0])
        return [normal, _unit(along)]

    #: The texel the relief tests bake: drawn as stored since 2026-11-07, a
    #: 1.0 texel sits in the tone map's shoulder (226), where a bump's relief
    #: compresses below the floor; 1/pi lands where 1.0 did before (168).
    RELIEF_TEXEL = 1 / math.pi

    def _baked_face_levels(self, degrees, facings):
        """Display level of the baked fixture face turned each way in *facings*
        (label -> world direction), wearing a normal map leaning *degrees*,
        sampled head-on under the page's own key light, at :attr:`RELIEF_TEXEL`."""
        glb = self._lightmapped_glb(
            normal_map=normal_texel_png(degrees),
            bake_value=self.RELIEF_TEXEL,
            pbr=self.MATTE,
            environment=0.0,
        )
        turns = {label: self._turn(direction) for label, direction in facings.items()}

        def sample(server, page):
            return {
                "levels": {
                    label: page.evaluate(
                        "(turn) => window.__sampleFacing(...turn)", turn
                    )
                    for label, turn in turns.items()
                }
            }

        found = self._load(glb, then=sample)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(self._lit(found)["programKey"], "baked-relief")
        return found["levels"]

    def test_a_flat_normal_map_is_the_pure_bake_whichever_way_the_face_points(self):
        """REGRESSION (2026-09-23), reported as the preview rendering some
        normals wrong. The relief took a bake's light to arrive along the
        page's key light as it stood, so on a surface facing AWAY from the
        light the flat response it divides by fell toward zero: a FLAT normal
        map -- which must leave the bake exactly alone -- rendered a face
        turned straight away from the key black (0 where the bake alone puts
        169), 10 degrees off that at 50 and 20 off at 134. The fixture's own
        face points along +Z, where the relief was always right, which is how
        it shipped; so here the face is turned every way under the key light.
        """
        key = _unit(self.KEY_LIGHT)
        away = tuple(-c for c in key)
        aside = _unit((-key[2], 0.0, key[0]))  # perpendicular to the key

        def off_away(degrees):
            lean = math.radians(degrees)
            return tuple(
                a * math.cos(lean) + s * math.sin(lean) for a, s in zip(away, aside)
            )

        levels = self._baked_face_levels(
            0.0,
            {
                "toward the key": key,
                "straight away from the key": away,
                "10 degrees off away": off_away(10),
                "20 degrees off away": off_away(20),
                "floor": (0, 1, 0),
                "ceiling": (0, -1, 0),
                "+X wall": (1, 0, 0),
                "-X wall": (-1, 0, 0),
                "+Z wall": (0, 0, 1),
                "-Z wall": (0, 0, -1),
            },
        )
        expected = bake_face_level(self.RELIEF_TEXEL)
        for label, level in levels.items():
            self.assertLess(
                abs(level - expected),
                self.BAKE_PATH_TOLERANCE,
                f"a flat normal map moved the face {label} to {level:.0f} from "
                f"the {expected:.0f} its bake dictates: {levels}",
            )

    def test_a_bump_reads_alike_on_either_side_of_the_key_light(self):
        """REGRESSION (2026-09-23), the other half: the relief's contrast grew
        as a surface turned away from the key light, so one normal map read
        faint on a floor and harsh on the ceiling above it -- the same
        20-degree bump moved the ceiling 40 levels where it moved the floor 6.
        A bake's light reached a surface from its FRONT whichever side of it
        the key sits on, so a face wears a bump exactly as its mirror image
        across the key light's horizon does."""
        levels = self._baked_face_levels(
            20.0,
            {
                "floor": (0, 1, 0),
                "ceiling": (0, -1, 0),
                "+X wall": (1, 0, 0),
                "-X wall": (-1, 0, 0),
                "+Z wall": (0, 0, 1),
                "-Z wall": (0, 0, -1),
            },
        )
        flat = bake_face_level(self.RELIEF_TEXEL)
        for toward, away in (
            ("floor", "ceiling"),
            ("+X wall", "-X wall"),
            ("+Z wall", "-Z wall"),
        ):
            self.assertGreater(
                levels[toward] - flat,
                self.RELIEF_FLOOR,
                f"the bump barely moved the {toward} ({flat:.0f} -> "
                f"{levels[toward]:.0f}): the relief has gone inert",
            )
            self.assertLess(
                abs(levels[away] - levels[toward]),
                self.BAKE_PATH_TOLERANCE,
                f"one bump reads {levels[toward] - flat:+.0f} on the {toward} and "
                f"{levels[away] - flat:+.0f} on the {away}: {levels}",
            )

    def test_the_lookdev_area_ships_hidden(self):
        """The normals dial is finished and wired, and deliberately not offered:
        `LOOKDEV_ENABLED` holds the whole lookdev area back until there is a set
        of dials worth a permanent seat in a control bar that must survive a
        phone-sized viewport.

        Asserted on the fixture that WOULD show it -- baked, and carrying a
        normal map -- and on both elements, because "hidden" has two causes
        here: the gate, and a model with nothing for the dial to do. The dial
        itself reporting visible inside a hidden area is what proves it is the
        gate doing the hiding, so removing the gate fails this test rather than
        quietly re-exposing the control.
        """
        found = self._load(self._lightmapped_glb(normal_map=True))

        self.assertTrue(self._lit(found)["hasNormalMap"], "fixture lost its normal map")
        self.assertFalse(
            found["normalsHidden"],
            "the dial hid itself, so this fixture cannot prove the gate closed it",
        )
        self.assertTrue(found["lookdevHidden"], "the lookdev area is being offered")

    def test_the_normals_dial_keeps_the_loaders_green_orientation(self):
        """REGRESSION (2026-09-23): the dial wrote `normalScale.set(value,
        value)`, but GLTFLoader negates `normalScale.y` on a material whose mesh
        carries no TANGENT -- every GLB this pipeline shipped before the DCC
        hand-offs pinned tangents, and this fixture -- because the derivative
        frame it falls back to runs green the other way. So the first touch of
        the dial turned green over on every such baked normal map
        (measured: the loader's (1, -1) became (1.5, 1.5)), which reads as
        inverted normals. Driven through the dial's own input: the area is
        held back behind LOOKDEV_ENABLED, but its wiring is live and ships the
        moment the gate opens. Through 0 as well, where a sign read off the
        value itself is lost."""
        read = """() => {
          const scales = [];
          window.__api.model.traverse((n) => {
            if (n.isMesh) scales.push(n.material.normalScale.toArray());
          });
          return scales;
        }"""

        def drive(server, page):
            loaded = page.evaluate(read)
            for value in ("0", "1.5"):
                page.evaluate(
                    """(value) => {
                      const dial = document.getElementById('normalScale');
                      dial.value = value;
                      dial.dispatchEvent(new Event('input'));
                    }""",
                    value,
                )
            return {"loaded": loaded, "dialled": page.evaluate(read)}

        found = self._load(self._lightmapped_glb(normal_map=True), then=drive)
        self.assertEqual(found["console_errors"], [])
        self.assertEqual(
            found["loaded"], [[1, -1]], "the fixture no longer loads tangent-less"
        )
        self.assertEqual(found["dialled"], [[1.5, -1.5]])

    # ------------------------------------------------------- authored fades
    def _faded_glb(self, manifest=True, mode=None, legacy=False):
        """Two nodes on ONE material; only one of them is named by a fade.

        The shared material is the point. glTF gives every primitive using a
        material the same instance, and the production assembly shares one
        material across 46 meshes -- so a reader that drives the instance
        instead of a per-subtree copy dissolves the room along with the prop.

        The ramp is authored so the arithmetic is checkable: alpha rises 0 -> 1
        over frames 0-60 at 30fps, i.e. exactly ``clip_time / 2``.

        *manifest=False* strips ``data_export.animation`` after the fact, which
        is the proof that the fade is carried by the file's OWN animation
        channels and by nothing else. *mode* gives the material an authored
        ``alphaMode``; *legacy* rewrites the file as the build before
        ``render_effects`` v2 left it (every faded material BLEND, no
        channel saying what it plays).
        """
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0, 1, 2, 4]}],
            "scene": 0,
            "nodes": [
                {"name": "FADER", "children": [3]},
                {"name": "UNTOUCHED", "mesh": 0},
                {"name": "data_export"},
                {"name": "FADER_GEO", "mesh": 0},
                # A SECOND node of the same id, given below: another place of
                # one instance, so a reader that takes the first match fades one
                # and leaves the other.
                {"name": "FADER", "children": [5]},
                {"name": "FADER_GEO_TWIN", "mesh": 0},
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 1}, "material": 0}]}
            ],
            "materials": [
                {"name": "SHARED", "pbrMetallicRoughness": {}, **({"alphaMode": mode} if mode else {})}
            ],
            "animations": [
                {
                    "name": "SHOT",
                    "samplers": [{"input": 0, "output": 2}],
                    "channels": [
                        {"sampler": 0, "target": {"node": 1, "path": "translation"}}
                    ],
                }
            ],
        }
        channels = {
            "animation": {
                "version": ptk.SceneRecords.SHOTS.version,
                "fps": self.FPS,
                "shots": [{"clip": "SHOT"}],
            },
            "render_effects": {
                "version": ptk.SceneRecords.VISIBILITY.version,
                # Visibility is constant-ON, so no gate is written and the only
                # thing moving the material is the curve under test.
                "curves": self._curve_rows(
                    ("FADER", "visibility", [[0.0, 1.0, "step"], [2.0, 1.0, "step"]]),
                    ("FADER", "opacity", [[0.0, 0.0, "linear"], [2.0, 1.0, "linear"]]),
                ),
                "tracks": [],
            },
        }
        gltf["nodes"][2]["extras"] = {
            "fromFBX": {
                "userProperties": {
                    k: {"type": "eFbxString", "value": json.dumps(v)}
                    for k, v in channels.items()
                }
            }
        }
        path = self._rewire(
            self._write(gltf), lambda held: held["nodes"][4].update(extras=dict(held["nodes"][0]["extras"]))
        )
        # The real post-conversion chain, in its real order, over the record's
        # curves: the gate, then the fade, then the manifest. What the page
        # loads is what the exporter ships.
        ptk.MeshConvert.apply_glb_visibility(path)
        ptk.MeshConvert.apply_glb_fades(path)
        ptk.MeshConvert.apply_glb_animations(path)
        if legacy:
            with ptk.MeshConvert.open_glb(path) as session:
                for material in session.gltf["materials"][1:]:
                    material["alphaMode"] = "BLEND"
                for animation in session.gltf["animations"]:
                    for channel in animation["channels"]:
                        channel.pop("extras", None)
                session.dirty = True
        if not manifest:
            # No animation block at all: what a reader that never ran the
            # manifest pass would hand over. The fade must not depend on it.
            with ptk.MeshConvert.open_glb(path) as session:
                session.gltf.get("extras", {}).pop(ptk.SceneRecords.SHOTS.key, None)
                session.dirty = True
        return path

    #: Parks the playhead and reads back what the page did to the materials.
    #: Written as its own module rather than folded into PROBE_JS so the
    #: general probe stays the one that describes a plain load.
    FADE_PROBE_JS = """
export default function probe(viewer) {
  const report = { ready: false, errors: [], samples: [] };
  window.__probe = report;
  const TIMES = [0.0, 1.0, 2.0];
  let phase = 0;
  let action = null;
  let faded = null;
  let untouched = null;

  let twin = null;
  viewer.on('load', (detail) => {
    try {
      viewer.scene.traverse((o) => {
        if (o.name === 'FADER_GEO') faded = o;
        if (o.name === 'FADER_GEO_TWIN') twin = o;
        if (o.name === 'UNTOUCHED') untouched = o;
      });
      report.found = { faded: !!faded, untouched: !!untouched, twin: !!twin };
      // Which meshes carry the depth rule, as an OWN property -- an unassigned
      // `onBeforeRender` resolves to Object3D's no-op through the prototype,
      // so identity alone would report every mesh as hooked. The two faded
      // meshes share one material instance, which is exactly why reading
      // `depthWrite` off them cannot tell the two cases apart.
      const hooked = (o) =>
        !!o && Object.prototype.hasOwnProperty.call(o, 'onBeforeRender');
      report.depthHooked = {
        faded: hooked(faded), twin: hooked(twin), untouched: hooked(untouched),
      };
      report.animation = detail.specs ? detail.specs.animation : null;
      viewer.playClip('SHOT');
      action = viewer.mixer.clipAction(detail.gltf.animations[0]);
      report.sharedInstance = !!(faded && untouched
        && faded.material === untouched.material);
    } catch (e) { report.errors.push(String(e)); report.ready = true; }
  });

  // The page's loop is mixer.update -> this hook -> render. A time parked here
  // is applied by the NEXT tick's update and drawn by that tick's render, so a
  // reading taken one tick after that sees both the alpha the mixer set AND
  // the depth state the renderer derived from it (`onBeforeRender` runs inside
  // render). Reading on the very next tick instead reports the alpha of the
  // parked time against the depth state of the one BEFORE it -- which passes
  // mid-ramp by coincidence and fails at full alpha.
  let settle = -1;   // ticks to wait before reading the parked time
  viewer.on('frame', () => {
    if (report.ready || !action || !faded) return;
    try {
      if (settle > 0) { settle -= 1; return; }
      if (settle === 0) {
        report.samples.push({
          t: TIMES[phase - 1],
          faded: faded.material.opacity,
          fadedTransparent: faded.material.transparent,
          // The depth rule's RESULT, off the material the renderer drew with
          // last tick -- not a restatement of the alpha.
          fadedDepthWrite: faded.material.depthWrite,
          twin: twin ? twin.material.opacity : null,
          untouched: untouched ? untouched.material.opacity : null,
        });
        settle = -1;
      }
      if (phase >= TIMES.length) { report.ready = true; return; }
      action.paused = true;
      action.time = TIMES[phase];
      phase += 1;
      settle = 1;
    } catch (e) { report.errors.push(String(e)); report.ready = true; }
  });
}
"""

    @staticmethod
    def _curve_rows(*rows):
        """``render_effects`` curves in the fixtures' one take, ``SHOT``, of
        each ``(target, channel, keys)``."""
        return [
            {"clip": "SHOT", "target": target, "channel": channel, "keys": keys}
            for target, channel, keys in rows
        ]

    def _highlighted_glb(self, mapped=False):
        """One node on a shared material, named by a HIGHLIGHT ramp only.

        Visibility is constant-ON and there is no opacity ramp, so the only
        thing moving the material is the emissive channel under test. The ramp
        is authored so the arithmetic is checkable: intensity rises 0 -> 1 over
        frames 0-60 at 30fps, i.e. exactly ``clip_time / 2``; the colour is
        (0.2, 0.5, 1.0), so at t=1.0 the emissive reads (0.1, 0.25, 0.5).

        *mapped* gives the material an emissive MAP (its factor white) and a
        highlight that rises from 0.5 s to its peak at 1.0 s and is back to 0 by
        1.5 s: glowing in between, at rest either side.
        """
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0, 1, 2]}],
            "scene": 0,
            "nodes": [
                {"name": "GLOWER", "children": [3]},
                {"name": "UNTOUCHED", "mesh": 0},
                {"name": "data_export"},
                {"name": "GLOWER_GEO", "mesh": 0},
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 1}, "material": 0}]}
            ],
            "materials": [{"name": "SHARED", "pbrMetallicRoughness": {}}],
            "animations": [
                {
                    "name": "SHOT",
                    "samplers": [{"input": 0, "output": 2}],
                    "channels": [
                        {"sampler": 0, "target": {"node": 1, "path": "translation"}}
                    ],
                }
            ],
        }
        curve = (
            [[0.0, 0.0, "linear"], [0.5, 0.0, "linear"], [1.0, 1.0, "linear"], [1.5, 0.0, "linear"], [2.0, 0.0, "linear"]]
            if mapped
            else [[0.0, 0.0, "linear"], [2.0, 1.0, "linear"]]
        )
        channels = {
            "animation": {
                "version": ptk.SceneRecords.SHOTS.version,
                "fps": self.FPS,
                "shots": [{"clip": "SHOT"}],
            },
            "render_effects": ptk.MeshConvert.build_visibility_tracks(
                [{"node": "GLOWER", "highlight_color": [0.2, 0.5, 1.0]}],
                curves=self._curve_rows(("GLOWER", "highlight", curve)),
            ),
        }
        gltf["nodes"][2]["extras"] = {
            "fromFBX": {
                "userProperties": {
                    k: {"type": "eFbxString", "value": json.dumps(v)}
                    for k, v in channels.items()
                }
            }
        }
        if mapped:
            # A mapped emission: the factor at white, the map its emission.
            gltf["materials"][0].update(
                emissiveFactor=[1.0, 1.0, 1.0], emissiveTexture={"index": 0}
            )
            gltf["textures"] = [{"source": 0}]
            gltf["images"] = [{"uri": _PNG_PIXEL}]
            gltf["meshes"][0]["primitives"][0]["attributes"]["TEXCOORD_0"] = 3
        path = self._write(gltf, uvs=mapped)
        ptk.MeshConvert.apply_glb_visibility(path)
        ptk.MeshConvert.apply_glb_fades(path)
        ptk.MeshConvert.apply_glb_animations(path)
        return path

    HIGHLIGHT_PROBE_JS = """
export default function probe(viewer) {
  const report = { ready: false, errors: [], samples: [] };
  window.__probe = report;
  const TIMES = window.__times || [0.0, 1.0, 2.0];
  let phase = 0;
  let action = null;
  let glower = null;
  let untouched = null;
  viewer.on('load', (detail) => {
    try {
      viewer.scene.traverse((o) => {
        if (o.name === 'GLOWER_GEO') glower = o;
        if (o.name === 'UNTOUCHED') untouched = o;
      });
      report.found = { glower: !!glower, untouched: !!untouched };
      report.sharedInstance = !!(glower && untouched
        && glower.material === untouched.material);
      viewer.playClip('SHOT');
      action = viewer.mixer.clipAction(detail.gltf.animations[0]);
    } catch (e) { report.errors.push(String(e)); report.ready = true; }
  });
  let settle = -1;
  viewer.on('frame', () => {
    if (report.ready || !action || !glower) return;
    try {
      if (settle > 0) { settle -= 1; return; }
      if (settle === 0) {
        const e = glower.material.emissive;
        const u = untouched ? untouched.material.emissive : null;
        report.samples.push({
          t: TIMES[phase - 1],
          glower: [e.r, e.g, e.b],
          glowerTransparent: glower.material.transparent,
          glowerMapped: !!glower.material.emissiveMap,
          glowerIntensity: glower.material.emissiveIntensity,
          untouched: u ? [u.r, u.g, u.b] : null,
          untouchedMapped: untouched ? !!untouched.material.emissiveMap : null,
        });
        settle = -1;
      }
      if (phase >= TIMES.length) { report.ready = true; return; }
      action.paused = true;
      action.time = TIMES[phase];
      phase += 1;
      settle = 1;
    } catch (e) { report.errors.push(String(e)); report.ready = true; }
  });
}
"""

    def _grouped_glb(self, entry=None, curves=None):
        """An emissive group as the hosts now deliver it (2026-11-07): the
        group's faces wear a copy of their material, ``glowMat_signal``, a
        plain material beside its base ``glowMat``, the copy's emission a
        ``render_effects`` material entry whose weight rises 0 -> 1 over the
        clip (exactly ``clip_time / 2``), the colour (0.2, 0.5, 1.0) at
        strength 1 -- or *entry* and its *curves* (``{channel: keys}``). Built
        through the GLB pass from the record's curves -- never a hand-written
        channel."""
        gltf = {
            "asset": {"version": "2.0"},
            "scenes": [{"nodes": [0, 1, 2]}],
            "scene": 0,
            "nodes": [
                {"name": "GLOWER", "children": [3]},
                {"name": "UNTOUCHED", "mesh": 0},
                {"name": "data_export"},
                {"name": "GLOWER_GEO", "mesh": 1},
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 1}, "material": 0}]},
                {"primitives": [{"attributes": {"POSITION": 1}, "material": 1}]},
            ],
            "materials": [
                {"name": "glowMat", "pbrMetallicRoughness": {}, "emissiveFactor": [0.2, 0.5, 1.0]},
                # Written at the export frame, where the weight rests at 0.
                {"name": "glowMat_signal", "pbrMetallicRoughness": {}, "emissiveFactor": [0.0, 0.0, 0.0]},
            ],
            "animations": [
                {
                    "name": "SHOT",
                    "samplers": [{"input": 0, "output": 2}],
                    "channels": [
                        {"sampler": 0, "target": {"node": 1, "path": "translation"}}
                    ],
                }
            ],
        }
        channels = {
            "animation": {
                "version": ptk.SceneRecords.SHOTS.version,
                "fps": self.FPS,
                "shots": [{"clip": "SHOT"}],
            },
            "render_effects": ptk.MeshConvert.build_visibility_tracks(
                [],
                [
                    entry
                    or {
                        "material": "glowMat_signal",
                        "emission_color": [0.2, 0.5, 1.0],
                        "emission_strength": 1.0,
                    }
                ],
                self._curve_rows(
                    *(
                        ("glowMat_signal", channel, keys)
                        for channel, keys in (
                            curves or {"emission": [[0.0, 0.0, "linear"], [2.0, 1.0, "linear"]]}
                        ).items()
                    )
                ),
            ),
        }
        gltf["nodes"][2]["extras"] = {
            "fromFBX": {
                "userProperties": {
                    k: {"type": "eFbxString", "value": json.dumps(v)}
                    for k, v in channels.items()
                }
            }
        }
        path = self._write(gltf)
        ptk.MeshConvert.apply_glb_visibility(path)
        ptk.MeshConvert.apply_glb_fades(path)
        ptk.MeshConvert.apply_glb_animations(path)
        return path

    def test_an_emissive_group_plays_as_a_plain_material(self):
        """Parity (emissive groups become materials, 2026-11-07): the page
        reads a group as the plain material it is, its emissiveFactor played
        per clip -- weight 0 dark, 1 its base's glow (CHANGED: at HEAD the
        page read no group, so grouped faces glowed at full, always) -- with
        no blending; the faces in no group keep their base's emission as
        authored (SAME); the HUD counts the copy as one animated material."""
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write(
                self.HIGHLIGHT_PROBE_JS.replace(
                    "      report.found = { glower: !!glower, untouched: !!untouched };",
                    "      report.found = { glower: !!glower, untouched: !!untouched };\n"
                    "      report.animation = detail.specs ? detail.specs.animation : null;\n"
                    "      report.materialNames = [glower, untouched].map((o) => o && o.material.name);",
                )
            )
        found = self._load(self._grouped_glb(), probe=probe)

        self.assertEqual(found["errors"], [])
        self.assertTrue(found["found"]["glower"], "fixture node missing")
        self.assertEqual(found["materialNames"], ["glowMat_signal", "glowMat"])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(sorted(samples), [0.0, 1.0, 2.0])
        for t, want in ((0.0, [0.0, 0.0, 0.0]), (1.0, [0.1, 0.25, 0.5]), (2.0, [0.2, 0.5, 1.0])):
            for got, value in zip(samples[t]["glower"], want):
                self.assertAlmostEqual(got, value, places=3, msg=f"t={t}")
            for got, value in zip(samples[t]["untouched"], [0.2, 0.5, 1.0]):
                self.assertAlmostEqual(got, value, places=3, msg=f"base at t={t}")
            self.assertFalse(samples[t]["glowerTransparent"], "an emission never blends")
        self.assertEqual(found["animation"]["materials"], 1)

    def test_an_indicators_states_play_on_its_materials_emission(self):
        """An indicator light's states (2026-11-24): its weight and tint keyed
        stepped -- off, then green at 0.5 s, then amber at 1.5 s -- play in the
        page as the material's emission, colour x tint x weight, held between
        the keys; its base keeps its own."""
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write(self.HIGHLIGHT_PROBE_JS)
        s = "step"
        entry = {
            "material": "glowMat_signal",
            "emission_color": [1.0, 1.0, 1.0],
            "emission_strength": 1.0,
            "tint": [1.0, 1.0, 1.0],
        }
        keys = {  # off, green, amber
            "emission": [[0.0, 0.0, s], [0.5, 1.0, s], [1.5, 1.0, s]],
            "tint_r": [[0.0, 1.0, s], [0.5, 0.0, s], [1.5, 1.0, s]],
            "tint_g": [[0.0, 1.0, s], [0.5, 1.0, s], [1.5, 0.5, s]],
            "tint_b": [[0.0, 1.0, s], [0.5, 0.0, s], [1.5, 0.0, s]],
        }
        found = self._load(self._grouped_glb(entry, keys), probe=probe)

        self.assertEqual(found["errors"], [])
        samples = {round(s_["t"], 3): s_ for s_ in found["samples"]}
        self.assertEqual(sorted(samples), [0.0, 1.0, 2.0])
        for t, want in ((0.0, [0.0, 0.0, 0.0]), (1.0, [0.0, 1.0, 0.0]), (2.0, [1.0, 0.5, 0.0])):
            for got, value in zip(samples[t]["glower"], want):
                self.assertAlmostEqual(got, value, places=3, msg=f"t={t}")
            for got, value in zip(samples[t]["untouched"], [0.2, 0.5, 1.0]):
                self.assertAlmostEqual(got, value, places=3, msg=f"base at t={t}")

    def test_a_lit_indicator_wears_a_glow_card_seen_from_afar(self):
        """User 2026-11-24: "the user must notice the led light blinking from
        where they are standing". A real indicator covers a pixel or two at a
        standing distance and the look keeps bloom off, so an indicator (an
        emissive material with states) wears a glow card: hidden while off,
        in the emission's colour while lit, never under ``MIN_PIXELS``
        across; an emissive material without states wears none.
        Added: 2026-11-24 (kernel/indicators.js)"""
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write(
                self.HIGHLIGHT_PROBE_JS.replace(
                    "          untouchedMapped: untouched ? !!untouched.material.emissiveMap : null,\n",
                    "          untouchedMapped: untouched ? !!untouched.material.emissiveMap : null,\n"
                    "          card: (() => {\n"
                    "            const card = viewer.scene.getObjectByName('GLOWER_GEO glow');\n"
                    "            if (!card) return null;\n"
                    "            const cam = viewer.camera;\n"
                    "            const at = card.position.clone();\n"
                    "            const d = at.distanceTo(cam.getWorldPosition(at.clone()));\n"
                    "            const size = viewer.renderer.domElement.height;\n"
                    "            const span = 2 * Math.tan(cam.fov * Math.PI / 360) * d;\n"
                    "            const c = card.material.color;\n"
                    "            return { visible: card.visible, colour: [c.r, c.g, c.b], pixels: card.scale.x / span * size };\n"
                    "          })(),\n"
                    "          cards: (() => { let n = 0; viewer.scene.traverse((o) => { if (o.name.endsWith(' glow')) n += 1; }); return n; })(),\n",
                )
            )
        s = "step"
        entry = {
            "material": "glowMat_signal",
            "emission_color": [1.0, 1.0, 1.0],
            "emission_strength": 1.0,
            "tint": [1.0, 1.0, 1.0],
            "states": [
                {"name": "off", "tint": [1.0, 1.0, 1.0], "weight": 0.0},
                {"name": "green", "tint": [0.0, 1.0, 0.0], "weight": 1.0},
            ],
        }
        keys = {  # off, then green from 0.5 s
            "emission": [[0.0, 0.0, s], [0.5, 1.0, s]],
            "tint_r": [[0.0, 1.0, s], [0.5, 0.0, s]],
            "tint_g": [[0.0, 1.0, s], [0.5, 1.0, s]],
            "tint_b": [[0.0, 1.0, s], [0.5, 0.0, s]],
        }
        path = self._grouped_glb(entry, keys)
        # In the root extras, where a delivery's record-carry pass puts it.
        with ptk.MeshConvert.open_glb(path) as edit:
            edit.gltf.setdefault("extras", {})[ptk.SceneRecords.VISIBILITY.key] = (
                ptk.MeshConvert.build_visibility_tracks([], [entry])
            )
            edit.dirty = True
        found = self._load(path, probe=probe)

        self.assertEqual(found["errors"], [])
        samples = {round(s_["t"], 3): s_ for s_ in found["samples"]}
        self.assertIsNotNone(samples[0.0]["card"], "the indicator wears a card")
        self.assertEqual(samples[0.0]["cards"], 1, "one: the base material has no states")
        self.assertFalse(samples[0.0]["card"]["visible"], "off: no glow")
        lit = samples[1.0]["card"]
        self.assertTrue(lit["visible"], "lit: its glow")
        for got, value in zip(lit["colour"], [0.0, 1.0, 0.0]):
            self.assertAlmostEqual(got, value, places=3)
        self.assertGreaterEqual(lit["pixels"], 8 - 0.01, "never under MIN_PIXELS across")

    def test_a_lens_colored_by_its_map_glows_in_the_hue_of_its_own_part_of_it(self):
        """A lens whose color is its image's wore a white card over its red; and one
        image shared by a red and a green light gave both the two colors' mean.
        The image is one no canvas can draw, as a KTX2 delivery's are.
        Fixed: 2026-12-25 (kernel/indicators.js ``hueOf``)"""
        probe = """async ([key, record]) => {
          const { scene, renderer, camera, THREE } = window.__api;
          const ind = await import(new URL('kernel/indicators.js', document.baseURI).href);
          // Four columns: red, black, green, black.
          const columns = [[255, 0, 0, 255], [0, 0, 0, 255], [0, 255, 0, 255], [0, 0, 0, 255]];
          const pixels = new Uint8Array(Array.from({ length: 64 * 64 }, (_, i) => columns[Math.floor((i % 64) / 16)]).flat());
          const map = new THREE.DataTexture(pixels, 64, 64);
          map.colorSpace = THREE.SRGBColorSpace;
          map.needsUpdate = true;
          // Two lenses of one mesh, a meter apart, each over its own half of the image.
          const lens = (x, from) => {
            const quad = new THREE.PlaneGeometry(0.1, 0.1).translate(x, 0, 0).toNonIndexed();
            const uv = quad.attributes.uv;
            for (let i = 0; i < uv.count; i += 1) uv.setX(i, from + 0.5 * uv.getX(i));
            return quad;
          };
          const [one, other] = [lens(-0.5, 0), lens(0.5, 0.5)];
          const both = new THREE.BufferGeometry();
          for (const [name, size] of [['position', 3], ['uv', 2]]) {
            both.setAttribute(name, new THREE.Float32BufferAttribute([...one.attributes[name].array, ...other.attributes[name].array], size));
          }
          const light = new THREE.Mesh(both, new THREE.MeshStandardMaterial({ name: 'Lamp', color: 0x000000, emissive: 0xffffff, emissiveMap: map }));
          light.name = 'Light';
          const group = new THREE.Group();
          group.add(light);
          scene.add(group);
          const json = { scenes: [{ nodes: [0] }], nodes: [{ name: 'data_export', extras: { [key]: JSON.stringify(record) } }] };
          ind.setupIndicators([{ gltf: { scene: group, parser: { json } } }], scene);
          renderer.render(scene, camera);
          const cards = scene.children.filter((node) => node.name === 'Light glow').sort((a, b) => a.position.x - b.position.x);
          const hues = [...cards.map((card) => card.material.color), ind.hueOf(null)].map((c) => [c.r, c.g, c.b]);
          ind.clearIndicators();
          group.removeFromParent();
          return hues;
        }"""
        states = [{"name": "on", "tint": [1.0, 1.0, 1.0], "weight": 1.0}]
        record = ptk.MeshConvert.build_visibility_tracks(
            [], [{"material": "Lamp", "emission_color": [1.0, 1.0, 1.0], "emission_strength": 1.0, "tint": [1.0, 1.0, 1.0], "states": states}]
        )
        hues = self._load(
            self._camera_only_glb(),
            then=lambda _server, page: {"hues": page.evaluate(probe, [ptk.SceneRecords.VISIBILITY.key, record])},
        )["hues"]
        for got, want in zip(sum(hues, []), [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0]):
            self.assertAlmostEqual(got, want, places=2)

    #: Draws one lit light at the origin of the page's own scene, set in a dark
    #: panel facing -z, for each view ``[shape, turn, distance, wall]``: a
    #: ``lens`` 8 mm across and 3 mm thick, its face the panel's, or a ``ball``
    #: half sunk in it; seen *turn* degrees round it, *distance* away; *wall* a
    #: case standing 10 mm out over one half (-x, the eye's right). Per view, the
    #: share of the pixels within 0.7 of its card's radius (its rim is faint) that
    #: its glow changes, each half of it, and how many it changes over the wall.
    FLUSH_LIGHT_JS = """async ([key, record, views]) => {
      const { scene, renderer, model, THREE } = window.__api;
      const ind = await import(new URL('kernel/indicators.js', document.baseURI).href);
      if (model) model.visible = false;
      const SIZE = 320;
      const target = new THREE.WebGLRenderTarget(SIZE, SIZE);
      const flat = (grey) => new THREE.MeshBasicMaterial({ color: new THREE.Color().setScalar(grey) });
      const draw = (camera) => {
        const kept = renderer.getRenderTarget();
        renderer.setRenderTarget(target);
        renderer.render(scene, camera);
        const pixels = new Uint8Array(SIZE * SIZE * 4);
        renderer.readRenderTargetPixels(target, 0, 0, SIZE, SIZE, pixels);
        renderer.setRenderTarget(kept);
        return pixels;
      };
      const differ = (one, other) => Array.from({ length: SIZE * SIZE }, (_, i) =>
        Math.abs(one[i * 4] - other[i * 4]) + Math.abs(one[i * 4 + 1] - other[i * 4 + 1]) + Math.abs(one[i * 4 + 2] - other[i * 4 + 2]) > 4);
      const shown = (shape, turn, distance, walled) => {
        const group = new THREE.Group();
        const sunk = shape === 'ball' ? 0 : 0.0015;
        const geometry = shape === 'ball' ? new THREE.SphereGeometry(0.004, 24, 16)
          : new THREE.CylinderGeometry(0.004, 0.004, 0.003, 24).rotateX(Math.PI / 2);
        const light = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
          name: 'Lamp', color: 0x000000, emissive: new THREE.Color().setRGB(0, 0.5, 0),
        }));
        light.name = 'Light';
        light.material.visible = shape !== 'ball';  // the ball would hide its card's middle: the card alone
        const panel = new THREE.Mesh(new THREE.PlaneGeometry(2, 2).rotateY(Math.PI), flat(0.05));
        panel.position.z = -sunk;
        const wall = new THREE.Mesh(new THREE.BoxGeometry(0.02, 0.05, 0.01), flat(0.2));
        wall.position.set(-0.01, 0, -sunk - 0.005);
        wall.visible = false;
        group.add(light, panel, wall);
        scene.add(group);
        const camera = new THREE.PerspectiveCamera(10, 1, 0.05, 100);
        const a = (turn * Math.PI) / 180;
        camera.position.set(-Math.sin(a) * distance, 0, -Math.cos(a) * distance);
        camera.lookAt(0, 0, 0);
        camera.updateMatrixWorld();
        const open = draw(camera);
        wall.visible = walled;
        const plain = draw(camera);
        const hidden = differ(plain, open);
        const json = { scenes: [{ nodes: [0] }], nodes: [{ name: 'data_export', extras: { [key]: JSON.stringify(record) } }] };
        ind.setupIndicators([{ gltf: { scene: group, parser: { json } } }], scene);
        const glow = differ(draw(camera), plain);
        const card = scene.getObjectByName('Light glow');
        const reach = (0.7 * card.scale.x / 2) / (2 * Math.tan(a10) * distance) * SIZE;
        ind.clearIndicators();
        group.removeFromParent();
        const seen = { left: 0, right: 0, wall: 0, disc: 0 };
        const all = { left: 0, right: 0 };
        for (let i = 0; i < SIZE * SIZE; i += 1) {
          if (glow[i] && hidden[i]) seen.wall += 1;
          const x = (i % SIZE) + 0.5 - SIZE / 2;
          const y = Math.floor(i / SIZE) + 0.5 - SIZE / 2;
          if (x * x + y * y > reach * reach) continue;
          const half = x < 0 ? 'left' : 'right';
          all[half] += 1;
          if (glow[i]) seen[half] += 1;
        }
        return { left: seen.left / all.left, right: seen.right / all.right, wall: seen.wall, pixels: all.left + all.right };
      };
      const a10 = (5 * Math.PI) / 180;
      const found = views.map((view) => shown(...view));
      target.dispose();
      if (model) model.visible = true;
      return found;
    }"""

    def test_a_flat_lights_glow_is_whole_over_the_panel_it_sits_flush_in(self):
        """The course's door-open indicator, a lens flush in the door's panel,
        showed its glow on one side alone, 23 degrees off the panel: its card
        faced the eye at the lens's centre, so its far half sank behind the
        panel, and seen square on, all of it. A flat light's is whole from
        anywhere, near or far, and what stands before the light still hides
        it; a round light, which has no face to lay it on, keeps the card it
        had. Fixed: 2026-12-23 (kernel/indicators.js)"""
        states = [{"name": "on", "tint": [0.0, 1.0, 0.0], "weight": 0.5}]
        record = ptk.MeshConvert.build_visibility_tracks(
            [], [{"material": "Lamp", "emission_color": [1.0, 1.0, 1.0], "emission_strength": 1.0, "tint": [1.0, 1.0, 1.0], "states": states}]
        )
        views = [
            ["lens", 0, 0.32, False],
            ["lens", 23, 0.32, False],
            ["lens", -60, 0.32, False],
            ["lens", 23, 4, False],  # drawn at its least size, a few dozen pixels
            ["lens", 23, 0.32, True],  # from over the wall, then from beside it
            ["lens", -23, 0.32, True],
            ["ball", 23, 0.32, False],
        ]
        found = self._load(
            self._camera_only_glb(),
            then=lambda _server, page: {
                "views": page.evaluate(self.FLUSH_LIGHT_JS, [ptk.SceneRecords.VISIBILITY.key, record, views])
            },
        )
        *whole, over, beside, ball = found["views"]
        for view, seen in zip(views, whole):
            with self.subTest(turn=view[1], distance=view[2]):
                self.assertGreater(seen["pixels"], 16, "premise: its disc in view")
                self.assertGreaterEqual(min(seen["left"], seen["right"]), 0.9 if view[2] > 1 else 0.95, seen)
        self.assertEqual(over["wall"], 0, "none of it over the wall standing before it")
        self.assertGreater(beside["left"], 0.95, "from beside the wall, the half it leaves in view")
        self.assertLess(beside["wall"], 128, "on the wall, at most the line where it meets the face, two pixels wide")
        self.assertGreater(max(ball["left"], ball["right"]), 0.95, "a round light: the half before the panel")
        self.assertLess(min(ball["left"], ball["right"]), 0.6, "and the half behind it hidden, as it was")

    def test_the_page_never_guesses_a_tie_of_names(self):
        """``kernel/start.js`` took the first node of the start name's leaf,
        and ``kernel/indicators.js`` every material of an indicator's leaf:
        each joined a tie the format's rule never guesses. Both read
        ``kernel/resolve.js``'s ladder (``resolveName``), held here to
        ``NodeNames.resolve``'s answers. Fixed: 2026-12-09

        And a tie is the load's issue, never the console's alone: the parts
        of one scene that each ship the start camera started no view, the
        warning line silent. Fixed: 2026-12-09"""
        from pythontk.core_utils.engines.scene_export.scene_records import NodeNames

        names = ["user_pos", "a:cam", "b:cam", "c:solo", "twin", "twin"]
        queries = ["user_pos", "cam", "x:solo", "solo", "a:cam", "twin", "gone", ""]
        expected = [[found or None, status] for found, status, _tied in (NodeNames.resolve(q, names) for q in queries)]
        states = [
            {"name": "off", "tint": [1.0, 1.0, 1.0], "weight": 0.0},
            {"name": "on", "tint": [0.0, 1.0, 0.0], "weight": 1.0},
        ]
        indicator = {"emission_color": [1.0, 1.0, 1.0], "emission_strength": 1.0, "tint": [1.0, 1.0, 1.0], "states": states}
        record = ptk.MeshConvert.build_visibility_tracks(
            [], [dict(indicator, material="Glow"), dict(indicator, material="Lamp")]
        )

        def probe(_server, page):
            return page.evaluate(
                """async ([names, queries, key, record]) => {
                  const url = (path) => new URL(path, document.baseURI).href;
                  const r = await import(url('kernel/resolve.js'));
                  const s = await import(url('kernel/start.js'));
                  const m = await import(url('kernel/model.js'));
                  const ind = await import(url('kernel/indicators.js'));
                  const THREE = await import('three');
                  const issue = (i) => [i.text, i.names || []];
                  const loaded = window.__api.specs.issues.map(issue);
                  const index = r.indexNames(names.map((name, i) => ({ name, i })), (item) => item.name);
                  const ladder = queries.map((q) => {
                    const found = r.resolveName(index, q);
                    return [found.nodes ? found.nodes.map((item) => item.i) : null, found.status];
                  });
                  const starts = ['a:probe_start', 'b:probe_start'].map((name) => {
                    const node = new THREE.Object3D();
                    node.userData.name = name;
                    m.current.add(node);
                    return node;
                  });
                  const start = () => {
                    s.setStartName(null);
                    s.setStartName('probe_start');
                    return s.startNode ? s.startNode.userData.name : null;
                  };
                  const tied = start();
                  starts[1].removeFromParent();
                  const alone = start();
                  starts[0].removeFromParent();
                  const scene = new THREE.Group();
                  for (const name of ['A:Glow', 'B:Glow', 'C:Lamp']) {
                    const mesh = new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshStandardMaterial({ name }));
                    mesh.name = name;
                    scene.add(mesh);
                  }
                  const json = { scenes: [{ nodes: [0] }], nodes: [{ name: 'data_export', extras: { [key]: JSON.stringify(record) } }] };
                  const holder = new THREE.Group();
                  const issues = [];
                  ind.setupIndicators([{ gltf: { scene, parser: { json } } }], holder, issues);
                  const cards = holder.children.map((card) => card.name).sort();
                  ind.clearIndicators();
                  return { ladder, tied, alone, cards, loaded, unglowing: issues.map(issue) };
                }""",
                [names, queries, ptk.SceneRecords.VISIBILITY.key, record],
            )

        # Two parts, each shipping the start camera: names are unique only
        # within a file, so nothing tells the two apart.
        found = self._load([self._camera_only_glb(), self._camera_only_glb()], then=probe)
        self.assertEqual(found["ladder"], expected)
        self.assertIsNone(found["tied"], "two start nodes of the leaf: none")
        self.assertEqual(found["alone"], "a:probe_start", "the one of the leaf")
        self.assertEqual(found["cards"], ["C:Lamp glow"], "Glow's leaf names two materials: neither")
        self.assertEqual(
            [names for text, names in found["loaded"] if text.startswith("no view starts at user_pos")],
            [["camera_only.glb: user_pos", "camera_only (2).glb: user_pos"]],
            found["loaded"],
        )
        self.assertEqual([names for _text, names in found["unglowing"]], [["Glow"]], found["unglowing"])

    def test_an_authored_highlight_drives_the_materials_emissive(self):
        """The second channel of the pointer table plays like the first.

        A highlight is an additive emissive ramp written to
        ``/materials/N/emissiveFactor``; the page binds it to
        ``material.emissive`` as a colour track. Same mixer, same playhead --
        and no ``transparent``: an additive glow must not pay for alpha sorting.
        """
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write(self.HIGHLIGHT_PROBE_JS)
        found = self._load(self._highlighted_glb(), probe=probe)

        self.assertEqual(found["errors"], [])
        self.assertTrue(found["found"]["glower"], "fixture node missing")
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(sorted(samples), [0.0, 1.0, 2.0])
        for got, want in zip(samples[0.0]["glower"], [0.0, 0.0, 0.0]):
            self.assertAlmostEqual(got, want, places=3)
        for got, want in zip(samples[1.0]["glower"], [0.1, 0.25, 0.5]):
            self.assertAlmostEqual(got, want, places=3)
        for got, want in zip(samples[2.0]["glower"], [0.2, 0.5, 1.0]):
            self.assertAlmostEqual(got, want, places=3)
        self.assertFalse(samples[2.0]["glowerTransparent"], "highlight must not blend")
        # The material was isolated: the untouched sharer never glows.
        self.assertFalse(found["sharedInstance"])
        for c in samples[2.0]["untouched"]:
            self.assertAlmostEqual(c, 0.0, places=3)

    def _fade_load(self, glb):
        """`_load`, but driving the fade probe instead of the general one."""
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write(self.FADE_PROBE_JS)
        return self._load(glb, probe=probe)

    def test_an_authored_fade_actually_ramps_in_the_preview(self):
        """The deliverable's alpha channels are PLAYED, not merely carried.

        three.js implements no extension that animates alpha, so its loader
        drops the KHR_animation_pointer channels on the floor; until the page
        wired them into the mixer itself, every authored fade rendered as a pop
        -- the preview showing something the DCC does not.
        """
        found = self._fade_load(self._faded_glb())

        self.assertEqual(found["errors"], [])
        self.assertTrue(found["found"]["faded"], "fixture node missing")
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(sorted(samples), [0.0, 1.0, 2.0])
        # alpha = frame / 60 = (t * 30) / 60 = t / 2
        self.assertAlmostEqual(samples[0.0]["faded"], 0.0, places=3)
        self.assertAlmostEqual(samples[1.0]["faded"], 0.5, places=3)
        self.assertAlmostEqual(samples[2.0]["faded"], 1.0, places=3)
        # Blended only while it fades; opaque, as authored, at full opacity.
        self.assertTrue(samples[1.0]["fadedTransparent"], "not blended mid-fade")
        self.assertFalse(samples[2.0]["fadedTransparent"], "still blended at rest")

    def test_the_fade_is_carried_by_the_files_own_channels(self):
        """ONE statement of the fade, and it is the glTF's.

        The page plays the deliverable's KHR_animation_pointer channels -- the
        same bytes any extension-aware viewer plays -- by handing them to the
        mixer as ordinary keyframe tracks. With `data_export.animation` gone
        there is no side block to fall back on, so a fade that still plays can
        only have come from the animation itself.
        """
        found = self._fade_load(self._faded_glb(manifest=False))

        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertAlmostEqual(samples[0.0]["faded"], 0.0, places=3)
        self.assertAlmostEqual(samples[1.0]["faded"], 0.5, places=3)
        self.assertAlmostEqual(samples[2.0]["faded"], 1.0, places=3)

    def test_every_node_of_that_id_fades_not_just_the_first(self):
        """Each place of an instance carries its id, and the gate already drives all of them.

        A fade that drove only the first would leave the twin at full alpha
        while its visibility gate switched -- which reads as the fade being
        broken on some objects and not others.
        """
        found = self._fade_load(self._faded_glb())

        self.assertEqual(found["errors"], [])
        self.assertTrue(found["found"]["twin"], "fixture twin missing")
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertAlmostEqual(samples[1.0]["twin"], 0.5, places=3)
        self.assertAlmostEqual(samples[2.0]["twin"], 1.0, places=3)

    def test_the_fade_does_not_dissolve_everything_sharing_the_material(self):
        """Only the named node's subtree fades; the shared instance is copied."""
        found = self._fade_load(self._faded_glb())

        self.assertEqual(found["errors"], [])
        self.assertFalse(
            found["sharedInstance"],
            "the faded subtree still shares its material with un-faded geometry",
        )
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertAlmostEqual(samples[0.0]["untouched"], 1.0, places=3)
        self.assertAlmostEqual(samples[1.0]["untouched"], 1.0, places=3)

    def test_a_fade_leaves_the_file_opaque_and_blends_only_while_below_1(self):
        """Opaque at rest (``render_effects`` v2): the GLB keeps the material's
        authored alpha mode, so the page loads it opaque, writing depth; it is
        blended for the frames its alpha is below 1 -- at 0 as at 0.5 -- and
        back to opaque at 1."""
        glb = self._faded_glb()
        with ptk.MeshConvert.open_glb(glb) as session:
            modes = {m.get("alphaMode", "OPAQUE") for m in session.gltf["materials"]}
        self.assertEqual(modes, {"OPAQUE"})
        found = self._fade_load(glb)
        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(
            [(samples[t]["fadedTransparent"], samples[t]["fadedDepthWrite"]) for t in (0.0, 1.0, 2.0)],
            [(True, False), (True, False), (False, True)],
        )

    def test_the_hud_counts_the_faded_material_once(self):
        """The HUD's "animated material" count: the distinct glTF materials a
        channel drives -- the one faded copy, however many meshes and twins
        wear it."""
        found = self._fade_load(self._faded_glb())
        self.assertEqual(found["errors"], [])
        self.assertEqual(found["animation"]["materials"], 1)
        self.assertGreaterEqual(found["animation"]["tracks"], 1)

    def test_an_authored_blend_material_keeps_its_mode_through_a_fade(self):
        """A material authored BLEND (a window) keeps its mode at rest too:
        blended, writing no depth, at full opacity as during the fade."""
        found = self._fade_load(self._faded_glb(mode="BLEND"))
        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(
            (samples[2.0]["fadedTransparent"], samples[2.0]["fadedDepthWrite"]),
            (True, False),
        )

    def test_a_file_built_before_v2_still_writes_depth_once_opaque(self):
        """A GLB the build wrote before ``render_effects`` v2 (its fade copies
        BLEND for good, its channels saying nothing of what they play) is
        drawn as the page always drew it: depth on at full opacity, so a solid
        object never shows its far faces through its near ones."""
        found = self._fade_load(self._faded_glb(legacy=True))
        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(
            [(samples[t]["fadedTransparent"], samples[t]["fadedDepthWrite"]) for t in (1.0, 2.0)],
            [(True, False), (True, True)],
        )

    def test_a_highlight_over_a_map_sets_the_map_aside_only_while_it_glows(self):
        """The GLB keeps the emissive map; while the highlight is above 0 the
        page sets it aside (the glow is the highlight itself, the map's
        strength set aside with it), and at rest the map is back -- and the
        material's sharer never loses its map."""
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("window.__times = [0.25, 1.0, 1.75];\n" + self.HIGHLIGHT_PROBE_JS)
        found = self._load(self._highlighted_glb(mapped=True), probe=probe)

        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(sorted(samples), [0.25, 1.0, 1.75])
        self.assertEqual(
            [samples[t]["glowerMapped"] for t in (0.25, 1.0, 1.75)],
            [True, False, True],
            "the map is set aside while glowing, back at rest",
        )
        for got, want in zip(samples[1.0]["glower"], [0.2, 0.5, 1.0]):
            self.assertAlmostEqual(got, want, places=3)
        for got in samples[0.25]["glower"] + samples[1.75]["glower"]:
            self.assertAlmostEqual(got, 1.0, places=3)
        self.assertEqual(samples[1.0]["glowerIntensity"], 1)
        self.assertTrue(all(s["untouchedMapped"] for s in found["samples"]))

    def test_a_highlight_poses_its_map_at_the_ramps_first_key(self):
        """A pose at a ramp's first key -- the clip's t=0 a clip switch poses,
        and 0.5 s, where the fixture's highlight starts to rise -- draws the
        material as authored: the map on, the factor its own. CHANGED
        (2026-11-07, the defect fixed): the exporter stated the glow from the
        ramp's first key, where the factor is still white, so the page set
        the map aside and drew a uniform white surface for that instant."""
        probe = self.temp.path(extension=".js")
        with open(probe, "w", encoding="utf-8") as fh:
            fh.write("window.__times = [0.0, 0.5, 0.75, 1.5];\n" + self.HIGHLIGHT_PROBE_JS)
        found = self._load(self._highlighted_glb(mapped=True), probe=probe)

        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        self.assertEqual(
            [samples[t]["glowerMapped"] for t in (0.0, 0.5, 0.75, 1.5)],
            [True, True, False, True],
            "the map at rest, set aside only while the glow is above 0",
        )
        for t in (0.0, 0.5, 1.5):
            for got in samples[t]["glower"]:
                self.assertAlmostEqual(got, 1.0, places=3, msg=f"t={t}: the factor its own")
        for got, want in zip(samples[0.75]["glower"], [0.1, 0.25, 0.5]):
            self.assertAlmostEqual(got, want, places=3)

    def test_a_faded_surface_writes_depth_only_once_it_is_opaque(self):
        """The artifact that reads as inverted normals.

        glTF has no depth field, so GLTFLoader derives one: ``alphaMode: BLEND``
        turns depth writes OFF. Right for a window, wrong for a solid object
        that merely fades -- and since alphaMode belongs to the material rather
        than to the clip, an object that fades in during one shot then renders
        with its far faces drawn over its near ones in every other shot too
        (measured on the production assembly: 15 materials, all of them
        depthWrite false at full alpha). Restoring it wholesale would be the
        opposite bug, so the state follows the alpha the mixer is driving.
        """
        found = self._fade_load(self._faded_glb())

        self.assertEqual(found["errors"], [])
        samples = {round(s["t"], 3): s for s in found["samples"]}
        # Mid-ramp at half alpha: no depth writes, or a half-transparent
        # object punches a hole in whatever is drawn behind it.
        self.assertAlmostEqual(samples[1.0]["faded"], 0.5, places=3)
        self.assertIs(samples[1.0]["fadedDepthWrite"], False)
        # Fully faded in: depth writes back on, and the mesh occludes itself.
        self.assertAlmostEqual(samples[2.0]["faded"], 1.0, places=3)
        self.assertIs(samples[2.0]["fadedDepthWrite"], True)

    def test_the_depth_rule_reaches_every_mesh_sharing_a_faded_material(self):
        """One representative mesh per material carries the mixer's track --
        two would drive the same property twice a frame -- but the depth rule
        is an onBeforeRender hook, so it only runs for meshes it is installed
        on. Left on the representative alone it goes stale the moment that one
        is frustum-culled and its twin is not.

        Asserted on the hook rather than on ``depthWrite``: the two faded
        meshes share one material instance, so the VALUE agrees whether or not
        the fix is in.
        """
        found = self._fade_load(self._faded_glb())

        self.assertEqual(found["errors"], [])
        self.assertTrue(found["found"]["twin"], "fixture twin missing")
        self.assertTrue(found["depthHooked"]["faded"])
        self.assertTrue(found["depthHooked"]["twin"])
        # Not on the un-faded mesh: it keeps its own opaque material, and
        # hooking it would be claiming it fades.
        self.assertFalse(found["depthHooked"]["untouched"])

    # ------------------------------------------------------------ a share
    @staticmethod
    def _close_guest_page(page):
        """Close *page* as a guest's tab leaves: its ``pagehide`` beacon, then
        the close.

        Dispatched while the page is alive, because a real close runs
        ``pagehide`` only if the renderer answers within Chromium's unload
        deadline: a main thread busy for about a second at that moment tears
        the page down with no beacon at all (measured 2026-10-24: 4/4 lost at
        1-3 s of work, 0/2 at 0.3 s), which the full suite's load did once
        (2026-10-23) -- and the server then retires the tab only by
        ``VIEWER_TIMEOUT``. The page's own handler still sends the beacon, so
        a wrong event, URL or id fails as before; the real close follows,
        and its beacon, if it gets one out, retires nothing twice.
        """
        page.evaluate("() => dispatchEvent(new PageTransitionEvent('pagehide'))")
        page.close(run_before_unload=True)

    def test_a_guest_sees_the_model_and_nothing_that_writes(self):
        """The page as a share delivers it: through the guest listener, under
        a public name, in a secure context -- which is what a tunnel adds, so
        the flags stand in for one with no network. The guest loads the model
        and can enter VR (``navigator.xr``), is marked a guest, never receives
        the owner-only script (Export offers the GLB -- the link IS the
        deliverable -- and no Image), is counted while open and retired by its
        own close beacon -- and none of it touches the owner's viewer state."""
        import time


        server = ptk.PreviewServer(viewer=True, title="live-test", port=0).start()
        server.set_scripts(["snapshot"])
        server.add_script("probe", self.probe)
        server.publish(self._animated_glb())
        port = server.start_guest()
        server.admit_host(f"share.example.test:{port}")
        origin = f"http://share.example.test:{port}"
        console = []
        try:
            with live_browser(
                "--host-resolver-rules=MAP share.example.test 127.0.0.1",
                f"--unsafely-treat-insecure-origin-as-secure={origin}",
            ) as browser:
                page = browser.new_page()
                serve_cdn_from_cache(page)
                page.on("pageerror", lambda e: console.append(f"[pageerror] {e}"))
                page.goto(origin + "/", wait_until="domcontentloaded", timeout=120_000)
                page.wait_for_function(
                    "() => window.__probe && window.__probe.ready === true",
                    timeout=180_000,
                )
                found = page.evaluate(
                    """() => ({
                      guest: window.__api.guest,
                      secure: window.isSecureContext,
                      xr: 'xr' in navigator,
                      meshes: window.__probe.meshes,
                      buttons: [...document.querySelectorAll('#controls button')]
                        .filter((b) => !b.closest('[hidden]'))
                        .map((b) => b.textContent.trim()),
                      saveHidden: document.getElementById('normalSave').hidden,
                    })"""
                )
                found["export"] = self._menu_items(page, "Export")
                found["guests_open"] = server.guest_count()
                self._close_guest_page(page)
                # The beacon is asynchronous, and a loaded machine (a full suite) has
                # taken over 10 s to deliver it: the loop leaves as soon as it lands.
                deadline = time.monotonic() + 30
                while server.guest_count() and time.monotonic() < deadline:
                    time.sleep(0.1)
                found["guests_closed"] = server.guest_count()
                found["owner_viewer"] = server.has_viewer()
        finally:
            server.stop()

        self.assertEqual(console, [])
        self.assertIs(found["guest"], True)
        self.assertIs(found["secure"], True)
        self.assertIs(found["xr"], True, "a secure-context guest must get WebXR")
        self.assertEqual(found["meshes"], 1)
        self.assertEqual(found["export"], [["GLB", ""]], "an owner-only script's item")
        self.assertIs(found["saveHidden"], True)
        self.assertEqual((found["guests_open"], found["guests_closed"]), (1, 0))
        self.assertIs(found["owner_viewer"], False)

    def test_a_private_share_serves_the_whole_page_under_its_own_path(self):
        """A private link is the page under ``/<token>/``: every URL the page
        asks for is relative, so the kernel, its manifest, the scripts, the
        model and the close beacon all resolve inside the segment -- and the
        bare provider address opens nothing. Shared through a provider whose
        link is the guest listener on loopback (a secure context), so the
        page runs exactly as a guest's does, with no network."""
        import time
        import urllib.error
        import urllib.request
        import unittest.mock


        loopback = {
            "label": "Loopback tunnel",
            "executable": sys.executable,
            "args": [
                "-u",
                "-c",
                "import time; print('http://{host}:{port}', flush=True); "
                "time.sleep(600)",
            ],
            "url": r"(http://127\.0\.0\.1:\d+)",
            "ready": None,
            "public": True,
            "install": "https://example.test/install",
        }
        server = ptk.PreviewServer(viewer=True, title="live-test", port=0).start()
        server.add_script("probe", self.probe)
        server.publish(self._animated_glb())
        console = []
        try:
            with unittest.mock.patch.dict(
                ptk.ShareTunnel.PROVIDERS, {"loopback": loopback}
            ):
                info = server.share(provider="loopback", private=True, alias=False)
                link = info["url"]
                root = link[: link.index("/", len("http://"))] + "/"
                with self.assertRaises(urllib.error.HTTPError) as outside:
                    urllib.request.urlopen(root, timeout=5)
                with live_browser() as browser:
                    page = browser.new_page()
                    serve_cdn_from_cache(page)
                    page.on("pageerror", lambda e: console.append(f"[pageerror] {e}"))
                    page.goto(link, wait_until="domcontentloaded", timeout=120_000)
                    page.wait_for_function(
                        "() => window.__probe && window.__probe.ready === true",
                        timeout=180_000,
                    )
                    found = page.evaluate(
                        "() => ({guest: window.__api.guest, meshes: window.__probe.meshes})"
                    )
                    found["guests_open"] = server.guest_count()
                    self._close_guest_page(page)
                    # The beacon is asynchronous, and a loaded machine (a full suite) has
                    # taken over 10 s to deliver it: the loop leaves as soon as it lands.
                    deadline = time.monotonic() + 30
                    while server.guest_count() and time.monotonic() < deadline:
                        time.sleep(0.1)
                    found["guests_closed"] = server.guest_count()
        finally:
            server.stop()

        self.assertEqual(outside.exception.code, 404, "the bare address opened")
        self.assertEqual(console, [])
        self.assertIs(found["guest"], True)
        self.assertEqual(found["meshes"], 1)
        self.assertEqual((found["guests_open"], found["guests_closed"]), (1, 0))

    # ------------------------------------------------- getting around in VR
    # The page's headset locomotion, driven through the same `update(delta,
    # input)` the page feeds from each XRFrame -- a headless browser has no
    # headset, but the rig's behavior is all in that step, on plain values.
    # One page serves every scenario (`_locomotion`), the rig reset between.

    def _walkable_glb(self, start=False, moved=False):
        """A floor to walk on, a 0.3 m step, a 1 m ledge and a wall facing +z.

        Authored away from the origin and off the floor (every point shifted
        by SHIFT), so the page has to centre it and stand it down: laid out,
        the scene coordinates are the ones written here.

        *start* adds the nodes a view starts at, as the DCCs deliver them: a
        camera ``user_pos`` 1.6 m above the platform, looking back along -x
        and 20 degrees down, its clip planes ones no view of this
        model would open with; and, under a group, a namespaced
        ``set:spawn_empty`` on the floor the way a Blender Empty arrives --
        turned -90 degrees about x and scaled 100, so its -z points down and
        its +y, Blender's forward, along its heading of -45 degrees.

        *moved* holds the ``user_pos`` camera as the FBX conversion holds one
        whose node has a child (``_Fbx2Gltf._hold_cameras``): the node keeps
        its rest with the turn taken off, the camera rides
        ``user_pos_camera``, turned, the same view; and a camera child named
        past that (``user_pos_camera_lens``), listed first, looks elsewhere.
        """

        def facing_z(x0, x1, y0, y1, z):
            return [(x0, y0, z), (x1, y0, z), (x0, y1, z),
                    (x1, y0, z), (x1, y1, z), (x0, y1, z)]  # fmt: skip

        shift = (10.0, 2.0, -7.0)
        gltf, blob = self._parts_gltf(
            {
                "floor": _floor(-6, 6, -6, 6, 0),
                "platform": _floor(2, 4, -1, 1, 0.3),
                "ledge": _floor(-4, -2, 1, 3, 1.0),
                "wall": facing_z(-3, 3, 0, 3, -5),
            },
            shift,
        )
        if start:
            first = len(gltf["nodes"])
            gltf["cameras"] = [
                {
                    "type": "perspective",
                    "perspective": {
                        "yfov": 0.5,
                        "aspectRatio": 1.5,
                        "znear": 10.0,
                        "zfar": 100000.0,
                    },
                }
            ]
            gltf["nodes"] += [
                {
                    "name": "user_pos",
                    "camera": 0,
                    "translation": [3 + shift[0], 1.9 + shift[1], 0 + shift[2]],
                    "rotation": _yaw_pitch(90, -20),
                },
                {
                    "name": "set_grp",
                    "translation": list(shift),
                    "children": [first + 2],
                },
                {
                    "name": "set:spawn_empty",
                    "translation": [-5, 0, -4],
                    "rotation": _yaw_pitch(-45, -90),
                    "scale": [100, 100, 100],
                },
            ]
            gltf["scenes"][0]["nodes"] += [first, first + 1]
        if moved:
            from pythontk.file_utils.mesh_convert._fbx2gltf import _Fbx2Gltf
            from pythontk.math_utils.quaternion import Quaternion

            node, turn = gltf["nodes"][first], _Fbx2Gltf.CAMERA_TURN
            back = Quaternion.conjugate(turn)
            node["rotation"] = list(Quaternion.multiply(node["rotation"], back))
            held, count = node.pop("camera"), len(gltf["nodes"])
            node["children"] = [count, count + 1]
            gltf["nodes"] += [
                {"name": f"user_pos{_Fbx2Gltf.CAMERA_SUFFIX}_lens", "camera": held, "translation": [0, 0, -2]},
                {"name": f"user_pos{_Fbx2Gltf.CAMERA_SUFFIX}", "camera": held, "rotation": list(turn)},
            ]
        name = "walkable_moved.glb" if moved else "walkable_start.glb"
        return self._pack_glb(gltf, blob, name if start else "walkable.glb")

    @staticmethod
    def _parts_gltf(parts, shift=(0.0, 0.0, 0.0)):
        """A glTF of one mesh node per ``name: triangles`` in *parts*, every
        point moved by *shift*; returns ``(gltf, blob)`` for :meth:`_pack_glb`."""
        blob = b""
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": list(range(len(parts)))}],
            "nodes": [],
            "meshes": [],
            "accessors": [],
            "bufferViews": [],
        }
        for index, (name, triangles) in enumerate(parts.items()):
            points = [tuple(c + s for c, s in zip(p, shift)) for p in triangles]
            data = struct.pack(f"<{len(points) * 3}f", *(c for p in points for c in p))
            gltf["bufferViews"].append(
                {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
            )
            gltf["accessors"].append(
                {
                    "bufferView": index,
                    "componentType": 5126,
                    "count": len(points),
                    "type": "VEC3",
                    "min": [min(p[axis] for p in points) for axis in range(3)],
                    "max": [max(p[axis] for p in points) for axis in range(3)],
                }
            )
            gltf["meshes"].append(
                {"name": name, "primitives": [{"attributes": {"POSITION": index}}]}
            )
            gltf["nodes"].append({"name": name, "mesh": index})
            blob += data
        return gltf, blob

    def _pack_glb(self, gltf, blob, name):
        """*gltf* and its binary *blob* as the GLB *name*, in a tracked folder.

        No BIN chunk (and no buffer) when *blob* is empty: a file carrying
        nothing but nodes is a valid GLB, and a zero-length buffer is not.
        """
        if blob:
            gltf["buffers"] = [{"byteLength": len(blob)}]
        # As _write: the records ride the data_export node (glb_dump).
        json_bytes = json.dumps(ptk.SceneRecords.glb_dump(gltf)).encode("utf-8")
        json_bytes += b" " * ((4 - len(json_bytes) % 4) % 4)
        blob += b"\0" * ((4 - len(blob) % 4) % 4)
        chunks = struct.pack("<I4s", len(json_bytes), b"JSON") + json_bytes
        if blob:
            chunks += struct.pack("<I4s", len(blob), b"BIN\0") + blob
        out = os.path.join(self.temp.dir_path(), name)
        with open(out, "wb") as fh:
            fh.write(struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)))
            fh.write(chunks)
        return out

    def _ground_glb(self, size=150.0):
        """One flat ground *size* m square: framed whole, the desktop camera
        stands ~230 m off, and the near plane sized to that is 0.23 m."""
        half = size / 2
        gltf, blob = self._parts_gltf({"ground": _floor(-half, half, -half, half, 0)})
        return self._pack_glb(gltf, blob, "ground.glb")

    def _terrain_glb(self, cells=200, span=40.0, amplitude=1.0, wavelength=12.0):
        """Dense rolling ground: *cells* x *cells* quads -- 80,000 triangles by
        default, as ONE indexed mesh -- over *span* m, at height
        ``amplitude * (1 - cos(kx) cos(kz))``: 0 at the origin, where a session
        with no start stands, rising to twice *amplitude*, and walkable
        everywhere (28 degrees at its steepest). Symmetric about the origin
        and lowest there, so the page's layout leaves it where it is written.
        """
        import numpy as np

        axis = np.linspace(-span / 2, span / 2, cells + 1)
        x, z = np.meshgrid(axis, axis)  # rows run along z, columns along x
        k = 2 * np.pi / wavelength
        y = amplitude * (1 - np.cos(k * x) * np.cos(k * z))
        positions = np.stack([x, y, z], axis=-1).reshape(-1, 3).astype(np.float32)
        column, row = np.meshgrid(np.arange(cells), np.arange(cells))
        a = (row * (cells + 1) + column).ravel()
        b, c = a + 1, a + cells + 1
        # (a, c, b) and (b, c, d) face +y, as `_floor`'s pair does.
        indices = np.stack([a, c, b, b, c, c + 1], axis=1).astype(np.uint32).ravel()
        vertex_bytes = positions.tobytes()
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"name": "terrain", "mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(vertex_bytes)},
                {
                    "buffer": 0,
                    "byteOffset": len(vertex_bytes),
                    "byteLength": indices.nbytes,
                },
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": len(positions),
                    "type": "VEC3",
                    "min": positions.min(axis=0).tolist(),
                    "max": positions.max(axis=0).tolist(),
                },
                {
                    "bufferView": 1,
                    "componentType": 5125,
                    "count": len(indices),
                    "type": "SCALAR",
                },
            ],
        }
        return self._pack_glb(gltf, vertex_bytes + indices.tobytes(), "terrain.glb")

    def _camera_only_glb(self):
        """A push holding the start camera and nothing drawable: ``user_pos``
        1.6 m up, 4 m back along +z, looking down -z."""
        gltf = {
            "asset": {"version": "2.0"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "cameras": [
                {
                    "type": "perspective",
                    "perspective": {"yfov": 0.8, "aspectRatio": 1.5, "znear": 0.1},
                }
            ],
            "nodes": [{"name": "user_pos", "camera": 0, "translation": [0, 1.6, 4]}],
        }
        return self._pack_glb(gltf, b"", "camera_only.glb")

    _locomotion_found = None

    def _locomotion(self):
        """Every scenario's findings, from one page load shared by the class."""
        cls = type(self)
        if cls._locomotion_found is None:
            found = self._load(
                self._walkable_glb(),
                then=lambda server, page: {"motion": page.evaluate(LOCOMOTION_JS)},
            )
            cls._locomotion_found = found
        return cls._locomotion_found

    def test_the_model_stands_at_true_scale_centred_on_the_floor(self):
        """No fitted mode: the model keeps its size, and only moves to stand
        centered on the floor. Fitted, this 3 m fixture would be 1.5 m tall."""
        found = self._locomotion()
        layout = found["motion"]["layout"]

        self.assertEqual(found["console_errors"], [])
        self.assertIs(layout["scaleToggle"], False, "the Scale toggle is gone")
        self.assertEqual(layout["scale"], [1, 1, 1])
        for got, want in zip(layout["box"], ([-6, 0, -6], [6, 3, 6])):
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, places=4)
        self.assertEqual(layout["boxAfterR"], layout["box"], "'r' still rescales")

    def test_a_flick_turns_45_degrees_once_about_the_head(self):
        """A held stick is one turn, not one a frame, and the view pivots
        where you stand instead of swinging you round the play space."""
        turn = self._locomotion()["motion"]["turn"]

        self.assertEqual(turn["events"], ["turn"])
        self.assertAlmostEqual(turn["yaw"], -math.pi / 4)  # right: clockwise
        for before, after in zip(turn["headBefore"], turn["headAfter"]):
            self.assertAlmostEqual(before, after, places=9)
        self.assertAlmostEqual(turn["yawBack"], 0.0, places=12)

    def test_forward_aims_and_release_jumps_through_a_blink(self):
        """The jump waits for black, then puts the HEAD over the landing (not
        the play space's centre) at the landing's height, heading unchanged."""
        tp = self._locomotion()["motion"]["teleport"]

        self.assertEqual(tp["aimEvents"], ["aim"])
        self.assertGreater(tp["arcPoints"], 2)
        self.assertIs(tp["target"]["valid"], True)
        self.assertAlmostEqual(tp["target"]["point"][1], 0.0, places=5)
        self.assertGreater(tp["fadeWhileLeaving"], 0.0)
        self.assertEqual(
            (tp["rigWhileLeaving"]["x"], tp["rigWhileLeaving"]["z"]),
            (0, 0),
            "the jump happened before the view went black",
        )
        self.assertEqual(tp["events"].count("land"), 1)
        self.assertAlmostEqual(tp["headAfter"][0], tp["target"]["point"][0], places=6)
        self.assertAlmostEqual(tp["headAfter"][2], tp["target"]["point"][2], places=6)
        self.assertAlmostEqual(tp["rigAfter"]["y"], 0.0, places=5)
        self.assertEqual(tp["rigAfter"]["yaw"], 0)
        self.assertEqual(tp["fadeAfter"], 0)

    def test_a_jump_onto_a_raised_floor_stands_you_on_it(self):
        platform = self._locomotion()["motion"]["platform"]

        self.assertIs(platform["found"], True, "no aim landed on the platform")
        self.assertAlmostEqual(platform["rig"]["y"], 0.3, places=5)
        self.assertAlmostEqual(platform["headAfter"][1], 1.9, places=5)
        self.assertAlmostEqual(platform["headAfter"][0], platform["point"][0], places=6)

    def test_a_wall_is_no_landing(self):
        wall = self._locomotion()["motion"]["wall"]

        self.assertIsNotNone(wall["target"], "the arc never reached the wall")
        self.assertAlmostEqual(wall["target"]["point"][2], -5.0, places=5)
        self.assertIs(wall["target"]["valid"], False)
        self.assertEqual(wall["rig"], {"x": 0, "y": 0, "z": 0, "yaw": 0})

    def test_a_pivot_turned_since_load_is_struck_where_it_now_stands(self):
        """A script turning the pivot (the turntable, before a session) moves
        every mesh; surfaces read only at load would leave each box where its
        mesh used to be, and the arc would pass through the wall."""
        turned = self._locomotion()["motion"]["turnedPivot"]

        self.assertIsNotNone(turned["target"], "the arc struck nothing")
        self.assertAlmostEqual(turned["target"]["point"][2], 5.0, places=4)
        self.assertIs(turned["target"]["valid"], False)

    def test_pulling_back_cancels_the_aim(self):
        cancel = self._locomotion()["motion"]["cancel"]

        self.assertIs(cancel["aimedValid"], True)
        self.assertIs(cancel["aimingAfterPullBack"], False)
        self.assertEqual(cancel["rig"], {"x": 0, "y": 0, "z": 0, "yaw": 0})

    def test_the_left_stick_walks_where_you_look_eased_in_and_out(self):
        walk = self._locomotion()["motion"]["walk"]
        full_step = 2.0 / 72  # a frame at full speed

        self.assertGreater(walk["firstStep"], 0.0)
        self.assertLess(walk["firstStep"], full_step / 2, "it starts at full speed")
        self.assertAlmostEqual(walk["oneSecond"]["x"], 0.0, places=6)
        self.assertTrue(1.7 < walk["oneSecond"]["z"] < 1.9, walk["oneSecond"])
        self.assertGreater(walk["vignetteMoving"], 0.3)
        coasted = walk["stopped"]["z"] - walk["oneSecond"]["z"]
        self.assertTrue(0.0 < coasted < 0.3, f"coasted {coasted} m to a stop")
        self.assertLess(walk["settled"]["z"] - walk["stopped"]["z"], 0.01)
        self.assertLess(walk["vignetteStopped"], 0.02)

    def test_walking_follows_a_step_up_but_not_a_ledge(self):
        found = self._locomotion()["motion"]

        self.assertTrue(2 < found["stepUp"]["x"] < 4, found["stepUp"])
        self.assertAlmostEqual(found["stepUp"]["y"], 0.3, places=3)
        self.assertTrue(1 < found["ledge"]["head"][2] < 3, "never reached the ledge")
        self.assertAlmostEqual(found["ledge"]["rig"]["y"], 0.0, places=6)

    def test_the_reference_offset_is_the_rigs_inverse(self):
        """What the page hands WebXR must put tracked poses exactly where the
        rig says they are -- an error here moves the world, not the viewer."""
        offset = self._locomotion()["motion"]["offset"]

        for via, direct in zip(offset["viaOffset"], offset["toScene"]):
            self.assertAlmostEqual(via, direct, places=9)

    # --------------------------------------------------- where a view starts
    # The start node the server names (`user_pos` by default): a camera the
    # desktop view opens through and a headset session stands under. One page
    # for every scenario, as above; the server's name changed live on it.

    _start_found = None

    def _start(self):
        """The start scenarios' findings, from one page load shared by the class."""
        cls = type(self)
        if cls._start_found is None:

            def scenario(server, page):
                found = {"first": page.evaluate(START_JS)}
                server.locomotion = False
                page.wait_for_function(
                    "() => window.__api.locomotion.enabled === false", timeout=30_000
                )
                found["locked"] = page.evaluate(LOCKED_JS)
                server.locomotion = True
                page.wait_for_function(
                    "() => window.__api.locomotion.enabled === true", timeout=30_000
                )
                server.user_pos = "spawn_empty"
                page.wait_for_function(
                    "() => { const s = window.__api.headset.start;"
                    " return !!s && Math.abs(s.point.x + 5) < 1e-6; }",
                    timeout=30_000,
                )
                found["renamed"] = page.evaluate(
                    "() => { const s = window.__api.headset.start;"
                    " return { point: s.point.toArray(), heading: s.heading,"
                    " camera: window.__api.camera.position.toArray() }; }"
                )
                server.user_pos = None
                page.wait_for_function(
                    "() => window.__api.headset.start === null", timeout=30_000
                )
                found["none"] = page.evaluate(NO_START_JS)
                return found

            cls._start_found = self._load(self._walkable_glb(start=True), then=scenario)
        return cls._start_found

    def test_a_start_camera_opens_the_desktop_view_through_it(self):
        """Its position, the way it looks, and its HORIZONTAL field of view --
        the one both DCCs hold for a landscape frame -- with the orbit turning
        about what it looks at: the floor 1.9 m below, 20 degrees down."""
        found = self._start()
        desktop = found["first"]["desktop"]

        self.assertEqual(found["console_errors"], [])
        for got, want in zip(desktop["position"], (3, 1.9, 0)):
            self.assertAlmostEqual(got, want, places=4)
        down = math.radians(20)
        for got, want in zip(desktop["look"], (-math.cos(down), -math.sin(down), 0)):
            self.assertAlmostEqual(got, want, places=4)
        reach = 1.9 / math.sin(down)
        for got, want in zip(desktop["target"], (3 - reach * math.cos(down), 0, 0)):
            self.assertAlmostEqual(got, want, places=3)
        across = math.tan(0.25) * 1.5  # the file's yfov and aspect: tan(hfov / 2)
        want_fov = math.degrees(2 * math.atan(across / desktop["aspect"]))
        self.assertAlmostEqual(desktop["fov"], want_fov, places=4)
        self.assertLess(desktop["far"], 1000, "the file's clip planes were used")
        self.assertLess(desktop["near"], 0.05)

    def test_a_session_starts_on_the_floor_under_the_start_facing_where_it_looks(self):
        """Only where and which way: the camera's height is the viewer's eyes,
        not their floor, and its pitch is the headset's to decide. The first
        frame goes out black -- it was posed from where the viewer stood -- and
        the view fades in at the start."""
        first = self._start()["first"]
        start, arrive = first["start"], first["arrive"]

        for got, want in zip(start["point"], (3, 0.3, 0)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertAlmostEqual(start["heading"], math.pi / 2, places=6)
        self.assertEqual(arrive["events"], ["arrive"])
        self.assertEqual(arrive["fade"], 1)
        self.assertIs(arrive["changed"], True)
        for got, want in zip(arrive["head"], (3, 1.9, 0)):
            self.assertAlmostEqual(got, want, places=6)
        facing = arrive["facing"]
        self.assertAlmostEqual(
            math.atan2(-facing[0], -facing[2]), math.pi / 2, places=6
        )
        self.assertAlmostEqual(arrive["rig"]["y"], 0.3, places=6)
        self.assertEqual(arrive["later"], [], "a session arrives once")
        self.assertEqual(arrive["fadeAfter"], 0)
        self.assertEqual(arrive["rigAfter"], arrive["rig"])
        self.assertEqual(
            first["again"], ["arrive"], "the next session starts there too"
        )

    def test_the_start_name_is_live_and_finds_a_namespaced_empty(self):
        """A name set on the server reaches the page without a publish; a
        namespace prefix is looked through; an Empty's heading is its +y
        (its -z points at the floor); and the desktop view stays put."""
        found = self._start()
        renamed = found["renamed"]

        for got, want in zip(renamed["point"], (-5, 0, -4)):
            self.assertAlmostEqual(got, want, places=4)
        self.assertAlmostEqual(renamed["heading"], -math.pi / 4, places=6)
        for got, want in zip(renamed["camera"], found["first"]["desktop"]["position"]):
            self.assertAlmostEqual(got, want, places=9)

    def test_a_recenter_puts_a_viewer_still_at_the_start_back_there(self):
        """The headset's own recenter resets the tracked space under the viewer:
        one still standing where the start put them is put back -- head over
        it, facing its way -- while one who has walked off keeps their place."""
        recenter = self._start()["first"]["recenter"]

        self.assertEqual(recenter["events"], ["arrive"])
        self.assertAlmostEqual(recenter["head"][0], 3, places=6)
        self.assertAlmostEqual(recenter["head"][2], 0, places=6)
        facing = recenter["facing"]
        self.assertAlmostEqual(
            math.atan2(-facing[0], -facing[2]), math.pi / 2, places=6
        )
        self.assertEqual(recenter["afterWalking"], [])

    def test_with_locomotion_off_a_start_camera_holds_the_viewer(self):
        """Switched off on the server, live: the session still arrives under
        the camera, then no stick moves it -- no walk, turn, aim or jump, and
        nothing of it drawn -- and a recenter from across the room puts the
        viewer back on the viewpoint."""
        locked = self._start()["locked"]

        self.assertIs(locked["enabled"], False)
        self.assertEqual(locked["arrive"], ["arrive"])
        self.assertEqual(locked["events"], [])
        self.assertEqual(locked["after"], locked["placed"])
        self.assertIs(locked["aiming"], False)
        self.assertEqual(locked["arc"], 0)
        self.assertEqual(locked["vignette"], 0)
        for got, want in ((locked["head"][0], 3), (locked["head"][2], 0)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertEqual(locked["recenter"], ["arrive"])
        self.assertAlmostEqual(locked["recenterHead"][0], 3, places=6)
        self.assertAlmostEqual(locked["recenterHead"][2], 0, places=6)
        facing = locked["recenterFacing"]
        self.assertAlmostEqual(
            math.atan2(-facing[0], -facing[2]), math.pi / 2, places=6
        )

    def test_a_start_camera_on_a_child_of_its_own_is_the_start(self):
        """A start camera whose node holds a child rides a turned child of
        its own, ``<node>_camera`` (the FBX conversion's): the desktop view
        opens through it and a session faces where it looks, as with the
        camera on its node; a camera child of another name is no start.
        Before, the start was the plain node: the view framed the whole
        model and a session faced 90 degrees off. Added: 2026-12-09"""
        found = self._load(
            self._walkable_glb(start=True, moved=True),
            then=lambda server, page: {"first": page.evaluate(START_JS)},
        )
        desktop, start = found["first"]["desktop"], found["first"]["start"]

        self.assertEqual(found["console_errors"], [])
        for got, want in zip(desktop["position"], (3, 1.9, 0)):
            self.assertAlmostEqual(got, want, places=4)
        down = math.radians(20)
        for got, want in zip(desktop["look"], (-math.cos(down), -math.sin(down), 0)):
            self.assertAlmostEqual(got, want, places=4)
        for got, want in zip(start["point"], (3, 0.3, 0)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertAlmostEqual(start["heading"], math.pi / 2, places=6)

    def test_switched_off_mid_session_the_viewer_is_taken_back_to_the_start(self):
        """Locomotion off keeps a session where it started -- also when the
        switch is thrown on a viewer the sticks already carried off. They are
        taken back under the camera on the next frame, through the blink, and
        a recenter still returns them. Before, they stayed wherever they had
        walked to, and a recenter -- which re-arrived only a viewer still
        standing at the start -- left them there too."""
        mid = self._start()["locked"]["midSession"]

        walked = math.hypot(
            mid["walked"]["x"] - mid["placed"]["x"],
            mid["walked"]["z"] - mid["placed"]["z"],
        )
        self.assertGreater(walked, 1.0, "the fixture walk went nowhere")
        self.assertEqual(mid["events"], ["arrive"])
        self.assertEqual(mid["fade"], 1, "the move was not hidden")
        for got, want in ((mid["head"][0], 3), (mid["head"][2], 0)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertEqual(mid["later"], [], "taken back once, then held")
        self.assertEqual(mid["fadeAfter"], 0)
        self.assertEqual(mid["recenter"], ["arrive"])
        self.assertAlmostEqual(mid["recenterHead"][0], 3, places=6)
        self.assertAlmostEqual(mid["recenterHead"][2], 0, places=6)

    def test_without_a_start_a_session_starts_where_the_headset_stands(self):
        none = self._start()["none"]

        self.assertIsNone(none["start"])
        self.assertEqual(none["events"], [])
        self.assertEqual(none["rig"], {"x": 0, "y": 0, "z": 0, "yaw": 0})
        self.assertEqual(none["fade"], 0)

    def test_without_a_start_locomotion_off_holds_where_the_rig_began(self):
        """With no start node a session starts where the headset stands, and
        that is where switching locomotion off holds it: a viewer walked off
        is taken back to it, from black."""
        none = self._start()["none"]

        self.assertLess(none["walked"]["z"], -1.0, "the fixture walk went nowhere")
        self.assertEqual(none["switchedOff"]["events"], ["arrive"])
        self.assertEqual(none["switchedOff"]["rig"], none["rig"])
        self.assertEqual(none["switchedOff"]["fade"], 1)

    # ------------------------------------------------ a push, as it lands
    # What a push does to the page around it: where the new model stands when
    # a script has turned the pivot, and what a 'load' subscriber is told.

    _repush_found = None

    def _repush(self):
        """A room with a start camera, then -- the pivot turned 45 degrees in
        between, as the turntable leaves it -- the same room without one."""
        cls = type(self)
        if cls._repush_found is None:
            second = self._walkable_glb()

            def turn_then_push(server, page):
                page.evaluate("() => { window.__api.pivot.rotation.y = Math.PI / 4; }")
                server.publish(second)
                page.wait_for_function(
                    "() => window.__probe.loads >= 2", timeout=180_000
                )
                return {"placed": page.evaluate(PLACED_JS)}

            cls._repush_found = self._load(
                self._walkable_glb(start=True), then=turn_then_push
            )
        return cls._repush_found

    def test_a_push_under_a_turned_pivot_lands_centred_at_its_own_size(self):
        """The turntable keeps its angle across pushes, and the model is laid
        out in the PIVOT's frame -- but was measured in the world's, so under
        a turned pivot an off-origin model landed off-centre (measured: a
        quarter turn stood one at [3.0, 0.5, -17.0]) and the HUD quoted the
        size of its turned bounding box. Laid out right, the room turns about
        its own centre: its world box stays centered on the axis, on the floor."""
        found = self._repush()
        placed = found["placed"]

        self.assertEqual(found["errors"], [])
        self.assertEqual(found["console_errors"], [])
        self.assertAlmostEqual(placed["centre"][0], 0.0, places=4)
        self.assertAlmostEqual(placed["centre"][2], 0.0, places=4)
        self.assertAlmostEqual(placed["min"][1], 0.0, places=4)
        for axis, want in zip("xyz", (12, 3, 12)):
            self.assertAlmostEqual(placed["size"][axis], want, places=4, msg=axis)

    def test_a_load_subscriber_is_told_the_start_of_the_model_just_loaded(self):
        """`'load'` fired before the page had found the new model's start node
        or laid it out, so `viewer.headset.start` read during it answered from
        the model before -- nothing on the first push, and the REPLACED model's
        node (disposed with it) on the next. Now it is the model just loaded,
        standing on the floor: the first push's camera, the second's none."""
        starts = self._repush()["startsAtLoad"]

        self.assertEqual(len(starts), 2, starts)
        self.assertIsNotNone(starts[0], "the first push's start was not found")
        for got, want in zip(starts[0], (3, 0.3, 0)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertIsNone(starts[1], "the second push answered with the first's")

    def test_a_push_of_the_start_camera_alone_keeps_finite_clip_planes(self):
        """Nothing drawable is an EMPTY box, whose distance to any point is
        Infinity: the view opened through the camera with a far plane of
        Infinity and a NaN projection -- in a session three.js hands that far
        plane to `updateRenderState`, which refuses it and stops the XR loop."""
        found = self._load(
            self._camera_only_glb(),
            then=lambda server, page: {"placed": page.evaluate(PLACED_JS)},
        )
        placed = found["placed"]

        self.assertEqual(found["errors"], [])
        self.assertIs(placed["finite"], True, placed)
        for got, want in zip(placed["position"], (0, 1.6, 4)):
            self.assertAlmostEqual(got, want, places=5)
        self.assertLess(placed["near"], 0.05)
        self.assertGreater(placed["far"], 10, "the floor grid is out of reach")

    # ------------------------------------------------- a session, begun and ended
    _session_found = None

    def _session(self):
        """The session scenarios' findings (`SESSION_JS`) over a 150 m ground."""
        cls = type(self)
        if cls._session_found is None:
            cls._session_found = self._load(
                self._ground_glb(),
                then=lambda server, page: {"session": page.evaluate(SESSION_JS)},
            )
        return cls._session_found

    def _assertSameView(self, got, want):
        for key in ("position", "quaternion", "target"):
            for g, w in zip(got[key], want[key]):
                self.assertAlmostEqual(g, w, places=6, msg=key)
        for key in ("fov", "near", "far", "focal"):
            self.assertAlmostEqual(got[key], want[key], places=6, msg=key)

    #: Looks across a floor from standing height and counts the pixels of the
    #: floor band darker than the band's own median -- the floor is lit evenly,
    #: so anything well below it is the ground grid drawn over the model.
    GRID_OVER_FLOOR_JS = """
() => {
  const { renderer, scene, camera, controls } = window.__api;
  camera.position.set(0, 1.6, 3.5);
  camera.near = 0.02;
  camera.far = 100;
  camera.updateProjectionMatrix();
  if (controls) { controls.target.set(0, 0, -4); controls.update(); }
  camera.lookAt(0, 0, -4);
  camera.updateMatrixWorld();
  renderer.render(scene, camera);
  const gl = renderer.getContext();
  const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight;
  const y0 = Math.round(h * 0.05), y1 = Math.round(h * 0.40);
  const px = new Uint8Array(4 * w * (y1 - y0));
  gl.readPixels(0, y0, w, y1 - y0, gl.RGBA, gl.UNSIGNED_BYTE, px);
  const lum = [];
  for (let i = 0; i < px.length; i += 4) {
    lum.push(0.2126 * px[i] + 0.7152 * px[i + 1] + 0.0722 * px[i + 2]);
  }
  const sorted = [...lum].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)];
  return { median, dark: lum.filter((v) => v < 0.8 * median).length, total: lum.length };
}
"""

    def test_the_ground_grid_never_draws_over_the_model(self):
        """A floor modeled at y = 0 -- where a room's floor sits -- shows no grid.

        The page's ground grid lies in that same plane and drew AFTER the model
        (it is transparent), so it z-fought through every such floor: a dark
        0.5 m grid, dashed at a distance, over a production room's floor in the
        WebXR preview (2026-10-02). It is a reference for where there is no
        model, so the model always covers it."""
        glb = self._pack_glb(
            # Wider than the 20 m grid, so the band read is floor edge to edge.
            *self._parts_gltf({"floor": _floor(-20, 20, -20, 20, 0.0)}),
            "floor.glb",
        )
        found = self._load(
            glb,
            then=lambda server, page: {"grid": page.evaluate(self.GRID_OVER_FLOOR_JS)},
        )
        grid = found["grid"]
        self.assertEqual(found["console_errors"], [])
        self.assertGreater(grid["median"], 20, f"the floor did not render: {grid}")
        self.assertEqual(grid["dark"], 0, grid)

    def test_a_large_scene_does_not_clip_the_headsets_overlay(self):
        """three.js hands `camera.near` to a session as its depthNear, and the
        page sizes it to the model: 0.23 m for a 150 m ground framed whole --
        past the blink, the arrival fade and the comfort vignette, one quad at
        0.1 m, and past a controller brought near the face. A session draws
        with a headset's near plane, also after a re-frame mid-session."""
        found = self._session()
        session = found["session"]

        self.assertEqual(found["console_errors"], [])
        self.assertGreater(session["framed"]["near"], 0.2, "the fixture is too small")
        self.assertLess(session["started"]["near"], 0.1)
        self.assertLess(session["reframed"]["near"], 0.1)

    def test_the_desktop_view_comes_back_after_a_session(self):
        """three.js writes each XR frame's head pose, lens and projection into
        the page's camera and puts none of it back, so a session left the
        desktop view where the headset last was, at the headset's field of
        view. It comes back as it was -- or, re-framed mid-session, as framed,
        on the desktop's lens -- with its near plane the desktop's again."""
        session = self._session()["session"]

        self._assertSameView(session["ended"]["view"], session["orbited"])
        self._assertSameView(session["reframed"]["view"], session["framed"])

    def test_a_session_start_and_end_are_wired(self):
        """The session's own events: it begins the headset afresh (the rig at
        the origin), listens for the headset's recenter on the session's space
        and for a tracked hand's pinch (its 'select') on the session, shows the
        headset's layer -- and at the end hides it and resets, letting go of a
        pinch still held."""
        session = self._session()["session"]
        started, ended = session["started"], session["ended"]
        origin = {"x": 0, "y": 0, "z": 0, "yaw": 0}

        self.assertEqual(started["place"], origin)
        self.assertEqual(started["heard"], ["reset"])
        self.assertIs(started["recenters"], True)
        self.assertEqual(started["selects"], ["selectend", "selectstart"])
        self.assertEqual(started["pinch"], [True, False], "a pinch holds till let go")
        self.assertIs(started["layer"], True)
        self.assertIs(ended["layer"], False)
        self.assertEqual(ended["place"], origin)
        self.assertIs(ended["pinch"], False)

    # ------------------------------------------------------ dense surfaces
    def test_walking_and_aiming_over_a_dense_mesh_test_only_nearby_triangles(self):
        """Every headset frame casts at the model -- a walk once for the floor
        underfoot, an aimed arc once per segment -- and each cast tested every
        triangle of every mesh its segment's box touched: 10 ms a frame on a
        320k-triangle mesh, the whole 90 Hz budget. The surfaces are indexed
        now, so a frame tests the triangles near the segment. Counted in
        triangle tests (`Ray.intersectTriangle`), not milliseconds: the work,
        not the machine. And the answers are three.js's own raycast's."""
        found = self._load(
            self._terrain_glb(),
            then=lambda server, page: {"dense": page.evaluate(DENSE_JS)},
        )
        dense = found["dense"]
        walk, aim = dense["walk"], dense["aim"]

        self.assertEqual(found["console_errors"], [])
        self.assertLess(walk["tests"], 500, f"walking: {walk}")
        self.assertLess(aim["tests"], 3000, f"aiming: {aim}")
        self.assertGreater(walk["ground"], 0.1, "the walk stayed on the flat")
        self.assertAlmostEqual(walk["rig"]["y"], walk["ground"], places=3)
        self.assertIsNotNone(aim["target"], "the arc struck nothing")
        self.assertIs(aim["target"]["valid"], True)
        self.assertAlmostEqual(aim["target"]["point"][1], aim["ground"], places=4)

    # ------------------------------------------- the scripts, in a session
    _scripts_found = None

    def _scripts_in_session(self):
        """`turntable` and `inspect` on one page, each driven as a session
        drives it; and the page's XRFrame reader, on stand-in frames."""
        cls = type(self)
        if cls._scripts_found is None:

            def scenario(server, page):
                return {
                    "turntable": page.evaluate(TURNTABLE_JS),
                    "inspect": page.evaluate(INSPECT_XR_JS),
                    "read": page.evaluate(READ_JS),
                }

            cls._scripts_found = self._load(
                self._walkable_glb(), scripts=["turntable", "inspect"], then=scenario
            )
        return cls._scripts_found

    def test_the_turntable_holds_still_while_a_headset_presents(self):
        """At true scale a turning model is the world turning round the viewer,
        with the button that stops it out of reach behind the headset."""
        turntable = self._scripts_in_session()["turntable"]

        self.assertGreater(turntable["desktop"], 0.0, "it never turned")
        self.assertEqual(turntable["presenting"], 0.0)
        self.assertGreater(turntable["after"], 0.0, "it did not resume")

    def test_inspect_toggles_on_B_in_a_session_and_rides_a_card(self):
        """The page's chrome is not drawn in a session, so Inspect's toggle is
        a controller button and its panel a card beside the view: one toggle
        per press, however long it is held, and no card off the headset."""
        found = self._scripts_in_session()
        inspect = found["inspect"]

        self.assertEqual(found["console_errors"], [])
        self.assertEqual(inspect["before"], {"panel": False, "card": False})
        self.assertEqual(inspect["pressed"], {"panel": True, "card": True})
        self.assertEqual(inspect["held"], {"panel": True, "card": True})
        self.assertEqual(inspect["again"], {"panel": False, "card": False})
        self.assertEqual(inspect["desktop"], {"panel": False, "card": False})

    def test_the_headset_reader_takes_each_stick_from_its_own_axes(self):
        """xr-standard reports a thumbstick on axes 2-3 (0-1 is a touchpad, on
        controllers that have one); a controller with only a touchpad reports
        its stick on 0-1; an unhanded source is no hand, and fewer than two
        axes no stick. Poses come through in the session's own space."""
        read = self._scripts_in_session()["read"]
        standard = read["standard"]

        self.assertEqual(standard["left"], [0.3, -0.4])
        self.assertEqual(standard["right"], [-0.7, 0.8])
        self.assertEqual(standard["hands"], ["left", "right"])
        self.assertEqual(
            standard["head"], {"position": [0.1, 1.6, 0.2], "orientation": [0, 0, 0, 1]}
        )
        self.assertEqual(standard["aim"]["position"], [0.3, 1.2, -0.2])
        self.assertEqual(read["touchpad"]["left"], [0.25, -0.5])
        self.assertIsNone(read["touchpad"]["right"])
        self.assertIsNone(read["touchpad"]["aim"])
        self.assertEqual(read["unhanded"]["hands"], ["right"])
        self.assertIsNone(read["unhanded"]["left"])
        self.assertIsNone(read["unhanded"]["right"], "one axis is no stick")
        self.assertEqual(read["unhanded"]["aim"]["position"], [0.3, 1.2, -0.2])


if __name__ == "__main__":
    # A direct run loads no conftest: sandbox the temp root and the browser.
    from pythontk.core_utils.test_sandbox import TestSandbox

    TestSandbox.activate()
    unittest.main()
