// The delivery's sounds: each cue of its `audio` record, played off the
// transport's playhead as the engine that takes the file plays it.
//
// A cue sounds while the playhead runs inside it, from where the playhead
// stands -- so a seek, a loop or a page that joins late hears the middle of a
// sound, never its start at the wrong time -- and ends with its clip. Paused
// or scrubbed, the page is silent, as is a recording, which poses frame by
// frame.
//
// A browser plays nothing until the person has touched the page, so the audio
// clock starts with the first press -- a touch's as it lifts -- (or the
// headset's session), and whatever the playhead is inside of starts then.
//
// A View switch, offered only while the file has sounds.
//
// Not three.js's `Audio`: it starts a buffer at an offset, as `sound` does
// here, and holds nothing to a playhead that seeks, loops and pauses -- what
// this module is for -- so a bare source per cue on Web Audio's clock is the
// smaller form.

import { playhead } from './animation.js';
import { remembered } from './dom.js';
import { clipKey, mediaOf, readBlock, recordsOf, unfound } from './extras.js';
import { menuFor } from './menus.js';
import { AUDIO } from './records.js';
import { renderer } from './scene.js';

//: How far, in seconds, a playing sound may stand from the playhead before it
//: is started again where the playhead is: past a frame's jitter, short of
//: what is heard as late.
const DRIFT = 0.1;

const choice = remembered('webxrPreview.sounds');
//: The model's cues, by the clip they play in, its name as a record joins it
//: (clipKey): `{sound, time, offset, stop, buffer}`, the buffer null until
//: decoded.
let cues = new Map();
//: What plays now, cue -> `{source, began}`: `began` the audio clock's time at
//: the cue's start.
const voices = new Map();
/** @type {AudioContext | null} */
let context = null;

function wake() {
  if (!cues.size || !choice.on) return;
  context ??= new AudioContext();
  if (context.state === 'suspended') context.resume();
}

// The press that may wake it, by the HTML standard's activation-triggering
// events: a key or a mouse as it goes down, a touch or a pen as it lifts (a
// tap's landing wakes nothing).
for (const type of ['pointerdown', 'pointerup', 'touchend', 'keydown']) {
  addEventListener(type, wake, { capture: true });
}
renderer.xr.addEventListener('sessionstart', wake);

function silence(cue) {
  const voice = voices.get(cue);
  voices.delete(cue);
  voice?.source.stop();
  voice?.source.disconnect();
}

function sound(cue, into) {
  const source = context.createBufferSource();
  source.buffer = cue.buffer;
  source.connect(context.destination);
  // Past the file's own end there is nothing to start: the cue is held open,
  // silent, so it is not asked for again every frame.
  source.start(0, cue.offset + into, cue.stop - cue.time - into);
  voices.set(cue, { source, began: context.currentTime - into });
}

menuFor('View').add('toggle', {
  label: 'Sounds',
  title: "Play the file's sounds with its animation",
  group: 'animation',
  order: 30,
  value: choice.on,
  when: () => cues.size > 0,
  onChange: (on) => {
    choice.on = on;
    wake();
    updateSounds();
  },
});

// The sounds of the model now on screen, *loaded* its parts (load.js): each
// cue's bytes off its own file, decoded behind the load -- a sound not ready
// when its moment comes starts as soon as it is, in place. The record is the
// timeline's, which every write ships whole, so the parts of one scene state
// the same cues: each is kept once, by its clip, sound and times (as parts.js
// keeps a shot), off the first part that carries its file. A file the record
// names and no part carries is an issue of the load.
export function setupSounds(loaded, issues) {
  for (const cue of [...voices.keys()]) silence(cue);
  cues = new Map();
  const kept = new Set();
  const carried = new Set();
  const lacking = new Map();  // folded name -> the record's spelling
  for (const { gltf } of loaded) {
    const parser = gltf.parser;
    const record = readBlock(recordsOf(parser?.json), AUDIO);
    const decoded = new Map();
    for (const entry of record?.cues || []) {
      const name = entry.sound;
      const folded = String(name ?? '').toLowerCase();
      const key = JSON.stringify([clipKey(entry.clip), folded, entry.time, entry.offset || 0, entry.stop]);
      if (kept.has(key)) continue;
      if (!decoded.has(name)) {
        const media = mediaOf(parser.json, name);
        decoded.set(name, media && decode(parser, media.view, name));
      }
      if (!decoded.get(name)) {
        if (!lacking.has(folded)) lacking.set(folded, name);
        continue;
      }
      kept.add(key);
      carried.add(folded);
      const cue = { sound: name, time: entry.time, offset: entry.offset || 0, stop: entry.stop, buffer: null };
      decoded.get(name).then((buffer) => { cue.buffer = buffer; });
      const clip = clipKey(entry.clip);
      cues.set(clip, [...(cues.get(clip) || []), cue]);
    }
  }
  for (const [folded, name] of lacking) if (!carried.has(folded)) issues.push(unfound(AUDIO, name));
  // Touched before this model came (a push onto an open page): it may sound.
  if (navigator.userActivation?.hasBeenActive) wake();
}

// The sound in *view* of the file, decoded; null where this browser cannot. An
// offline context decodes without the clock a browser refuses an untouched
// page, off a copy: decoding takes the bytes it is given.
async function decode(parser, view, name) {
  try {
    const bytes = await parser.getDependency('bufferView', view);
    return await new OfflineAudioContext(1, 1, 48000).decodeAudioData(bytes.slice(0));
  } catch (error) {
    console.warn(`sounds: ${name} could not be decoded`, error);
    return null;
  }
}

// Once per frame, after the transport has posed the model (ui.js).
export function updateSounds() {
  if (!cues.size && !voices.size) return;
  const head = choice.on && context?.state === 'running' ? playhead() : null;
  // A file with no shots names no clip: its cues are its one take's.
  const heard = head?.running ? cues.get(clipKey(head.clip)) || cues.get('') || [] : [];
  for (const [cue, voice] of voices) {
    const into = head ? head.time - cue.time : 0;
    const there = heard.includes(cue) && head.time >= cue.time && head.time < cue.stop;
    if (!there || Math.abs(context.currentTime - voice.began - into) > DRIFT) silence(cue);
  }
  for (const cue of heard) {
    if (cue.buffer && !voices.has(cue) && head.time >= cue.time && head.time < cue.stop) sound(cue, head.time - cue.time);
  }
}

/** What the page sounds: what `viewer.sounds` is (api.js). */
export const sounds = {
  /** Whether the person has sounds on. */
  get on() { return choice.on; },
  /** What plays now, `[{sound, at}]`, `at` in seconds into the sound's file. */
  get playing() {
    return [...voices].map(([cue, voice]) => ({
      sound: cue.sound,
      at: cue.offset + context.currentTime - voice.began,
    }));
  },
};
