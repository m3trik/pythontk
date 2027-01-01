// Reading the deliverable's blocks: each record the glTF holds, under its
// key, in the schema this page reads -- both from records.js, generated
// from pythontk's declarations -- and the nodes its entries point at
// (nodesOf). Pure -- no three.js, no page -- so a feature imports it without
// the stage, which builds the renderer as it loads.

import { CARRIER, GLB_MEDIA, RECORDS, RELEASED_LIGHTING, RETIRED_BLOCK_KEYS } from './records.js';

// The records the carrier node holds: a handoff there is no record of the file.
const KEYS = new Set(RECORDS.map((block) => block.key));

// The keys of ours a GLB written before its records rode the carrier node
// states in its root `extras`: each record's, a block retired before them,
// and the note (rootIssues).
const ROOT_KEYS = new Set([...KEYS, ...RETIRED_BLOCK_KEYS, RELEASED_LIGHTING.key]);

// The nodes at the root of *json*'s hierarchy (pythontk
// SceneRecords.glb_root_level): its scenes' roots (every node no node
// parents, for a file stating no scene), a converter's root standing for its
// children.
function rootLevel(json) {
  const nodes = Array.isArray(json.nodes) ? json.nodes : [];
  let roots = (Array.isArray(json.scenes) ? json.scenes : []).flatMap((scene) =>
    (Array.isArray(scene?.nodes) ? scene.nodes : []).filter(Number.isInteger),
  );
  if (!roots.length) {
    const children = new Set(nodes.flatMap((node) => (Array.isArray(node?.children) ? node.children : [])));
    roots = nodes.map((_, index) => index).filter((index) => !children.has(index));
  }
  return roots.flatMap((index) =>
    nodes[index]?.name === CARRIER.converterRoot
      ? (nodes[index].children || []).filter(Number.isInteger)
      : [index],
  );
}

// *value* as a node holds a record -- its JSON text -- parsed; anything
// else as it is.
function parsed(value) {
  if (typeof value !== 'string') return value;
  try {
    return JSON.parse(value);
  } catch {
    return value;
  }
}

const HELD = new WeakMap();

// A carrier's name, its namespace aside (pythontk SceneStoreBase.is_carrier):
// CARRIER.name alone or with the number an import adds.
const CARRIER_NAME = new RegExp(`^${CARRIER.name}(?:${CARRIER.number})?$`);

// The records the glTF *json* holds, as every reader reads them (pythontk
// SceneRecords.glb_held over the file's carriers, by
// SceneStoreBase.reader_values' precedence): each from the scene's carrier
// node (CARRIER, at the root of the hierarchy), its JSON text parsed, else
// from a module's carrier, the first in node order. A file written before the
// node held them states them in its root `extras`, which no branch reads: the
// load refuses it (rootIssues). Read once per document.
export function recordsOf(json) {
  if (!json || typeof json !== 'object') return {};
  if (HELD.has(json)) return HELD.get(json);
  const held = {};
  const level = new Set(rootLevel(json));
  const own = {};
  const modules = {};
  (Array.isArray(json.nodes) ? json.nodes : []).forEach((node, index) => {
    const name = String(node?.name ?? '').split('|').pop();
    if (!node?.extras || typeof node.extras !== 'object' || !CARRIER_NAME.test(name.split(':').pop())) return;
    const into = level.has(index) && name === CARRIER.name ? own : modules;
    for (const [key, value] of Object.entries(node.extras)) {
      if (KEYS.has(key) && !(key in into)) into[key] = parsed(value);
    }
  });
  Object.assign(held, own);
  for (const [key, value] of Object.entries(modules)) if (!(key in held)) held[key] = value;
  HELD.set(json, held);
  return held;
}

const CARRIED = new WeakMap();

// The node each node of *json* is under, and those that carry each id
// (CARRIER.id), by index: read once per document.
function carriedBy(json) {
  if (CARRIED.has(json)) return CARRIED.get(json);
  const above = new Map();
  const held = new Map();
  (Array.isArray(json.nodes) ? json.nodes : []).forEach((node, index) => {
    // glTF allows a node one parent: the first listed wins.
    for (const child of node?.children || []) if (!above.has(child)) above.set(child, index);
    const id = node?.extras?.[CARRIER.id];
    if (id && typeof id === 'string') held.set(id, [...(held.get(id) || []), index]);
  });
  const found = { above, held };
  CARRIED.set(json, found);
  return found;
}

/**
 * The nodes of the glTF *json* the id *id* of a record's entry is, by index:
 * each that carries it (an instance's places, a copy made since), none for
 * an id no node carries. pythontk's `RecordIds.find`, which the live suite
 * holds this to; no name is ever searched for.
 *
 * @param {any} json The parsed glTF document.
 * @param {any} id
 * @param {number | null} [beside] The entry's own node, for what it points at
 *   beside that one: of several the nearest, whose line up the tree meets
 *   that node's the lowest; none where that leaves several.
 * @returns {number[]}
 */
export function nodesOf(json, id, beside = null) {
  const { above, held } = carriedBy(json);
  const found = held.get(id) || [];
  if (beside === null || found.length < 2) return found;
  const line = (index) => {
    const steps = new Set();  // nearest first; a cycle ends it
    for (let at = index; at !== undefined && !steps.has(at); at = above.get(at)) steps.add(at);
    return steps;
  };
  const own = [...line(beside)];
  const far = found.map((index) => {
    const steps = line(index);
    const met = own.findIndex((at) => steps.has(at));
    return met < 0 ? own.length : met;
  });
  const near = found.filter((_index, i) => far[i] === Math.min(...far));
  return near.length === 1 ? near : [];
}

// A clip name as a record joins it to the file's take: matched ignoring case,
// as the guide says of the `audio` record's cues and the render effects'
// curves, a shot's clip being unique so.
export const clipKey = (clip) => String(clip ?? '').toLowerCase();

// A name as a media join compares it (GlbMedia.fold): its file name, no
// folder, lower-cased.
const fold = (name) => String(name ?? '').replace(/\\/g, '/').split('/').pop().toLowerCase();

// The file a record names, as a GLB carries it (records.js GLB_MEDIA): the
// bufferView whose glTF name is the file's name, joined by `fold` on both
// sides, and what its extras state of its bytes -- `{view, mimeType, scale}`
// (`scale` as the view states it, null where it states none: a finite
// positive number on an 8-bit web encoding of an HDR map, which `goodScale`
// holds it to) -- or null when the file rides no view, or several: a tie,
// which `tie.tie` says.
export function mediaOf(json, name, tie = {}) {
  const wanted = fold(name);
  const views = json?.bufferViews;
  tie.tie = false;
  if (!wanted || !Array.isArray(views)) return null;
  const found = [];
  views.forEach((entry, index) => {
    if (typeof entry?.[GLB_MEDIA.name] === 'string' && fold(entry[GLB_MEDIA.name]) === wanted) found.push(index);
  });
  tie.tie = found.length > 1;
  if (found.length !== 1) return null;
  const view = found[0];
  const extras = views[view].extras || {};
  return {
    view,
    mimeType: extras[GLB_MEDIA.mimeType] ?? null,
    scale: extras[GLB_MEDIA.scale] ?? null,
  };
}

// Whether *scale*, what a view states of its picture's range (mediaOf), is
// one a reader reads: none (the view holds the named file itself), or a
// finite positive number (records.js GLB_MEDIA).
export function goodScale(scale) {
  return scale === null || (typeof scale === 'number' && Number.isFinite(scale) && scale > 0);
}

// *block*'s object in *extras* (recordsOf: the records a file holds), or
// null when the file carries none or carries another schema: a file written before the current one is
// re-exported, never read through a branch for its shape. *block* is a
// records.js entry (`{key, version}`). A block is an entry of recordsOf, and
// every one a GLB carries is its record as it stands (pythontk
// `SceneRecords.glb_block`, the same word): what this returns is the record.
export function readBlock(extras, block) {
  const value = extras?.[block.key];
  return value && typeof value === 'object' && value.version === block.version ? value : null;
}

// The load issue for a file *block*'s record names and the delivery does not
// carry: pythontk SceneRecords.unfound's sentence, its cure included.
export function unfound(block, name) {
  return {
    level: 'error',
    text: `the delivery's ${block.key} record names ${name}, which the delivery does not carry: export the delivery again`,
  };
}

// The load issue for the *names* *block*'s record gives what no node of the
// file carries the id of (nodesOf): pythontk SceneRecords.unmet's sentence.
export function unmet(block, names) {
  return {
    level: 'warning',
    text: `the delivery's ${block.key} record names ${names.join(', ')}, which no object of the delivery carries the id of: export it again with the Scene Exporter`,
  };
}

// The load issues for *blocks* *extras* (recordsOf) carries in another schema:
// readBlock passes over each, and an asset that renders as though it carried
// nothing says why, once per block, rather than leaving it to be misread as a
// bad bake -- a warning, as the format's one version rule says. A past
// version's cure names the release that writes the one read, where the record
// declares it (`since`, pythontk SceneRecords.accepted's sentence); a newer
// one asks for this page updated.
export function staleBlocks(extras, blocks) {
  return blocks
    .filter((block) => {
      const value = extras?.[block.key];
      return value && typeof value === 'object' && value.version !== block.version;
    })
    .map((block) => {
      const found = extras[block.key].version;
      const newer = Number.isInteger(found) && found > block.version;
      const cure = newer
        ? 'update this page to read it'
        : `export the delivery again${block.since ? ` with ${block.since} or later` : ''}`;
      return {
        level: 'warning',
        text: `'${block.key}' v${found} is not the v${block.version} this page reads -- ${cure}`,
      };
    });
}

// The load issue for a GLB *json* that states blocks of ours in its root
// `extras` (ROOT_KEYS: a record, a block retired before them, the note --
// each an object stating its integer `version`): a file written before its
// records rode the carrier node, a past version no branch reads (recordsOf),
// so the asset renders as a file carrying none and says why once -- a
// warning, as the format's one version rule says, its cure naming the release
// that writes the current shape (CARRIER.since). A key of another tool's is no
// concern of this page's, one of our words holding anything else among them.
export function rootIssues(json) {
  const extras = json?.extras;
  const ours = (key) => ROOT_KEYS.has(key) && Number.isInteger(parsed(extras[key])?.version);
  const found = extras && typeof extras === 'object' ? Object.keys(extras).filter(ours) : [];
  if (!found.length) return [];
  const keys = found.map((key) => `'${key}'`).join(', ');
  return [{
    level: 'warning',
    text: `the file states ${keys} in its root extras, where a GLB written before its records rode the ${CARRIER.name} node holds them -- export the delivery again with ${CARRIER.since} or later`,
  }];
}
