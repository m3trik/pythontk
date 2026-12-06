// Reading the deliverable's blocks: each record the glTF holds, under its
// key, in the schema this page reads -- both from records.js, generated
// from pythontk's declarations. Pure -- no three.js, no page -- so a
// feature imports it without the stage, which builds the renderer as it
// loads.

import { CARRIER, GLB_MEDIA, RECORDS, RETIRED_BLOCK_KEYS } from './records.js';

// The records the carrier node holds: a handoff there is no record of the file.
const KEYS = new Set(RECORDS.map((block) => block.key));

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

// The records the glTF *json* holds, as every reader reads them (pythontk
// SceneRecords.glb_held): each from the scene's carrier node (CARRIER, the
// first at the root of the hierarchy), its JSON text parsed, else from the
// root `extras`, where a file written before the node held them states it
// -- every root entry kept, a retired block's included (staleBlocks). Read
// once per document.
export function recordsOf(json) {
  if (!json || typeof json !== 'object') return {};
  if (HELD.has(json)) return HELD.get(json);
  const held = { ...(json.extras && typeof json.extras === 'object' ? json.extras : {}) };
  const nodes = Array.isArray(json.nodes) ? json.nodes : [];
  const carrier = rootLevel(json)
    .sort((a, b) => a - b)
    .map((index) => nodes[index])
    .find((node) => String(node?.name ?? '').split('|').pop() === CARRIER.name);
  for (const [key, value] of Object.entries(carrier?.extras ?? {})) {
    if (KEYS.has(key)) held[key] = parsed(value);
  }
  HELD.set(json, held);
  return held;
}

// A name as a media join compares it (GlbMedia.fold): its file name, no
// folder, lower-cased.
const fold = (name) => String(name ?? '').replace(/\\/g, '/').split('/').pop().toLowerCase();

// The file a record names, as a GLB carries it (records.js GLB_MEDIA): the
// bufferView whose glTF name is the file's name, joined by `fold` on both
// sides, and what its extras state of its bytes -- `{view, mimeType, scale}`
// (`scale` null but for an 8-bit web encoding of an HDR map) -- or null when
// the file rides no view, or several: a tie, which `tie.tie` says.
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
  const scale = extras[GLB_MEDIA.scale];
  return {
    view,
    mimeType: extras[GLB_MEDIA.mimeType] ?? null,
    scale: typeof scale === 'number' && isFinite(scale) ? scale : null,
  };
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

// The load issues for *blocks* *extras* (recordsOf) carries in another schema,
// and for each *retired* block key it still carries (a file published before
// its record was renamed): readBlock passes over each, and an asset that
// renders as though it carried nothing says why, once per block, rather than
// leaving it to be misread as a bad bake. A past version's cure names the
// release that writes the one read, where the record declares it (`since`,
// pythontk SceneRecords.accepted's sentence); a newer one asks for this page
// updated.
export function staleBlocks(extras, blocks, retired = RETIRED_BLOCK_KEYS) {
  const stale = blocks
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
        level: 'error',
        text: `'${block.key}' v${found} is not the v${block.version} this page reads -- ${cure}`,
      };
    });
  const gone = retired
    .filter((key) => extras?.[key] != null)
    .map((key) => ({ level: 'error', text: `'${key}' is a retired block -- re-export the file` }));
  return [...stale, ...gone];
}
