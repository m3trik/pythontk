// What a name names among the items of a built scene, by name alone: a material a record
// names (an indicator's), the start node a person names. A record's own objects are found
// by the ids they carry (extras.js nodesOf). Pure: no three.js, no page.

const leafOf = (name) => String(name).slice(String(name).lastIndexOf(':') + 1);

// Each name of *byName*'s namespace-stripped leaf, to the full names carrying it.
function leafIndex(byName) {
  const leaves = new Map();
  for (const full of byName.keys()) {
    const leaf = leafOf(full);
    if (!leaves.has(leaf)) leaves.set(leaf, []);
    leaves.get(leaf).push(full);
  }
  return leaves;
}

/**
 * Any *items* indexed by name for `resolveName`: by exact name (names are not
 * unique: a name holds every item of it), and each name's namespace-stripped
 * leaf to the full names carrying it.
 *
 * @template T
 * @param {Iterable<T>} items
 * @param {(item: T) => any} nameOf An item's name; an item whose name is no
 *   string is left out.
 * @returns {{byName: Map<string, T[]>, leaves: Map<string, string[]>}}
 */
export function indexNames(items, nameOf) {
  const byName = new Map();
  for (const item of items) {
    const name = nameOf(item);
    if (typeof name !== 'string') continue;
    if (!byName.has(name)) byName.set(name, []);
    byName.get(name).push(item);
  }
  return { byName, leaves: leafIndex(byName) };
}

/**
 * One name's ladder, by name alone -- pythontk's `NodeNames.resolve`: the
 * items of that exact name, else those of the one name its leaf matches; a
 * leaf several names share is `ambiguous`, never guessed.
 *
 * @template T
 * @param {{byName: Map<string, T[]>, leaves: Map<string, string[]>}} index
 * @param {any} name
 * @returns {{nodes: T[] | null, status: 'exact'|'leaf'|'ambiguous'|'absent', leaves: string[]}}
 *   *leaves* names the candidates behind a leaf match or a tie.
 */
export function resolveName({ byName, leaves }, name) {
  // A malformed name never reaches the lookup: '' indexes NAMELESS items.
  if (!name || typeof name !== 'string') return { nodes: null, status: 'absent', leaves: [] };
  if (byName.has(name)) return { nodes: byName.get(name), status: 'exact', leaves: [] };
  const named = leaves.get(leafOf(name)) || [];
  if (named.length === 1) return { nodes: byName.get(named[0]), status: 'leaf', leaves: named };
  if (named.length > 1) return { nodes: null, status: 'ambiguous', leaves: named };
  return { nodes: null, status: 'absent', leaves: [] };
}
