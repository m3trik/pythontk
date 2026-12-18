#!/usr/bin/python
# coding=utf-8
"""The data a delivery and the transfer carry is pinned to a checked-in shape.

Every FBX, GLB and USD a scene exports, and every payload a bridge hands to
another app, is read by programs this package does not ship: a stock
importer, an engine's reader, another release of the other side. Their shape
is the contract with all of them, declared once here (``SceneRecords``,
``HandoffRecord``, ``HandoffManifest``) and generated into every reader's
types and the published guide (``sync_scene_records.py``). That gate keeps
the copies equal to the declaration; nothing held the declaration itself. A
hand-off's document swapped a released section for a new one at the same
version (2026-12-14: ``stepped_keys`` for ``keys``), so a reader of either
release would have dropped the other's keys without a word.

So the shape is pinned: each record's version and the digest of its schema
(prose left out), the frame, transport and media statements, the carriers'
names and addresses, the transfer document's version (its frame), and each
section it declares (``transfer:<section>``: its version, owner and words, and
the digest of what it holds, ``TransferSections``). Two checks:

- **One version names one shape.** A record, the transfer's document or one
  of its sections whose shape changed keeps no version it was accepted at:
  readers read the versions they know and refuse every other, so the
  version is how they tell.
- **A change is accepted, with the goals it serves.** Any other difference
  fails until it is accepted::

      python tests/test_data_shape.py --accept "goal 2: <why it is better>"

  The reason names one of the goals the shape exists for, from its own
  compartment's rules (:data:`RULES`): a delivery's shapes answer to the
  delivery's goals (``goal 2``), the transfer's document to the transfer's
  (``transfer goal 3``), and a change to both names one of each. It is kept
  in the baseline's ledger, so the review of the change reads why.
"""

import datetime
import hashlib
import json
import os
import re
import sys
import unittest

TESTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(TESTS))

BASELINE = os.path.join(TESTS, "data_shape.json")
#: Each compartment's goals: the transfer between apps keeps its own, apart
#: from what a delivery ships to its platform.
RULES = {
    "delivery": "pythontk/core_utils/engines/scene_export/AGENTS.md",
    "transfer": "pythontk/core_utils/handoff/AGENTS.md",
}

#: What a schema says to a person, not to a reader: left out of a digest, so
#: rewording a description moves no version.
PROSE = frozenset({"description", "title", "$comment", "examples", "x-readers", "x-usd"})
#: A reason that names what it serves, in each compartment's words: "goal 3",
#: "goals 2 and 10", "rule 6" for a delivery; "transfer goal 3" for the
#: transfer.
CITES = {
    "delivery": re.compile(r"(?<!transfer )\b(goals?|rules?)\s+\d+", re.IGNORECASE),
    "transfer": re.compile(r"\btransfer\s+(goals?|rules?)\s+\d+", re.IGNORECASE),
}
EXAMPLES = {"delivery": "goal 2: <why it is better>", "transfer": "transfer goal 3: <why it is better>"}


def compartment(name) -> str:
    """Whose rules shape *name* answers to: the transfer's document and its
    sections are the transfer's, every record, statement and carrier the
    delivery's."""
    return "transfer" if name == "transfer" or name.startswith("transfer:") else "delivery"


def _plain(node):
    """*node* without its prose, every mapping in key order."""
    if isinstance(node, dict):
        return {k: _plain(v) for k, v in sorted(node.items()) if k not in PROSE}
    if isinstance(node, list):
        return [_plain(v) for v in node]
    return node


def _digest(data) -> str:
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _refs(node, defs, seen):
    """Every ``$defs`` name *node* reaches through ``$ref``, into *seen*."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref.rsplit("/", 1)[-1]
            if name not in seen and name in defs:
                seen.add(name)
                _refs(defs[name], defs, seen)
        for value in node.values():
            _refs(value, defs, seen)
    elif isinstance(node, list):
        for value in node:
            _refs(value, defs, seen)
    return seen


def live_shape():
    """The shape the declarations state now, ``{name: entry}``."""
    import pythontk as ptk
    from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase

    schema = ptk.SceneRecords.json_schema()
    defs = schema.get("$defs", {})
    shapes = {}
    for key, entry in schema["properties"].items():
        reached = sorted(_refs(entry, defs, set()))
        body = [_plain(entry), {name: _plain(defs[name]) for name in reached}]
        shapes[f"record:{key}"] = {"version": entry.get("x-version"), "digest": _digest(body)}
    for name in ("x-frame", "x-transport", "x-media"):
        shapes[name[2:]] = {"digest": _digest(_plain(schema.get(name)))}
    # A record that crosses a hand-off without shipping in a delivery has no
    # published schema: its version and where its values sit are its shape.
    for spec in ptk.SceneRecords.all():
        if spec.portable and f"record:{spec.key}" not in shapes:
            body = [spec.scope.value, spec.envelope, spec.paths, spec.names, spec.files]
            shapes[f"record:{spec.key}"] = {"version": spec.version, "digest": _digest(body)}
    carriers = {
        "names": {scope.value: name for scope, name in SceneStoreBase.NAMES.items()},
        "formats": {fmt: [c.prefix, c.blocks] for fmt, c in ptk.HandoffRecord.CARRIERS.items()},
    }
    shapes["carriers"] = {"digest": _digest(carriers)}
    m = ptk.HandoffManifest
    frame = {"keys": [m.KEY, m.SUFFIX, m.VERSION_KEY, m.VERSIONS_KEY], "holders": sorted(m.SPEC.holders or ptk.Sidecar.HOLDERS), "oldest": m.OLDEST}
    shapes["transfer"] = {"version": m.VERSION, "digest": _digest(frame)}
    # Each section the document declares, at its own version: who owns it, the
    # oldest version a reader reads and the words its content is spelled with,
    # and, apart (``shape``), what it holds.
    held = ptk.TransferSections.json_schema()
    defs = held.get("$defs", {})
    for section in m.SPEC.declared():
        body = {"owner": section.owner, "oldest": section.oldest, "words": section.words}
        entry = {"version": section.version, "digest": _digest(body)}
        content = held["properties"].get(section.name)
        if content is not None:
            reached = sorted(_refs(content, defs, set()))
            entry["shape"] = _digest([_plain(content), {name: _plain(defs[name]) for name in reached}])
        shapes[f"transfer:{section.name}"] = entry
    return shapes


def read_baseline(path=BASELINE):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def version_breaks(baseline, live):
    """Each shape that changed at a version it was accepted at. One whose
    content is declared for the first time did not: nothing pinned it before.

    Parameters:
        baseline: The pinned document (``shapes`` and ``versions``).
        live: :func:`live_shape`'s result.

    Returns:
        One line per break, naming the shape, its version and what to do.
    """
    out = []
    for name, now in sorted(live.items()):
        version = now.get("version")
        if version is None:
            continue
        was = baseline.get("versions", {}).get(name, {}).get(str(version))
        if was is None:
            continue
        if all(now.get(facet) == pinned for facet, pinned in was.items()):
            continue
        if name == "transfer":
            move = "move HandoffManifest.VERSION and OLDEST"
        elif compartment(name) == "transfer":
            move = "move its version in HandoffManifest.SPEC"
        else:
            move = "move its RecordSpec version"
        out.append(f"  {name}: changed shape at version {version}; {move}")
    return out


def changed_names(baseline, live):
    """The names of the shapes the declarations state otherwise than the
    baseline pins."""
    pinned = baseline.get("shapes", {})
    return [name for name in sorted(set(pinned) | set(live)) if pinned.get(name) != live.get(name)]


def uncited(names, why):
    """The compartments the shapes *names* belong to whose goals *why*
    cites none of; with nothing changed, a goal of either will do."""
    need = {compartment(name) for name in names}
    if not need:
        return [] if any(cites.search(why or "") for cites in CITES.values()) else sorted(RULES)
    return [part for part in sorted(need) if not CITES[part].search(why or "")]


def differences(baseline, live):
    """Each shape the declarations state otherwise than the baseline pins."""
    pinned = baseline.get("shapes", {})
    out = []
    for name in changed_names(baseline, live):
        if name not in live:
            out.append(f"  {name}: removed")
        elif name not in pinned:
            out.append(f"  {name}: added {live[name]}")
        else:
            changed = [k for k in sorted(set(pinned[name]) | set(live[name])) if pinned[name].get(k) != live[name].get(k)]
            detail = ", ".join(f"{k} {pinned[name].get(k)!r} -> {live[name].get(k)!r}" for k in changed if k != "digest")
            out.append(f"  {name}: {detail or 'its shape changed'}")
    return out


def accept(baseline, live, why, today=None):
    """*baseline* with *live* accepted, and *why* in its ledger.

    Raises:
        ValueError: *why* names no goal of a compartment the change touches
            (:func:`uncited`), or a shape changed at a version it was
            accepted at (:func:`version_breaks`): that change is refused
            whatever its reason, until its version moves.
    """
    missing = uncited(changed_names(baseline, live), why)
    if missing:
        raise ValueError(
            "name the goal the change serves, from its own rules: "
            + "; ".join(f"'{EXAMPLES[part]}' (the goals: {RULES[part]})" for part in missing)
        )
    breaks = version_breaks(baseline, live)
    if breaks:
        raise ValueError("a shape changed at its version:\n" + "\n".join(breaks))
    changed = differences(baseline, live)
    live = json.loads(json.dumps(live))  # the baseline keeps its own copy
    versions = {name: dict(v) for name, v in baseline.get("versions", {}).items()}
    for name, now in live.items():
        if now.get("version") is not None:
            kept = {k: v for k, v in now.items() if k != "version"}
            versions.setdefault(name, {})[str(now["version"])] = kept
    ledger = list(baseline.get("accepted", []))
    if changed or not ledger:
        ledger.append(
            {
                "date": (today or datetime.date.today()).isoformat(),
                "changed": [line.strip() for line in changed],
                "why": why,
            }
        )
    return {"shapes": live, "versions": versions, "accepted": ledger}


def write_baseline(document, path=BASELINE):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(document, f, indent=2, sort_keys=True)
        f.write("\n")


def _shapes(**entries):
    return {name: dict(entry) for name, entry in entries.items()}


class TestTheGuard(unittest.TestCase):
    """What the guard refuses and lets through, on shapes made up here."""

    def setUp(self):
        self.live = _shapes(
            **{
                "record:audio": {"version": 3, "digest": "a"},
                "frame": {"digest": "f"},
                "transfer": {"version": 7, "digest": "t"},
                "transfer:keys": {"version": 1, "digest": "k"},
            }
        )
        self.baseline = accept({}, self.live, "goal 3 and transfer goal 6: pinned")

    def test_a_record_changed_at_its_version_is_refused(self):
        self.live["record:audio"]["digest"] = "b"
        self.assertEqual(len(version_breaks(self.baseline, self.live)), 1)
        with self.assertRaises(ValueError):
            accept(self.baseline, self.live, "goal 2: better")

    def test_a_record_that_moves_its_version_may_change(self):
        self.live["record:audio"] = {"version": 4, "digest": "b"}
        self.assertEqual(version_breaks(self.baseline, self.live), [])
        later = accept(self.baseline, self.live, "goal 2: better")
        self.assertEqual(later["versions"]["record:audio"], {"3": {"digest": "a"}, "4": {"digest": "b"}})

    def test_a_version_once_accepted_names_one_shape_ever(self):
        self.live["record:audio"] = {"version": 4, "digest": "b"}
        later = accept(self.baseline, self.live, "goal 2: better")
        self.live["record:audio"] = {"version": 3, "digest": "c"}
        self.assertEqual(len(version_breaks(later, self.live)), 1)

    def test_a_hand_off_may_gain_a_section_at_its_version(self):
        self.live["transfer:notes"] = {"version": 1, "digest": "n"}
        self.assertEqual(version_breaks(self.baseline, self.live), [])
        self.assertEqual(len(differences(self.baseline, self.live)), 1)

    def test_a_section_changed_at_its_version_is_refused(self):
        """Each section is a version of its own: one that changes moves its
        own, and the document's frame stays. Added: 2026-12-15"""
        self.live["transfer:keys"]["digest"] = "k2"
        breaks = version_breaks(self.baseline, self.live)
        self.assertEqual(len(breaks), 1)
        self.assertIn("transfer:keys", breaks[0])
        self.assertIn("HandoffManifest.SPEC", breaks[0])
        self.live["transfer:keys"] = {"version": 2, "digest": "k2"}
        self.assertEqual(version_breaks(self.baseline, self.live), [])

    def test_a_section_declared_for_the_first_time_keeps_its_version(self):
        """What it holds was pinned by nothing, so stating it changes nothing a
        reader knows; from then on it is held. Added: 2026-12-15"""
        self.live["transfer:keys"]["shape"] = "s"
        self.assertEqual(version_breaks(self.baseline, self.live), [])
        later = accept(self.baseline, self.live, "transfer goal 6: declared")
        for change in ({"shape": "s2"}, {"shape": None}):
            changed = json.loads(json.dumps(self.live))
            changed["transfer:keys"].update(change)
            self.assertEqual(len(version_breaks(later, changed)), 1, change)
        del self.live["transfer:keys"]["shape"]
        self.assertEqual(len(version_breaks(later, self.live)), 1)

    def test_the_documents_frame_changed_at_its_version_is_refused(self):
        self.live["transfer"]["digest"] = "t2"
        self.assertIn("HandoffManifest.VERSION", version_breaks(self.baseline, self.live)[0])

    def test_an_unversioned_statement_changes_only_when_accepted(self):
        self.live["frame"]["digest"] = "g"
        self.assertEqual(version_breaks(self.baseline, self.live), [])
        self.assertEqual(differences(self.baseline, self.live), ["  frame: its shape changed"])

    def test_a_change_is_accepted_only_with_the_goal_it_serves(self):
        self.live["frame"]["digest"] = "g"
        for why in ("", "tidier", "it is better"):
            with self.assertRaises(ValueError):
                accept(self.baseline, self.live, why)
        later = accept(self.baseline, self.live, "goals 2 and 10: the frame's own form")
        self.assertEqual(later["accepted"][-1]["changed"], ["frame: its shape changed"])
        self.assertEqual(differences(later, self.live), [])

    def test_each_compartment_answers_to_its_own_goals(self):
        """The transfer between apps keeps its own goals: a change to its
        document cites one of them, a delivery's change one of the
        delivery's, and a change to both one of each."""
        self.live["transfer:notes"] = {"version": 1, "digest": "n"}
        with self.assertRaises(ValueError):
            accept(self.baseline, self.live, "goal 3: a person's notes")
        accept(self.baseline, self.live, "transfer goal 2: a person's notes")
        self.live["frame"]["digest"] = "g"
        with self.assertRaises(ValueError):
            accept(self.baseline, self.live, "transfer goal 2: a person's notes")
        accept(self.baseline, self.live, "goal 10 and transfer goal 2: both")
        del self.live["transfer:notes"]
        with self.assertRaises(ValueError):
            accept(self.baseline, self.live, "transfer goal 1: the frame")
        accept(self.baseline, self.live, "goal 10: the frame's own form")


class TestTheShapeIsPinned(unittest.TestCase):
    """The declarations state the shape the baseline pins."""

    @classmethod
    def setUpClass(cls):
        cls.baseline = read_baseline()
        cls.live = live_shape()

    def test_no_shape_changed_at_its_version(self):
        breaks = version_breaks(self.baseline, self.live)
        self.assertEqual(
            breaks,
            [],
            "a shape changed at a version readers already read:\n"
            + "\n".join(breaks)
            + "\nA reader of that version would misread it. Move the version (the transfer "
            "document's OLDEST and OLDEST_RELEASE too, a section's oldest where readers stop "
            "reading the old shape), or put the shape back.",
        )

    def test_the_shape_is_the_accepted_one(self):
        changed = differences(self.baseline, self.live)
        self.assertEqual(
            changed,
            [],
            "the data shape a delivery or the transfer carries changed:\n"
            + "\n".join(changed)
            + "\nHold it to its own compartment's goals ("
            + ", ".join(sorted({RULES[compartment(n)] for n in changed_names(self.baseline, self.live)}))
            + "); if it serves them, accept it with python tests/test_data_shape.py --accept "
            "\"goal <n>: <why it is better>\" (the transfer's: \"transfer goal <n>: ...\") "
            "and note it in CHANGELOG.md.",
        )

    def test_the_baseline_holds_every_shape(self):
        """A baseline that failed to generate would otherwise pass forever."""
        import pythontk as ptk

        for spec in ptk.SceneRecords.deliverable():
            self.assertIn(f"record:{spec.key}", self.baseline["shapes"])
        for name in ("frame", "transport", "media", "carriers", "transfer"):
            self.assertIn(name, self.baseline["shapes"])
        for section in ptk.HandoffManifest.SPEC.declared():
            entry = self.baseline["shapes"][f"transfer:{section.name}"]
            self.assertTrue(entry.get("shape"), section.name)
        self.assertTrue(
            all(any(c.search(e["why"]) for c in CITES.values()) for e in self.baseline["accepted"])
        )


if __name__ == "__main__":
    if "--accept" in sys.argv:
        reason = sys.argv[sys.argv.index("--accept") + 1] if len(sys.argv) > sys.argv.index("--accept") + 1 else ""
        current = read_baseline() if os.path.exists(BASELINE) else {}
        try:
            document = accept(current, live_shape(), reason)
        except ValueError as error:
            sys.exit(f"not accepted: {error}")
        write_baseline(document)
        print(f"data_shape.json: {len(document['shapes'])} shapes; {document['accepted'][-1]}")
    else:
        unittest.main()
