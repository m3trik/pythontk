# !/usr/bin/python
# coding=utf-8
"""Articulated rigs: carry the ``articulation`` record into the GLB.

One layout, two containers: the GLB carries the ``articulation`` record as the
FBX's carrier holds it, on its own ``data_export`` node (``RecordSpec.glb_verbatim``),
and binds nothing -- no joint or grabbed part to a node index. A reader
finds each rig's joints and grabbed parts by the ids their nodes carry (the
rule every record shares: ``RecordIds``, ``kernel/resolve.js``), and
poses every part from its parent JOINT's pose, whatever node it hangs under.
What a reader cannot pose is said, never guessed (:meth:`_Articulation.findings`):
by this build as it carries the record, by ``MeshConvert.verify_glb`` and by
the WebXR viewer as each reads it.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

# Eager: the signatures name GlbTarget; SceneRecords is the light declaration
# module every pass reads.
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.glb.edit import GlbTarget

logger = logging.getLogger(__name__)


class _Articulation:
    """Articulated rigs: the ``articulation`` record, carried.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    def apply_glb_articulation(self, glb: GlbTarget) -> Optional[Dict[str, Any]]:
        # ONE session for the read and the write: the record is read from the
        # very GLB being edited, in its current shape (another is refused,
        # said: the cure is a re-export).
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            record = self._mc.glb_record(gltf, SceneRecords.ARTICULATION)
            if not record:
                return None
            # The record as it stands, under its key (the file's data_export
            # node, GlbEdit.write): one layout, two containers.
            record = SceneRecords.put_glb_block(gltf, SceneRecords.ARTICULATION, record)
            edit.dirty = True
            for level, text in self.findings(gltf, record):
                logger.log(level, "Articulation record: %s", text)
            return record

    def findings(
        self, gltf: dict, record: Optional[Dict[str, Any]] = None
    ) -> List[Tuple[int, str]]:
        """``[(logging level, text)]``: what a reader of *gltf* cannot pose
        of its ``articulation`` record (*record*, else the one a viewer of
        it reads: the file's own), each said once, as every reader finds what the
        record points at (``RecordIds``):

        - a rig is each node its first joint is, with its other joints the ones
          beside that: one whose first joint is no node of the file, and one with a
          joint the file does not say, are unposed (a warning);
        - a part that is no node beside the joint it rides is not grabbable (a
          warning).

        A rig whose root joints hang under different nodes is posed: each
        root's chain is posed and solved in the space its own root hangs
        in, and no channel spans two roots, so nothing needs one space.
        """
        if record is None:
            # A refusal is said by the build that carries the record, and by
            # the verifier as a problem of the file; a converted carrier's
            # copy is none a viewer reads.
            record = self._mc.glb_record(
                gltf, SceneRecords.ARTICULATION, say=False, carrier=False
            )
        if not isinstance(record, dict):
            return []
        ids = self._mc._media.record_ids(gltf)
        found: List[Tuple[int, str]] = []
        unmet: List[str] = []
        for rig in record.get("rigs") or []:
            joints = [j for j in rig.get("joints") or [] if isinstance(j, dict)] if isinstance(rig, dict) else []
            name = rig.get("name") if joints else None
            roots = ids.of(joints[0], "name") if joints else []
            if joints and not roots:
                unmet.append(str(joints[0].get("name")))
            for root in roots:
                bound = [root, *(next(iter(ids.of(joint, "name", root)), None) for joint in joints[1:])]
                missing = [str(joint.get("name")) for joint, node in zip(joints, bound) if node is None]
                if missing:
                    said = f"rig {name!r}: joints not in this file ({', '.join(missing)}) -- the rig is not posed."
                    found.append((logging.WARNING, said))
                    continue
                for entry in rig.get("grab") or []:
                    part, at = (entry.get("node"), entry.get("joint")) if isinstance(entry, dict) else (None, None)
                    if not (isinstance(at, int) and 0 <= at < len(bound)):
                        why = f"rides no joint of the rig ({at!r})"
                    elif not ids.of(entry, "node", bound[at]):
                        why = f"is not in this file beside joint {joints[at].get('name')!r}"
                    else:
                        continue
                    found.append((logging.WARNING, f"rig {name!r}: grab part {part!r} {why}; it is not grabbable."))
        if unmet:
            found.append((logging.WARNING, SceneRecords.unmet(SceneRecords.ARTICULATION, unmet) + "."))
        return found
