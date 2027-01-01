# !/usr/bin/python
# coding=utf-8
"""A GLB's account of itself, and the ``data_export`` channels it is read from.

A GLB states itself as every deliverable does: a note at its head
(``asset.extras.handoff``), built by ``HandoffRecord`` (the contract's one
declaration) from the FBX's own note and named against the records the file
carries. The ``data_export``
channels are the scene records a DCC publishes as FBX user properties, which
the conversion reads and then drops (:meth:`strip_fbx_records`).
:meth:`verify_glb` checks a delivered GLB against what it says of itself.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import contextlib
import contextvars
import copy
import json
import logging
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

# Eager: the channel keys below are the registry's and the handoff's own, and
# the node stamps a record restates are the bake's and the rig plan's, all
# read at class definition.
from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_records import (
    RecordSpec,
    Scope,
    SceneRecords,
)
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, GlbTarget

logger = logging.getLogger(__name__)

#: The refusals said in the conversion this context runs
#: (:meth:`_Sidecar.said_once`), or ``None`` outside one: a context's own, so
#: two conversions on two threads never silence each other.
_SAID: "contextvars.ContextVar[Optional[Set[str]]]" = contextvars.ContextVar(
    "mesh_convert_said", default=None
)


class _Sidecar:
    """A GLB's handoff block and the ``data_export`` channels it is read from.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    #: Separates the converter's own ``asset.generator`` claim from ours in the
    #: stamped string (:meth:`_stamp_asset_generator`), and is what makes a
    #: prior stamp findable so a re-apply refreshes it instead of stacking.
    #: Distinctive on purpose -- a bare word would risk splitting a converter
    #: string that happened to contain it.
    _GENERATOR_SEP = " via "

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    def _handoff_of(
        self, given: Optional[Mapping[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """*given* as a GLB note: a note as it is, an envelope from a host
        that predates the note as the note its source makes; ``None`` for
        nothing."""
        if not isinstance(given, Mapping):
            return None
        if given.get("version") == HandoffRecord.VERSION and "instructions" in given:
            return copy.deepcopy(dict(given))
        nested = given.get("handoff")
        if (
            isinstance(nested, Mapping)
            and nested.get("version") == HandoffRecord.VERSION
        ):
            return copy.deepcopy(dict(nested))
        return HandoffRecord.block("glb", None, given.get("source"))

    def _source_note(self, gltf: dict, src: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The GLB note its source's own note implies: read off the converted
        file's carrier in the version and shape it declares
        (:meth:`glb_record`), where the export's commit writes it, else -- a
        file finished before it was converted -- off the head of *src*
        (``FbxMedia.note``, ``UsdDelivery.note``). Its source and ``left_out``
        kept, and each record the file holds named by key alone, its size not
        known yet:
        :meth:`_finish_glb_handoff` states the GLB's, and names among what
        was left out each this file holds in no form. ``None`` for a file
        with no note -- a raw export claims no approved scene -- or one of
        another version or shape, which is said."""
        note = self.glb_record(gltf, SceneRecords.HANDOFF)
        reader = self._mc._media.reader(src) if note is None and src else None
        if reader is not None:
            try:
                found = reader.note(src)
            except (OSError, ValueError):  # no head this reader can read
                found = None
            if found is not None:
                note, refusal = SceneRecords.accepted(SceneRecords.HANDOFF, found)
                self._say(refusal)
        if not isinstance(note, Mapping):
            return None
        block = HandoffRecord.block(
            "glb",
            None,
            GlbEdit.extras_of(note).get("source"),
            note.get("left_out") or (),
        )
        block["records"] = {key: None for key in note.get("records") or {}}
        return block

    def strip_fbx_records(self, gltf: dict) -> int:
        def ours(key: str, carrier: bool) -> bool:
            return (
                key in self.RESTATED_PROPERTIES
                or key in self._mc.HOST_PROPERTIES
                or (carrier and key in self._RECORD_KEYS)
            )

        changed: Set[int] = set()
        for index, node in enumerate(gltf.get("nodes") or []):
            extras = node.get("extras")
            if not isinstance(extras, dict):
                continue
            if SceneStoreBase.is_carrier(node.get("name"), Scope.PRIVATE):
                del node["extras"]
                changed.add(index)
                continue
            carrier = SceneStoreBase.is_carrier(node.get("name"))
            # A native glTF export's records and markers sit at the top.
            drop = [key for key in extras if ours(key, carrier)]
            for key in drop:
                del extras[key]
                changed.add(index)
            nested = extras.get("fromFBX")
            if isinstance(nested, dict):
                props = nested.get("userProperties")
                kept = (
                    {k: v for k, v in props.items() if not ours(k, carrier)}
                    if isinstance(props, dict)
                    else {}
                )
                # Only the artist's attributes: FBX2glTF's flags beside them
                # are its own notes.
                if kept:
                    if nested != {"userProperties": kept}:
                        extras["fromFBX"] = {"userProperties": kept}
                        changed.add(index)
                else:
                    del extras["fromFBX"]
                    changed.add(index)
            if not extras:
                del node["extras"]
        notes = 0
        # A native glTF export states a scene's own properties on the scene: the
        # host's private carrier, and the records an older file kept at the top.
        for scene in gltf.get("scenes") or []:
            extras = scene.get("extras")
            private = [
                key
                for key in (extras if isinstance(extras, dict) else ())
                if key in self._PRIVATE_KEYS or SceneStoreBase.is_carrier(key, Scope.PRIVATE)
            ]
            for key in private:
                del extras[key]
            if private and not extras:
                del scene["extras"]
            notes += bool(private)
        for kind, key in (("materials", "fromFBX"),):
            for item in gltf.get(kind) or []:
                extras = item.get("extras") if isinstance(item, dict) else None
                if isinstance(extras, dict) and key in extras:
                    del extras[key]
                    if not extras:
                        del item["extras"]
                    notes += 1
        # The scene's own carrier stays while the session holds records: the
        # file holds them there (GlbEdit.write: SceneRecords.glb_dump).
        home = SceneRecords.glb_carrier(gltf) if SceneRecords.glb_held(gltf) else None
        bare = self._bare_carriers(gltf, keep=home)
        if bare:
            self._mc._remove_glb_nodes(gltf, bare)
        return len(changed | bare) + notes

    @staticmethod
    def _bare_carriers(gltf: Dict[str, Any], keep: Optional[int] = None) -> Set[int]:
        """The carrier nodes with nothing of the scene's on or under them,
        *keep* aside: a carrier under a carrier is content of neither."""
        bare: Set[int] = set()
        while True:
            more = {
                index
                for index, node in enumerate(gltf.get("nodes") or [])
                if index not in bare
                and index != keep
                and any(SceneStoreBase.is_carrier(node.get("name"), scope) for scope in Scope)
                and not any(k in node for k in ("mesh", "camera", "skin"))
                and "KHR_lights_punctual" not in (node.get("extensions") or {})
                and not set(node.get("children") or ()) - bare
            }
            if not more:
                return bare
            bare |= more

    #: Every channel a carrier can hold, read from the declarations: what a
    #: native glTF export's top-level node extras name on a carrier
    #: (:meth:`strip_fbx_records`).
    _RECORD_KEYS = frozenset(spec.key for spec in SceneRecords.deliverable())
    #: Every record that stays in its scene, whatever file is written of it.
    _PRIVATE_KEYS = frozenset(spec.key for spec in SceneRecords.private())
    #: The user properties a host writes on every node of its own accord,
    #: never an artist's: Maya's current UV set, 3ds Max's object handle.
    #: Every other user property is content (:meth:`strip_fbx_records`).
    HOST_PROPERTIES = frozenset({"currentUVSet", "MaxHandle"})
    #: The stamps a record states whole (``HandoffRecord.restated_properties``),
    #: which a delivery leaves out: the GLB
    #: (:meth:`strip_fbx_records`) as the FBX
    #: (``MeshConvert.finish_fbx_deliverable``). A host's other attributes
    #: stay: its own import reads them back.
    RESTATED_PROPERTIES = HandoffRecord.restated_properties()

    def finish_glb(
        self,
        glb: GlbTarget,
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
        records: Optional[Mapping[str, str]] = None,
        marks: Iterable[str] = (),
    ) -> bool:
        with self._mc.open_glb(glb) as edit:
            changed = self._drop_marks(edit.gltf, frozenset(marks))
            if records is not None:
                self._state_glb_records(edit.gltf, records)
                edit.dirty = True
            changed = self._mc._lift_scene_blocks(edit.gltf) or changed
            changed = bool(self._carry_glb_records(edit.gltf)) or changed
            # The audio record's digests name only the sounds the file carries
            # (a native export's carrier states the FBX's).
            self._mc._media.restate_sounds(edit)
            changed = edit.dirty or changed
            note = self._source_note(edit.gltf)
            if note:
                self._mc._write_glb_handoff(edit, note)
                changed = True
            changed = self._mc._finish_glb_handoff(edit, rendering) or changed
            stripped = bool(self._mc.strip_fbx_records(edit.gltf))
            if stripped:
                self._mc._compact_bin(edit)  # what a bare carrier's samplers read
            changed = stripped or changed
            if changed:
                edit.dirty = True
            return changed

    @staticmethod
    def _drop_marks(gltf: dict, marks: FrozenSet[str]) -> bool:
        """Take the properties *marks* out of the extras of everything *gltf* lists; whether
        any was there."""
        lights = (gltf.get("extensions") or {}).get("KHR_lights_punctual") or {}
        found = False
        for listed in (*gltf.values(), *lights.values()) if marks else ():
            for item in listed if isinstance(listed, list) else ():
                extras = item.get("extras") if isinstance(item, dict) else None
                held = marks.intersection(extras) if isinstance(extras, dict) else ()
                for key in held:
                    del extras[key]
                if held and not extras:
                    del item["extras"]
                found = found or bool(held)
        return found

    @staticmethod
    def _state_glb_records(gltf: dict, records: Mapping[str, str]) -> None:
        """Make *records* (``{key: text}``) what *gltf* states, on the scene's
        carrier node (made where none stands): every record a carrier or the
        root holds is taken out first, a module's too, and the stamp of the ids
        they pointed by (:meth:`_point_glb_records` draws this file's).
        ``FbxMedia.state_records``, for a GLB."""
        ours = {*SceneRecords.carried_keys(), RecordIds.KEY}
        nodes = [n for n in gltf.get("nodes") or [] if SceneStoreBase.is_carrier(n.get("name"))]
        for holder in (gltf, *nodes):
            extras = holder.get("extras")
            if isinstance(extras, dict):
                for key in ours.intersection(extras):
                    del extras[key]
                if not extras:
                    del holder["extras"]
        if records:
            node = gltf["nodes"][SceneRecords.glb_carrier(gltf, create=True)]
            node["extras"] = {**GlbEdit.extras_of(node), **records}

    def _lift_scene_blocks(self, gltf: dict) -> bool:
        """Move each block of ours from the first scene's extras to the
        root's, as an object: one place and one encoding, whichever exporter
        wrote the file. A scene property that is no block of ours -- not an
        object stating its version -- stays where it is."""
        scenes = gltf.get("scenes") or []
        first = scenes[0] if scenes and isinstance(scenes[0], dict) else {}
        held = first.get("extras")
        if not isinstance(held, dict):
            return False
        moved = False
        for spec in SceneRecords.glb_records():
            block = held.get(spec.key)
            if block is None:
                continue
            if isinstance(block, str):
                try:
                    block = json.loads(block)
                except ValueError:
                    continue
            if not (isinstance(block, dict) and isinstance(block.get("version"), int)):
                continue
            root = gltf.get("extras")
            if not isinstance(root, dict):
                root = gltf["extras"] = {}
            root[spec.key] = block
            del held[spec.key]
            moved = True
        if moved and not held:
            del first["extras"]
        return moved

    def embed_glb_handoff(self, edit: "GlbEdit", handoff: Mapping[str, Any]) -> None:
        self._mc._write_glb_handoff(edit, handoff)
        self._mc._finish_glb_handoff(edit)

    def _write_glb_handoff(self, edit: "GlbEdit", handoff: Mapping[str, Any]) -> None:
        """Write *handoff* as the open GLB's note (``HandoffRecord.
        put_glb_note``: ``asset.extras.handoff``) and stamp this pipeline in
        ``asset.generator``, the records it names left to the step that
        knows them (:meth:`_finish_glb_handoff`): what a build still adding
        records writes first."""
        HandoffRecord.put_glb_note(edit.gltf, handoff)
        self._stamp_asset_generator(edit, GlbEdit.extras_of(handoff).get("source"))
        edit.dirty = True

    def _finish_fbx_handoff(self, fbx: str) -> bool:
        """State the FBX's note again from the records it carries now, at
        the head of the file (``FbxMedia.set_note``) -- the twin of
        :meth:`_finish_glb_handoff`, the last pass of
        :meth:`finish_fbx_deliverable`.

        The commit writes the note on the scene's carrier, from the records
        the scene published, where the GLB build reads it; a pass after the
        write can change a record (the highlight copies add the probe's
        ``highlights``), and the row that record calls for with it
        (:meth:`RecordSpec.assembly_for`). Restated from the file's records
        as a reader applies them -- the ``rendering`` record gated by them
        again, the export's choices (:meth:`HandoffRecord.overrides`) kept --
        its ``extras.source`` and ``left_out`` kept.

        Returns:
            Whether the file changed; ``False`` for a file holding no note.
        """
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        stated = FbxMedia.note(fbx)
        if not isinstance(stated, Mapping):
            return False
        held = FbxMedia.records(fbx)
        moved = held.pop(HandoffRecord.KEY, None) is not None
        spec = SceneRecords.RENDERING
        lighting = held.get(spec.key)
        others = {key: value for key, value in held.items() if key != spec.key}
        changed = False
        if isinstance(lighting, Mapping) and others:
            restated = HandoffRecord.rendering_record(
                HandoffRecord.overrides(lighting) or None, others
            )
            if restated != lighting:
                FbxMedia.set_record(fbx, spec.key, restated)
                held[spec.key] = restated
                changed = True
        note = HandoffRecord.block(
            "fbx",
            held,
            GlbEdit.extras_of(stated).get("source"),
            stated.get("left_out") or (),
        )
        if note == stated and not moved:
            return changed
        where = FbxMedia.set_note(fbx, note)
        return changed or note != stated or where == "header"

    def drop_records(self, path: str) -> List[str]:
        """An FBX's carriers and their files out of it (``FbxMedia.
        drop_records``); a GLB's: each record and carrier node, and each file
        a record names (``SceneRecords.GLB_MEDIA``)."""
        if path.lower().endswith(".fbx"):
            from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

            return FbxMedia.drop_records(path)
        with self._mc.open_glb(path) as edit:
            gltf = edit.gltf
            nodes = gltf.get("nodes") or []
            carriers = {i for i, node in enumerate(nodes) if SceneStoreBase.is_carrier(node.get("name"))}
            held = SceneRecords.glb_held(gltf)
            keys = {spec.key for spec in SceneRecords.deliverable()}
            dropped = set(held) | {key for i in carriers for key in GlbEdit.extras_of(nodes[i]) if key in keys}
            if not (dropped or carriers):
                return []
            media = SceneRecords.GLB_MEDIA
            for view in gltf.get("bufferViews") or []:
                if media.name in view and media.mime_type in GlbEdit.extras_of(view):
                    del view[media.name]  # held by that name alone: compact_bin takes it
            for holder in (gltf, *(nodes[i] for i in carriers)):
                extras = GlbEdit.extras_of(holder)
                for key in dropped & set(extras):
                    del extras[key]
                if not extras:
                    holder.pop("extras", None)
            self._drop_data_export_channel(gltf, RecordIds.KEY, ("nodes", "meshes"))  # which only they point by
            self._mc._remove_glb_nodes(gltf, self._bare_carriers(gltf))
            dropped.discard(HandoffRecord.KEY)
            note = HandoffRecord.glb_note(gltf)
            if note is not None:
                HandoffRecord.put_glb_note(gltf, HandoffRecord.plain("glb", note, dropped))
            GlbEdit.compact_bin(edit)
            edit.dirty = True
        return sorted(dropped)

    #: Why a record the source's note names is not in the GLB built from it,
    #: as the GLB's note says it (``left_out``).
    NOT_CARRIED = "not carried by this conversion"

    def _point_glb_records(self, edit: "GlbEdit") -> bool:
        """Point the records the open GLB holds at its nodes by the ids each
        carries (:class:`RecordIds`), an entry of its ``extras``, whatever id it
        held as a user property of its source gone; under the stamp the file
        states (``SceneRecords.glb_load``), one of its own where it states none.
        Idempotent.

        Returns:
            Whether it changed the file.
        """
        gltf, key = edit.gltf, RecordIds.KEY
        nodes, root = gltf.get("nodes") or [], GlbEdit.extras_of(gltf)
        records = {s.key: root[s.key] for s in SceneRecords.glb_records() if s.key in root}
        held = [GlbEdit.user_property(node, key) for node in nodes]
        stated = self._mc._media.record_ids(gltf).state(records, root.get(key))
        now = {**stated.records, **({key: stated.stamp} if stated.stamp else {})}
        changed = [stated.ids.get(index) for index in range(len(nodes))] != held
        changed = changed or any(key in GlbEdit.extras_of(mesh) for mesh in gltf.get("meshes") or [])
        changed = changed or any(root.get(name) != value for name, value in now.items())
        for node in self._drop_data_export_channel(gltf, key, ("nodes", "meshes")):
            if not node["extras"]:
                del node["extras"]
        for index, id in stated.ids.items():
            extras = nodes[index].setdefault("extras", {})
            if isinstance(extras, dict):  # a list or a text is a person's own, and holds no property
                extras[key] = id
        if now:
            gltf["extras"].update(now)
        elif key in root:
            del gltf["extras"][key]
            changed = True
        if changed:  # said once for a file, however often it is finished
            stated.say(logger, edit.path)
        return changed

    def _finish_glb_handoff(
        self,
        edit: "GlbEdit",
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> bool:
        """State the open GLB's ``rendering`` record and its note from the
        records the file holds now, each pointing at its nodes by id
        (:meth:`_point_glb_records`).

        The ``rendering`` record: the export's choices, read back off the
        lighting the file was approved under (:meth:`HandoffRecord.overrides`
        of :meth:`HandoffRecord.glb_rendering`: its record, else a released
        file's note's), with this build's *rendering* laid over them, as the
        file's records use the recipe; none for a file holding neither that
        lighting nor another record it carries as it stands (a record it
        states natively, its materials, lights nothing here alone): a file
        holding records states the lighting its content uses, as the FBX
        export states it (``ExportSnapshot``), which is how a host's own GLB
        of a lightmapped scene gets the rules its lightmaps need. None, too,
        for a file that claims no approved scene -- no note, no lighting of
        its own -- unless the build hands in its *rendering*: an engine reader
        applies each section a file states, so a GLB of another producer's
        file was lit where its source is not, by a record nothing named
        (measured 2026-12-09 on a sample FBX with no note). The note
        (``HandoffRecord.glb_note``), where the file holds one: restated in
        the current version (:meth:`HandoffRecord.block`), its source kept --
        its rows and each record's size, and among what was left out each
        record its source held (named by key alone, :meth:`_source_note`) that
        this file holds in no form (:attr:`NOT_CARRIED`). A pass that adds a record
        after the note is written calls this again, so the note never names
        one the file lacks, nor omits one it has. A file written before the
        carrier node held the records (:attr:`GlbEdit.records_to_node`) whose
        note is restated holds them on the node from then on, where the
        restated note's addresses name them. Idempotent.

        Returns:
            Whether it changed the file.
        """
        gltf = edit.gltf
        changed = self._point_glb_records(edit)
        spec = SceneRecords.RENDERING
        extras = gltf.get("extras") if isinstance(gltf.get("extras"), dict) else {}
        held = {
            each.key: extras[each.key]
            for each in SceneRecords.glb_records()
            if each.key in extras and each is not spec
        }
        stated = extras.get(spec.key)
        approved = HandoffRecord.glb_rendering(gltf)
        # A file with no note claims no approved scene, so no lighting it was
        # approved under: its conversion adds none, unless the build states one.
        claimed = HandoffRecord.glb_note(gltf) is not None or bool(rendering)
        lighting = None
        if approved is not None or (held and claimed):
            overrides = HandoffRecord.overrides(approved)
            for section, fields in (rendering or {}).items():
                overrides.setdefault(section, {}).update(fields)
            lighting = HandoffRecord.rendering_record(overrides or None, held)
        if lighting is not None and lighting != stated:
            SceneRecords.put_glb_block(gltf, spec, lighting)
            changed = True
        elif lighting is None and spec.key in extras:
            del extras[spec.key]
            if not extras:
                del gltf["extras"]
            changed = True
        if lighting is not None:
            held[spec.key] = gltf["extras"][spec.key]
        note = HandoffRecord.glb_note(gltf)
        if isinstance(note, dict):
            left_out = list(note.get("left_out") or ())
            for key, size in (note.get("records") or {}).items():
                try:
                    verbatim = SceneRecords.resolve(key).glb_verbatim
                except KeyError:  # a record this reader does not declare
                    continue
                line = f"{key}: {self.NOT_CARRIED}"
                if size is None and verbatim and key not in held and line not in left_out:
                    left_out.append(line)
            restated = HandoffRecord.block(
                "glb", held, GlbEdit.extras_of(note).get("source"), left_out
            )
            if restated != note or note is not GlbEdit.extras_of(gltf.get("asset")).get(
                HandoffRecord.KEY
            ):
                HandoffRecord.put_glb_note(gltf, restated)
                changed = True
            if not edit.records_to_node:  # a released file: the note names the node
                edit.records_to_node = changed = True
        if changed:
            edit.dirty = True
        return changed

    def _warn_destructive_orms(
        self, edit: "GlbEdit", described: Iterable[str] = ()
    ) -> List[str]:
        """Warn of the materials the open GLB renders metallic everywhere --
        the converter's own ORM packing, measured to arrive solid white -- and
        return their names.

        Only the DESTRUCTIVE finding is raised at export time: the rest of
        :meth:`suspect_orm_materials`' report is coverage information, read by
        :meth:`verify_glb` -- an export-time warning an artist cannot act on is
        how the actionable ones stop being read.

        Parameters:
            edit: The open session.
            described: Material names whose metal/roughness packing this
                pipeline wrote from authored maps -- exempt.
        """
        suspect = self._mc.suspect_orm_materials(edit, described=described)
        harmful = sorted(
            name
            for name, found in suspect.items()
            if found["finding"] == self._mc.ORM_FINDING_METALLIC_FULL
        )
        if harmful:
            logger.warning(
                "Metallic=1 everywhere on %s material(s) the file does not "
                "state: %s. glTF reads metallic from the ORM's blue channel, "
                "so these render with no diffuse response (black under a "
                "lightmap) -- export through a Scene Exporter, whose FBX "
                "states every material, or re-export their source maps as "
                "RGB.",
                len(harmful),
                ", ".join(harmful),
                extra={"preset": "highlight"},
            )
        return harmful

    def _stamp_asset_generator(
        self, edit: "GlbEdit", source: Optional[Mapping[str, Any]] = None
    ) -> str:
        """Name this pipeline in the glTF's own ``asset.generator``; return it.

        The one provenance field glTF itself defines, and every viewer and
        inspector already displays -- so it reaches a recipient who opens the
        file in a tool that is not ours and reads nothing else we write. The
        converter's own string is kept and ours appended: FBX2glTF really did
        produce the geometry, and replacing that claim would lose the fact that
        matters most when a mesh arrives wrong.

        Deliberately coarse -- the authoring app + version the handoff's
        *source* names, and this package's version. No host, no user, no
        paths: a generator string travels to whoever gets the file.

        Idempotent: re-stamping an already-stamped GLB refreshes the stamp
        rather than appending a second one.
        """
        parts = []
        source = source or {}
        # Joined from what is actually present: an f-string over a missing
        # version interpolates the literal "None" into the MIDDLE of the string,
        # where .strip() cannot reach it ("maya None + pythontk 0.9.24"), and a
        # version naming no application used to be dropped outright.
        named = " ".join(
            str(v) for v in (source.get("application"), source.get("version")) if v
        )
        if named:
            parts.append(named)
        try:  # Deferred: the root package imports this module.
            from pythontk import __version__ as ptk_version

            parts.append(f"pythontk {ptk_version}")
        except ImportError:  # pragma: no cover - a broken install, not a case
            pass
        ours = " + ".join(parts)
        asset = edit.gltf.setdefault("asset", {})
        # Drop a stamp from an earlier run before appending this one, so the
        # string stays "<converter> via <ours>" however many passes touch it.
        prior = (asset.get("generator") or "").split(self._GENERATOR_SEP)[0].strip()
        # A file whose ONLY generator claim is a previous stamp of ours has no
        # separator to split on, so the whole string would come back as "prior"
        # and the next pass would append ours to itself. Our stamp always names
        # this package, which is what makes it recognizable across versions.
        if "pythontk " in prior:
            prior = ""
        asset["generator"] = f"{prior}{self._GENERATOR_SEP}{ours}" if prior else ours
        edit.dirty = True
        return asset["generator"]

    def read_glb_handoff(self, glb: GlbTarget) -> Optional[Dict[str, Any]]:
        with self._mc.open_glb(glb) as edit:
            return HandoffRecord.glb_note(edit.gltf)

    @staticmethod
    def _requirement_note(required: Sequence[str]) -> str:
        """:meth:`verify_glb`'s note naming a file's ``extensionsRequired``.

        One definition, because :class:`ExportVerifier` recognizes it by value:
        its extension gate states a declared requirement, so its envelope gate
        must not restate the same fact as a warning.
        """
        return (
            "requires a reader supporting "
            + ", ".join(required)
            + " -- a viewer without it must refuse this file"
        )

    def verify_glb(
        self, glb: GlbTarget, *, described: Optional[Iterable[str]] = None
    ) -> Dict[str, Any]:
        report: Dict[str, Any] = {"ok": True, "problems": [], "notes": []}

        def fail(message: str) -> None:
            report["ok"] = False
            report["problems"].append(message)

        with self._mc.open_glb(glb) as edit:
            report["generator"] = (edit.gltf.get("asset") or {}).get("generator")
            report["lightmap"] = bool(
                SceneRecords.glb_block(edit.gltf, SceneRecords.LIGHTMAPS)
            )
            # What a reader must SUPPORT to open this at all. `extensionsRequired`
            # is not advice: the spec says a reader that does not implement one
            # of these must refuse the file. A web-delivery GLB requires
            # `EXT_texture_webp` (nothing core-readable survives that pass) and
            # a pure-delivery KTX2 one requires `KHR_texture_basisu`, so the
            # deliverable most likely to reach a third party is exactly the one
            # with a hard prerequisite. Reported rather than failed: the
            # requirement is correct, it just has to be readable without
            # parsing the JSON chunk by hand.
            required = sorted(edit.gltf.get("extensionsRequired") or [])
            report["extensions"] = {
                "required": required,
                "used": sorted(edit.gltf.get("extensionsUsed") or []),
            }
            if required:
                report["notes"].append(self._mc._requirement_note(required))
            # The spec's own subset rule, and a real failure rather than a note:
            # a file demanding a capability it never declares is invalid glTF
            # and stock validators reject it outright.
            undeclared = sorted(set(required) - set(report["extensions"]["used"]))
            if undeclared:
                fail(
                    f"extensionsRequired names {', '.join(undeclared)}, which "
                    "extensionsUsed does not declare -- invalid glTF"
                )
            # Reported before the handoff gate below: an asset can carry clips
            # and no handoff (another producer's file), and "how many clips,
            # how many of them shots" is what a recipient asks first of an
            # animated deliverable.
            animation = SceneRecords.glb_block(edit.gltf, SceneRecords.SHOTS)
            if isinstance(animation, dict):
                clips = [a.get("name") for a in edit.gltf.get("animations") or []]
                shots = {s.get("clip") for s in animation.get("shots") or []}
                report["animation"] = {
                    "clips": len(clips),
                    "shots": len(shots),
                    # The shots that play the clip of their name: every one, in
                    # a file whose takes reached the conversion.
                    "declared": len(shots & set(clips)),
                }
            elif edit.gltf.get("animations"):
                # Not a failure -- the block is only written by our own
                # conversion -- but a note, because a consumer that went
                # looking for shot names here found none.
                report["notes"].append(
                    f"{len(edit.gltf['animations'])} animation(s) with no "
                    f"{SceneRecords.glb_address(SceneRecords.SHOTS.key)}: clip identity is names only"
                )

            hollow = [
                str(a.get("name") or f"animations[{i}]")
                for i, a in enumerate(edit.gltf.get("animations") or [])
                if not (a.get("channels") and a.get("samplers"))
            ]
            if hollow:
                # glTF requires BOTH arrays to carry at least one entry, so this
                # is not a quality note -- the file fails validation. Measured
                # on a production deliverable: a take split emits a named
                # AnimStack for a shot whose content is entirely visibility,
                # and the converter writes it out with neither channel nor
                # sampler. A strict reader is entitled to reject the whole file.
                fail(
                    f"{len(hollow)} animation(s) carry no channels or samplers "
                    f"({', '.join(hollow)}) -- glTF requires at least one of "
                    "each, so this file does not validate"
                )

            # Every ORM is decoded: a channel layout no reader can vouch for is
            # only worth saying when it is destructive -- metallic everywhere,
            # which renders black under a lightmap.
            suspect = {
                material: found
                for material, found in self._mc.suspect_orm_materials(
                    edit, described=described
                ).items()
                if found["finding"] == self._mc.ORM_FINDING_METALLIC_FULL
            }
            if suspect:
                report["orm"] = suspect
                fail(
                    "metallic=1 everywhere on: "
                    + ", ".join(sorted(suspect))
                    + " (no diffuse response; black under a lightmap)"
                )

            handoff = HandoffRecord.glb_note(edit.gltf)
            # Each record where the file holds it: lifted into the root, or
            # -- text no reader reads -- left on the node (glb_held); one the
            # note names that this reader does not declare, by name (sought).
            held = SceneRecords.glb_held(edit.gltf, HandoffRecord.sought(handoff))
            if not isinstance(handoff, dict):
                report["handoff"] = None
                fail(f"no asset.extras.{HandoffRecord.KEY}: nothing here declares itself")
                report["notes"].extend(HandoffRecord.report(None, held))
                return report

            version = handoff.get("version")
            report["handoff"] = {
                "version": version,
                "source": GlbEdit.extras_of(handoff).get("source"),
            }
            # The note and every block of ours: in the version read and the
            # shape declared -- a reader would otherwise skip what another
            # schema says and report a clean bill on a file it only partly
            # understood. The note is said where it sits: at the head, or at
            # the root of a file written before it moved there.
            head = GlbEdit.extras_of(edit.gltf.get("asset") or {})
            where = "asset.extras" if HandoffRecord.KEY in head else "extras"
            refused = SceneRecords.problems(SceneRecords.HANDOFF, handoff)
            for problem in refused:
                fail(f"{where}.{problem}")
            # What the note names and the file lacks: a reader reports it.
            if not refused:
                for problem in HandoffRecord.report(handoff, held):
                    fail(problem)
            for spec in SceneRecords.glb_records():
                if spec.key in held:
                    for problem in SceneRecords.problems(spec, held[spec.key]):
                        fail(SceneRecords.glb_address(problem))
            # The files the record names, as the media transport carries them
            # (SceneRecords.GLB_MEDIA): a reader decodes each by what its view
            # states, so a view stating something else is unreadable.
            for part in (self._mc._lightmaps, self._mc._shadow_rigs):
                problems, notes = part.media_findings(edit.gltf)
                for problem in problems:
                    fail(problem)
                report["notes"].extend(notes)
            # What a reader of the rigs cannot pose (an ambiguous joint, a
            # rig not wholly in the file, a part not grabbable): notes, as
            # the build said them -- the file is readable, those rigs inert.
            where = SceneRecords.glb_address(SceneRecords.ARTICULATION.key)
            report["notes"].extend(
                f"{where}: {text}"
                for _level, text in self._mc._articulation.findings(edit.gltf)
            )
        return report

    #: The fields a record states about the FBX container itself, by record
    #: key, which its GLB copy leaves out (:meth:`_carry_glb_records`): the
    #: ``audio`` record's ``media`` digests the sound files the FBX embeds
    #: (``AudioRecord.media``), which the GLB holds only once its sounds
    #: pass puts them in (``MeshConvert.embed_glb_sounds``), stating it again
    #: from the bytes carried: until then a copy naming them would vouch for
    #: bytes the file does not carry.
    GLB_CONTAINER_FIELDS = {SceneRecords.AUDIO.key: ("media",)}

    def _carry_glb_records(self, gltf: dict, skip: Iterable[str] = ()) -> List[str]:
        """Copy each record a GLB carries as it stands
        (:attr:`RecordSpec.glb_verbatim`) from the FBX's carrier into the root
        ``extras``, under its key -- one layout, two containers -- unless a
        pass has already put it there (:meth:`apply_glb_animations` carries
        ``animation`` with its takes renamed), less the fields that describe
        the FBX container (:attr:`GLB_CONTAINER_FIELDS`). Read in the version
        and shape it declares (:meth:`glb_record`: another is refused,
        said -- once in a conversion, where a pass that applies the record
        has said it already, :meth:`said_once`), so the GLB never states what
        the FBX's record did not. One holding a number JSON cannot carry
        (``1e400`` reads as Infinity) is refused alone, said, and the rest
        are carried.
        Before :meth:`strip_fbx_records` takes the carrier away. A key in
        *skip* is not carried (a build told to leave its files out names none
        of them).

        Returns:
            The keys carried, in declaration order; the caller marks its edit
            session dirty when this is non-empty.
        """
        extras = gltf.get("extras")
        carried: List[str] = []
        skip = set(skip)
        for spec in SceneRecords.glb_records():
            if not spec.glb_verbatim or spec.key in skip:
                continue
            if isinstance(extras, dict) and spec.key in extras:
                continue
            record = self.glb_record(gltf, spec)
            if not isinstance(record, dict):
                continue
            carried_record = {
                field: value
                for field, value in copy.deepcopy(record).items()
                if field not in self.GLB_CONTAINER_FIELDS.get(spec.key, ())
            }
            try:
                SceneRecords.put_glb_block(gltf, spec, carried_record)
            except ValueError as why:  # a number JSON cannot carry: this record alone
                self._say(f"{why} It is not carried.")
                continue
            extras = gltf.get("extras")
            carried.append(spec.key)
        return carried

    @staticmethod
    @contextlib.contextmanager
    def said_once() -> Iterator[None]:
        """Within it -- one conversion -- each refusal a record read says
        (:meth:`glb_record`) is said once, however
        many passes read that record: the ``animation`` record is read by the
        prune, the manifest and the record carry, ``render_effects`` by the
        gate, the fades and the carry. Outside one, every read says its own.
        Nested, the outer scope holds."""
        if _SAID.get() is not None:
            yield
            return
        token = _SAID.set(set())
        try:
            yield
        finally:
            _SAID.reset(token)

    @staticmethod
    def _say(refusal: Optional[str], say: Union[bool, Callable[[str], Any]] = True) -> None:
        """Say *refusal* where *say* points (:meth:`glb_record`'s *say*): a
        callable is handed it; ``True`` warns it through this module's logger,
        unless :meth:`said_once` has heard it already."""
        if not refusal or not say:
            return
        if callable(say):
            say(refusal)
            return
        said = _SAID.get()
        if said is not None:
            if refusal in said:
                return
            said.add(refusal)
        logger.warning(refusal)

    def _carrier_accepted(
        self, gltf: dict, spec: RecordSpec, reader: str = "pythontk", shape: bool = True
    ) -> Tuple[Optional[Any], Optional[str]]:
        """``SceneRecords.accepted`` of *spec*'s channel on *gltf*'s carrier,
        as the converter wrote it (:meth:`_channel`)."""
        found = self._channel(gltf, spec.key)
        return SceneRecords.accepted(
            spec, found[1] if found else None, reader=reader, shape=shape
        )

    def glb_record(
        self,
        gltf: dict,
        item: Union[RecordSpec, str],
        *,
        say: Union[bool, Callable[[str], Any]] = True,
        reader: str = "pythontk",
        shape: bool = True,
        carrier: bool = True,
    ) -> Optional[Dict[str, Any]]:
        spec = SceneRecords.resolve(item)
        refusal = None
        extras = gltf.get("extras") if isinstance(gltf, Mapping) else None
        if spec.glb_verbatim and isinstance(extras, Mapping):
            # The record itself rides the root, never its text (as glb_block
            # reads it): text there is no block.
            block = extras.get(spec.key)
            if block is not None and not isinstance(block, (str, bytes)):
                record, refusal = SceneRecords.accepted(
                    spec, block, reader=reader, shape=shape
                )
                if record is not None:
                    return record
        # Before the carry -- or past a root copy a reader refuses -- the
        # carrier's; where it holds one, its refusal is the one said.
        if carrier:
            record, said = self._carrier_accepted(gltf, spec, reader, shape)
            if record is not None:
                return record
            refusal = said or refusal
        self._say(refusal, say)
        return None

    def _channel(self, gltf: dict, key: str) -> Optional[Tuple[dict, Any]]:
        """``(node, value)``: the carrier holding *gltf*'s *key* channel
        (:meth:`_data_export_carrier`) and the value as written -- its JSON
        text, as FBX2glTF transcribes a user property -- or ``None`` where no
        carrier holds one."""
        found = self._data_export_carrier(gltf, key)
        if found is None:
            return None
        node, props = found
        entry = props[key]
        # FBX2glTF wraps each property as {"type": ..., "value": ...}.
        return node, (entry.get("value") if isinstance(entry, dict) else entry)

    def data_export_channel(self, gltf: dict, key: str) -> Optional[Any]:
        found = self._channel(gltf, key)
        if found is None:
            return None
        node, raw = found
        if isinstance(raw, str) and not raw.strip():
            # A producer with nothing to publish CLEARS its channel to "" rather
            # than deleting the attribute, so an empty string is "absent", not
            # "unparsable".
            return None
        try:
            return json.loads(raw) if isinstance(raw, str) else raw
        except (TypeError, ValueError) as error:
            logger.warning("Unparsable %s on node %r: %s", key, node.get("name"), error)
            return None

    def _data_export_carrier(self, gltf: dict, key: str) -> Optional[Tuple[dict, dict]]:
        """``(node, holder)`` for the *key* channel :meth:`data_export_channel`
        reads -- the carrier node, and the dict in it that holds the channel
        -- or ``None`` when no node carries one. The one place the reader's
        precedence lives, so a writer can put a channel back where it was read.

        The scene's own carrier (``data_export``, no namespace, at the
        file's root: ``SceneRecords.glb_root_level``) wins over a module's
        (``NS:data_export``, or a ``data_export`` under a group), which an
        assembly export carries beside it in whatever order the writer put
        them; a module's is read only where the scene's carries no such
        channel, the first in file order (``SceneStoreBase.is_scene_carrier``),
        and a module's ``handoff`` never (it describes that module, not the
        file: the FBX handoff's own rule) -- ``SceneStoreBase.reader_values``,
        the one statement of it every reader of a written file calls.
        an engine's importers apply the same rule, so the two
        deliverables of one export read the same record.
        """
        rows = []
        root_level = SceneRecords.glb_root_level(gltf)
        for index, node in enumerate(gltf.get("nodes", []) or []):
            extras = GlbEdit.extras_of(node)
            # TWO on-disk shapes: FBX2glTF nests user properties under
            # extras.fromFBX.userProperties (the Maya route), a native glTF
            # export writes them as TOP-LEVEL node extras. Probing only the
            # nested shape makes the whole applier a silent no-op on a natively
            # exported deliverable -- and this is public API, pointed at
            # whatever GLB it is handed, so the shape is not knowable from the
            # call site. Nested first: a file carrying both came through the FBX
            # hop, and that copy is the one the converter transcribed.
            for props in (
                (extras.get("fromFBX") or {}).get("userProperties") or {},
                extras,
            ):
                if props.get(key) is not None:
                    name = str(node.get("name") or "").split("|")[-1]
                    rows.append((name, index in root_level, key, (node, props)))
                    break
        chosen = SceneStoreBase.reader_values(rows).get(key)
        return chosen[0] if chosen else None

    @staticmethod
    def _write_data_export(node: dict, key: str, value: Any) -> None:
        """Write *value* as *node*'s *key* channel, in the shape every producer
        publishes and the reader decodes: JSON text in the node's top-level
        extras. A nested copy goes, so the reader cannot meet a stale one
        first."""
        extras = node.setdefault("extras", {})
        props = (extras.get("fromFBX") or {}).get("userProperties")
        if isinstance(props, dict):
            props.pop(key, None)
        extras[key] = value if isinstance(value, str) else json.dumps(value)

    @staticmethod
    def _drop_data_export_channel(gltf: dict, key: str, kinds: Sequence[str] = ("nodes",)) -> List[dict]:
        """Remove the *key* channel from every node, in both on-disk shapes
        :meth:`data_export_channel` reads; the nodes that held one, in file
        order. An object's id a host copies onto its mesh too (*kinds*)."""
        held: List[dict] = []
        for node in (node for kind in kinds for node in gltf.get(kind) or []):
            extras = node.get("extras") if isinstance(node, dict) else None
            if not isinstance(extras, dict):
                continue
            found = False
            for holder in ((extras.get("fromFBX") or {}).get("userProperties"), extras):
                if isinstance(holder, dict) and key in holder:
                    del holder[key]
                    found = True
            if found:
                held.append(node)
        return held

    #: What a converted ``data_export`` carrier node is called, and what
    #: :meth:`overlay_data_export` names one it has to create: the store's.
    DATA_EXPORT_NODE = SceneStoreBase.name(Scope.DELIVERABLE)

    def overlay_data_export(self, gltf: dict, channels: Dict[str, Any]) -> List[str]:
        changed = set()
        root = gltf.get("extras")
        for key in channels or {}:
            if self._drop_data_export_channel(gltf, key):
                changed.add(key)
            # An open session holds a record in the root extras (GlbEdit.read
            # lifts it there): the overlay replaces that copy too.
            if isinstance(root, dict) and root.pop(key, None) is not None:
                changed.add(key)

        written = {k: v for k, v in (channels or {}).items() if v is not None}
        if written:
            # The scene's own carrier (the root-level ``data_export``), never a
            # module's that happened to hold a channel; made at the root when
            # the file has none (a selection export ships none).
            carrier = gltf["nodes"][SceneRecords.glb_carrier(gltf, create=True)]
            for key, value in written.items():
                self._write_data_export(carrier, key, value)
                changed.add(key)
            # The session holds each record in the root extras, where every
            # pass reads it; GlbEdit.write puts it back on the node.
            SceneRecords.glb_load(gltf)
        return sorted(changed)
