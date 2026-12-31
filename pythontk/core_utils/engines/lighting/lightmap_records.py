# !/usr/bin/python
# coding=utf-8
"""The scene record a lightmap bake leaves: markers, manifest, and the files they name.

:class:`LightmapRecordsBase` is everything about a baked lightmap that is not the
bake itself. The host's Lightmap Baker renders the maps; this class records them and
answers for them afterwards:

* **Markers** -- a JSON ``lightmapInfo`` string on each baked object (per instance,
  so every copy of a shared mesh carries its own atlas rect): :meth:`~LightmapRecordsBase.commit`,
  :meth:`~LightmapRecordsBase.revert`, :meth:`~LightmapRecordsBase.baked_objects`,
  :meth:`~LightmapRecordsBase.superseding` (what a re-bake leaves behind, set aside),
  and :meth:`~LightmapRecordsBase.migrate_legacy` for markers older than the
  rect-binding contract.
* **The manifest** -- the ``lightmaps`` record that rides a written file, rebuilt from
  the markers: :meth:`~LightmapRecordsBase.export_record` (the record's producer) and
  :meth:`~LightmapRecordsBase.refresh_export_metadata`.
* **The reflection probe** -- the room the bake lit, as an HDR:
  :meth:`~LightmapRecordsBase.probe`, :meth:`~LightmapRecordsBase.commit_probe`.
* **Dependencies** -- where the files the markers name are NOW, and rewriting the
  stored folders: :meth:`~LightmapRecordsBase.lightmap_dependencies`,
  :meth:`~LightmapRecordsBase.search_dirs`, :meth:`~LightmapRecordsBase.heal_lightmap_paths`,
  :meth:`~LightmapRecordsBase.relocate_lightmaps`, :meth:`~LightmapRecordsBase.repath_lightmaps`,
  :meth:`~LightmapRecordsBase.normalize_lightmap_paths`, over the generic
  :class:`~pythontk.FileDependencies` (files a record names by name plus a folder).
* **The bake baseline** -- what each map was baked against, so a re-bake redoes only
  what changed: every commit rolls the private ``SceneRecords.LIGHTMAP_BAKE_STATE``
  record forward (``BakeBaseline.advance``) from :meth:`~LightmapRecordsBase.scene_state`;
  :meth:`~LightmapRecordsBase.bake_state` reads it back.

Every method is a classmethod: the record is scene state, so a texture tool, an
exporter and the record's producer read it without building a baker. The scene is the
host's (:attr:`~LightmapRecordsBase.HOST`, a
:class:`~pythontk.core_utils.engines.lighting.lightmap_host.LightmapHost`).

:class:`LightmapRowsMixin` is the half of a texture path editor that lists the maps as
rows and hands an edit of one to the records.
"""

import contextlib
import json
import os
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    Hashable,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from pythontk.core_utils.engines.lighting.lightmap_host import (
    LightmapHost,
    PureLightmapHost,
)
from pythontk.core_utils.engines.scene_export.bake_baseline import BakeBaseline
from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext
from pythontk.core_utils.engines.scene_export.lightmap_record import LightmapRecord
from pythontk.core_utils.engines.scene_export.scene_records import Record, SceneRecords
from pythontk.core_utils.engines.scene_export.writer_record import WriterRecord
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.pending_files import PendingFiles
from pythontk.iter_utils._iter_utils import IterUtils

__all__ = ["LightmapRecordsBase", "LightmapRowsMixin"]

_Folders = Dict[Hashable, Dict[str, str]]


class _LightmapRecordsInternal:
    """The private records, the files behind them and the manifest of :class:`LightmapRecordsBase`."""

    #: The host, which each binding sets.
    HOST: ClassVar[LightmapHost] = PureLightmapHost()

    #: What to do with a lightmap UV set that is not an object's second one, as the
    #: message of a refused record says it; each binding says it in its host's words.
    UV_SET_FIX: ClassVar[str] = "Make it the second UV set, then export again."

    # ------------------------------------------------------------------
    # Markers
    # ------------------------------------------------------------------

    @classmethod
    def _data_nodes(cls):
        """The scene store the records live in."""
        return cls.HOST.store()

    @classmethod
    def _name(cls, obj: Any) -> str:
        """What the records call *obj*, as it was given once it is gone."""
        node = cls.HOST.node(obj)
        return str(obj) if node is None else cls.HOST.name(node)

    @staticmethod
    def _decoded(text: Optional[str]) -> Dict[str, Any]:
        """A marker's *text* as a dict (``{}`` if absent or not one)."""
        try:
            info = json.loads(text or "{}")
        except (ValueError, TypeError):
            info = None
        return info if isinstance(info, dict) else {}

    @classmethod
    def _marker_info(cls, obj: Any) -> Dict[str, Any]:
        """*obj*'s marker as a dict (``{}`` if absent or unparsable)."""
        _holder, text = cls.HOST.marker(obj) or (None, None)
        return cls._decoded(text)

    @classmethod
    def _holder(cls, node: Any) -> Any:
        """What holds the marker of *node*: itself, or the part of it an older release
        wrote it on, where a rewrite leaves it."""
        return (cls.HOST.marker(node) or (node,))[0]

    @classmethod
    def _write_marker(cls, node: Any, info: Mapping[str, Any]) -> None:
        """Store *info* as *node*'s marker."""
        cls.HOST.write_marker(node, json.dumps(info))

    @classmethod
    def _marker_records(
        cls, objects: Optional[Iterable[Any]] = None
    ) -> List[Tuple[Any, Dict[str, Any]]]:
        """``[(node, marker info)]`` for every marked object in scope that names a map.

        *objects* scopes to those AND what sits under them (an export set names
        roots; the lightmapped meshes sit under them); a name is every object's that
        has it, a linked one's too. ``None`` is the whole scene;
        an empty list is nothing. The one marker enumeration every reader shares --
        claims, dependencies, the manifest."""
        scope = None if objects is None else IterUtils.make_iterable(objects)
        read = ((node, cls._decoded(text)) for node, text in cls.HOST.markers(scope))
        return [(node, info) for node, info in read if info.get("map")]

    @classmethod
    def _markers(cls) -> Dict[str, Dict[str, Any]]:
        """``{object: marker info}``, the scene's (:meth:`_marker_records`) by name."""
        return {cls.HOST.name(node): info for node, info in cls._marker_records()}

    @classmethod
    def _recorded(cls, objects: Optional[Iterable[Any]] = None) -> List[str]:
        """The objects the stored ``lightmaps`` record names, of *objects* when
        given, marked or not."""
        asked = (
            cls.HOST.names()
            if objects is None
            else list(dict.fromkeys(map(cls._name, IterUtils.make_iterable(objects))))
        )
        return cls._data_nodes().described(SceneRecords.LIGHTMAPS, asked)

    # ------------------------------------------------------------------
    # Folder hints -- private, never on a marker
    # ------------------------------------------------------------------

    @staticmethod
    def _hint_key(map_name: Any) -> str:
        """A map's key in the folder record: its lower-case file name."""
        return os.path.basename(str(map_name or "")).lower()

    @classmethod
    def _folder_hints(cls) -> Dict[str, str]:
        """``{lower-case map name: stored folder}`` -- where each map was written.

        This scene's private ``SceneRecords.LIGHTMAP_DIRS`` record, not the marker: a
        marker is a property of the object and rides every file written, so a folder
        on it put build-setup data on the deliverable. A map of another scene file's
        is read from that one's own record as well (:meth:`_folder_hint`)."""
        data = SceneRecords.LIGHTMAP_DIRS.load(cls._data_nodes(), {})
        data = data if isinstance(data, dict) else {}
        return {str(k): str(v) for k, v in data.items() if v}

    @classmethod
    def _save_folder_hints(cls, hints: Mapping[str, str]) -> None:
        """Store *hints* as this scene's folder record (an empty one clears it)."""
        SceneRecords.LIGHTMAP_DIRS.save(cls._data_nodes(), dict(sorted(hints.items())))

    @classmethod
    def _folder_hint(
        cls,
        info: Mapping[str, Any],
        hints: Mapping[str, str],
        node: Any = None,
        modules: Optional[_Folders] = None,
    ) -> str:
        """The stored folder of the map *info* names.

        This scene's record first (a repath here speaks for every reader of the map),
        then the record of each scene file *node* comes from, the nearest first;
        *modules* caches them across one pass. Then a LEGACY marker's own ``dir``, read
        until :meth:`migrate_folder_hints` lifts it (off another file's, in that file)."""
        key = cls._hint_key(info.get("map"))
        folder = hints.get(key)
        if not folder and node is not None:
            modules = {} if modules is None else modules
            for module in cls.HOST.modules(node):
                if module not in modules:
                    modules[module] = cls.HOST.module_folders(module)
                folder = modules[module].get(key)
                if folder:
                    break
        return str(folder or info.get("dir") or "")

    @classmethod
    def _prune_folder_hints(cls) -> None:
        """Drop the folder entries no marker names any more (a revert), and the writer
        entries nobody's.

        A writer entry naming another scene file still on disk (:meth:`foreign_writer`)
        stays: it is what keeps this scene off a map it no longer reads (:meth:`claims`)
        -- pruned, a Save As copy's next bake took its source's map name back and wrote
        over it. One this scene wrote stays too: a file it no longer reads is still its
        own to bake over (:meth:`strangers`), where an unrecorded one is another's."""
        hints, writers = cls._folder_hints(), cls._writers()
        if not (hints or writers):
            return
        named = {cls._hint_key(i.get("map")) for _n, i in cls._marker_records()}
        probe = cls.probe()
        if probe:
            named.add(cls._hint_key(probe["map"]))
        kept = {k: v for k, v in hints.items() if k in named}
        if kept != hints:
            cls._save_folder_hints(kept)
        kept = {
            k: v
            for k, v in writers.items()
            if k in named
            or cls.foreign_writer(k, writers)
            or cls._data_nodes().written_here(v)
        }
        if kept != writers:
            cls._save_writers(kept)

    @classmethod
    def _portable_dir(cls, path: str) -> str:
        """The folder of *path* in the spelling the folder record STORES: relative to
        the scene's own project wherever a relative spelling reaches -- a ``../`` chain
        to a shared library beside it included -- absolute on another drive. So a
        teammate's copy of the project resolves it; a Save As into another project
        re-spells it."""
        folder = os.path.dirname(os.path.abspath(path))
        return cls.HOST.portable(folder, cls._data_nodes().project_root())

    @classmethod
    def _resolved_dir(cls, folder: str, basename: str) -> str:
        """*folder* (a stored spelling) as an absolute folder on THIS machine, ``""``
        when nothing is recorded."""
        return cls.HOST.resolved(folder, basename)

    @classmethod
    def _spelled_dir(cls, folder: str, name: str, relative: bool) -> str:
        """*folder*, which holds *name*, as a repath stores it: portable or absolute."""
        if relative:
            return cls._portable_dir(os.path.join(folder, name))
        return FileUtils.format_path(os.path.abspath(folder))

    # ------------------------------------------------------------------
    # Writers -- which scene file wrote each map
    # ------------------------------------------------------------------

    @classmethod
    def _writers(cls) -> Dict[str, str]:
        """``{lower-case map name: stored scene file}`` -- who wrote each map.

        The ``SceneRecords.LIGHTMAP_WRITERS`` record, stamped by :meth:`commit`. ``""``
        is a map committed while the scene was unsaved -- its own while it still is; the
        first save stamps it with the file written. A map with no entry was committed
        before the record existed, or its folder was lifted off a legacy marker
        (:meth:`migrate_folder_hints`) -- another scene's, for all this one can tell."""
        return WriterRecord(cls._data_nodes(), SceneRecords.LIGHTMAP_WRITERS).writers

    @classmethod
    def _save_writers(cls, writers: Mapping[str, str]) -> None:
        """Store *writers* as the writer record (an empty one clears it)."""
        SceneRecords.LIGHTMAP_WRITERS.save(cls._data_nodes(), dict(sorted(writers.items())))

    # ------------------------------------------------------------------
    # The bake baseline
    # ------------------------------------------------------------------

    @classmethod
    def _missing_maps(cls) -> List[str]:
        """The marked objects whose map is on disk nowhere (:meth:`_reads`)."""
        return [name for name, _map, path in cls._reads() if not path]

    @classmethod
    def _advance_bake_state(
        cls,
        baked: Dict[str, Dict[str, Any]],
        lighting: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Roll the bake baseline forward over *baked* (``BakeBaseline.advance``).

        *baked*: ``{object: {"map", "cell", "extent", "size", "packing"}}`` -- what
        :meth:`commit` just recorded. Logged, never raised: the markers are committed by
        now, and a baseline that cannot be written costs only the next re-bake's
        precision. Returns whether it was written."""
        try:
            spec = SceneRecords.LIGHTMAP_BAKE_STATE
            store = cls._data_nodes()
            record = BakeBaseline.advance(
                spec.load(store, None),
                cls.scene_state(),
                baked=baked,
                lighting=lighting,
            )
            spec.save(store, record)
        except Exception as error:
            cls.logger.warning(
                "Lightmap bake baseline not recorded (%s): the Manage page will "
                "list this bake's objects as untracked, their changes unseen.",
                error,
            )
            return False
        return True

    @classmethod
    def _keep_bake_state(cls, before: Dict[str, Any], objects: List[str]) -> None:
        """Give *objects* back how they were baked, across a commit that only re-packed
        them (the baker's ``combine``; the rule is ``BakeBaseline.keep_baked``).
        *before*: :meth:`bake_state`, read before that commit. Logged, never raised."""
        try:
            spec = SceneRecords.LIGHTMAP_BAKE_STATE
            store = cls._data_nodes()
            spec.save(store, BakeBaseline.keep_baked(spec.load(store, None), before, objects))
        except Exception as error:
            cls.logger.warning("Lightmap bake baseline not kept (%s).", error)

    @classmethod
    def _inherit_bake_state(cls, pairs: Mapping[str, Tuple[str, bool]]) -> None:
        """Give each carried target its source's bake (:meth:`transfer_lightmaps`).

        *pairs*: ``{target: (source, rebound)}``. A target's map was baked when, and
        under the lighting, its source's was; a REBOUND one also reads the very cell its
        source owns, so it takes the cell with it -- a resampled one has a map of its
        own. Logged, never raised."""
        try:
            spec = SceneRecords.LIGHTMAP_BAKE_STATE
            store = cls._data_nodes()
            record = BakeBaseline.decode(spec.load(store, None))
            entries = record["objects"]
            for target, (source, rebound) in pairs.items():
                if target not in entries or source not in entries:
                    continue
                inherited = ["baked_at", "lighting"]
                if rebound:
                    inherited += ["cell", "extent", "size", "packing"]
                else:
                    entries[target].update(
                        cell=None, extent=None, size=None, packing="per_object"
                    )
                entries[target].update({k: entries[source][k] for k in inherited})
            spec.save(store, BakeBaseline.encode(record))
        except Exception as error:
            cls.logger.warning("Lightmap bake baseline not carried over (%s).", error)

    # ------------------------------------------------------------------
    # The probe's file
    # ------------------------------------------------------------------

    @classmethod
    def _own_probe_file(
        cls,
        probe: Mapping[str, Any],
        hints: Mapping[str, str],
        writers: Mapping[str, str],
    ) -> Optional[str]:
        """*probe*'s file, when it is this scene's to set aside once superseded.

        Written by this scene (``SceneStoreBase.written_here``: never a Save As copy's
        source, which still reads it), recorded in its folder record, on disk, and
        inside its project (:meth:`project_root`) -- the rules :meth:`superseding` holds
        a map to. ``None`` otherwise."""
        name = os.path.basename(str(probe["map"]))
        key = cls._hint_key(name)
        folder = hints.get(key)
        root = cls.project_root()
        if not (folder and root and cls._data_nodes().written_here(writers.get(key))):
            return None
        path = os.path.join(cls._resolved_dir(folder, name), name)
        if os.path.isfile(path) and FileUtils.is_under(os.path.abspath(path), root):
            return path
        return None

    @classmethod
    def _probe_ref(cls) -> Optional[Tuple[str, str, str]]:
        """The probe as a file reference for :meth:`_resolve`: no owner (it is the
        scene's, no object's), its file name and its recorded folder."""
        probe = cls.probe()
        if not probe:
            return None
        name = os.path.basename(str(probe["map"]))
        return ("", name, cls._folder_hints().get(cls._hint_key(name), ""))

    # ------------------------------------------------------------------
    # Pending -- maps written since the last save wait in the session
    # ------------------------------------------------------------------

    @classmethod
    def _pending(cls) -> PendingFiles:
        """The session's ledger of files written for the open scene
        (:class:`~pythontk.PendingFiles`), with :meth:`_commit_pending` as this class's
        save hook on it, and the host told to run it."""
        pending = PendingFiles.session()
        pending.on_save("lightmaps", cls._commit_pending)
        cls._data_nodes().ensure_path_rebase()
        return pending

    @classmethod
    def _stage(cls, path: str) -> str:
        """Where a write of the map *path* goes until the scene is saved: its name, in
        the session folder for its folder (``PendingFiles.stage``).

        A bake that wrote over a map the saved scene reads and was then not saved left
        that scene reading texels laid out for markers it never got: an unsaved Combine
        wrote one atlas over a production room's two, and the next session opened with a
        map missing and three objects lit from the wrong cells (2026-10-23). Written here
        instead, the map is what :meth:`commit` records -- its folder record names the
        session folder, so every reader (:meth:`_reads`, :meth:`lightmap_dependencies`,
        an export) finds the new file -- and the save moves it home under the name it was
        given (:meth:`_commit_pending`). A path already in the session is its own."""
        return cls._pending().stage(path)

    @staticmethod
    def _home(path: str) -> str:
        """Where a session file -- or folder -- goes at the save (its home); any other
        path is its own. What a decision about folders reads: a map's place is its home,
        wherever its bytes wait."""
        return PendingFiles.session().home(path)

    @classmethod
    def _commit_pending(cls, target: str, fork: bool) -> None:
        """The save's half of :meth:`_stage` (``PendingFiles.on_save``), just before the
        scene is written to *target*.

        Each map the scene reads from the session -- a marker's, the probe's -- goes
        home, and its folder record names its home folder again, spelled from the
        project the save's re-spelling, which ran first, left every other record in; one
        it no longer reads from there (an undone bake) is dropped. Then the maps a write
        superseded (:meth:`superseding`) and nothing reads now are set aside.

        A *fork* -- a save that makes another file of the scene -- leaves every home file
        as the file it came from reads it: a map whose home name is taken on disk is
        moved under the next free one, its readers here re-stamped
        (:meth:`fork_lightmap`), every map moved is the new file's, and nothing is set
        aside (``LightmapHost.keep_retiring``)."""
        store = cls._data_nodes()
        pending = PendingFiles.session()
        reads = [p for _o, _n, p in cls._reads() if p]
        probe = cls._probe_ref()
        if probe and probe[2]:
            reads.append(os.path.join(cls._resolved_dir(probe[2], probe[1]), probe[1]))
        taken: set = set()

        def rename(home: str) -> str:
            if not fork or not os.path.exists(home):
                return home
            folder = os.path.dirname(home)
            stem, ext = os.path.splitext(os.path.basename(home))
            return FileUtils.unique_path(folder, stem, ext, taken, claims=os.listdir(folder))

        moved = pending.commit(reads, rename)
        base = cls.HOST.saved_project(target)
        # The scene file's own stamp, spelled from ITS project: ``base`` keeps the old
        # one when *target* is in none.
        stamp = store.writer_stamp_of(target) if fork else None
        # The forks first: each re-keys the records the loop below then reads once.
        for staged, home in moved.items():
            if os.path.basename(staged) != os.path.basename(home):
                cls.fork_lightmap(os.path.basename(staged), os.path.basename(home))
        if moved:
            hints, writers = cls._folder_hints(), cls._writers()
            for home in moved.values():
                key = cls._hint_key(os.path.basename(home))
                hints[key] = cls.HOST.portable(os.path.dirname(os.path.abspath(home)), base)
                if stamp is not None:
                    writers[key] = stamp
            cls._save_folder_hints(hints)
            if stamp is not None:
                cls._save_writers(writers)
            cls.logger.info(
                "Saved with the scene: %s",
                ", ".join(sorted({os.path.basename(h) for h in moved.values()})),
            )
        retiring = pending.take_retiring()
        if fork:
            cls.HOST.keep_retiring(retiring)
        elif retiring:
            retired = FileDependencies.remove_superseded(retiring, cls._reads())
            if retired:
                cls.logger.info(
                    "Set aside %d superseded lightmap(s) nothing reads any more -- "
                    "in the Recycle Bin, or a temp folder kept 30 days: %s",
                    len(retired),
                    ", ".join(os.path.basename(p) for p in retired),
                )

    # ------------------------------------------------------------------
    # What each object reads
    # ------------------------------------------------------------------

    @classmethod
    def _written_reads(cls, objects: Iterable[Any]) -> List[str]:
        """The map files *objects* read now that are this scene's to set aside once
        superseded (:meth:`superseding`)."""
        if not objects:
            return []
        hints, writers = cls._folder_hints(), cls._writers()
        elsewhere = cls._read_from_elsewhere(cls._marker_records())
        own: Dict[Optional[str], bool] = {}
        paths: List[str] = []
        for _node, info in cls._marker_records(list(objects)):
            name = os.path.basename(str(info.get("map") or ""))
            key = cls._hint_key(name)
            writer = writers.get(key)
            if writer not in own:
                own[writer] = cls._data_nodes().written_here(writer)
            if key not in hints or not own[writer] or key in elsewhere:
                continue
            path = os.path.join(cls._resolved_dir(hints[key], name), name)
            if os.path.isfile(path):
                paths.append(path)
        return paths

    @classmethod
    def _read_from_elsewhere(cls, markers: Sequence[Tuple[Any, Dict[str, Any]]]) -> Set[str]:
        """The maps an object of another scene file reads, of *markers*
        (:meth:`_marker_records`), all asked for at once and by node: it may share its
        name with one of this scene's own."""
        brought = cls.HOST.referenced([node for node, _info in markers])
        return {cls._hint_key(info["map"]) for node, info in markers if node in brought}

    @classmethod
    def _reads(cls) -> List[Tuple[str, str, Optional[str]]]:
        """``(object, map name, path)`` per marker: the file each reads NOW.

        Per marker, not per map name -- one name read from two folders is two files: the
        marker's own recorded folder (this scene's record, another file's, a legacy
        marker's) when the map is there, else where the texture search folders find it
        (:meth:`_resolve`, without the walk), else ``None``."""
        hints = cls._folder_hints()
        modules: _Folders = {}
        found = {d["name"].lower(): d["path"] for d in cls._resolve(walk=False)}
        reads: List[Tuple[str, str, Optional[str]]] = []
        for node, info in cls._marker_records():
            name = os.path.basename(str(info.get("map") or ""))
            folder = cls._folder_hint(info, hints, node, modules)
            path = os.path.join(cls._resolved_dir(folder, name), name) if folder else ""
            if not os.path.isfile(path):
                path = found.get(name.lower())
            reads.append((cls.HOST.name(node), name, path))
        return reads

    @classmethod
    def _resolve(
        cls,
        objects: Optional[Iterable[Any]] = None,
        search_dirs: Optional[List[str]] = None,
        walk: bool = True,
        maps: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """The markers' maps through :meth:`FileDependencies.resolve`, the host's way.

        *maps* narrows the read to those file names (any case), the probe's included --
        a scope by FILE, where *objects* scopes by reader."""
        hints = cls._folder_hints()
        modules: _Folders = {}
        refs = [
            (
                cls.HOST.name(node),
                str(info.get("map") or ""),
                cls._folder_hint(info, hints, node, modules),
            )
            for node, info in cls._marker_records(objects)
        ]
        # The probe is the scene's, no object's: a whole-scene read lists it, and so
        # does any read holding a baked object -- the manifest carries the probe beside
        # every set of entries, so what ships it must find it.
        probe = cls._probe_ref() if objects is None or refs else None
        if probe:
            refs.append(probe)
        if maps is not None:
            named = {os.path.basename(str(m)).lower() for m in maps}
            refs = [ref for ref in refs if ref[1].lower() in named]
        if not refs:
            return []
        deps = FileDependencies.resolve(
            refs,
            search_dirs=cls.HOST.texture_dirs() if search_dirs is None else search_dirs,
            walk_root=cls.HOST.walk_root() if walk else "",
            find_files=cls.HOST.find_files,
            resolve_hint=cls._resolved_dir,
        )
        for dep in deps:
            dep["owners"] = [o for o in dep["owners"] if o]
        return deps

    @staticmethod
    def _as_lightmap(dep: Mapping[str, Any]) -> Dict[str, Any]:
        """A :class:`~pythontk.FileDependencies` record in the lightmap spelling
        (``map`` / ``objects``) the texture tools read."""
        return {
            "map": dep["name"],
            "dir": dep["dir"],
            "objects": dep["owners"],
            "path": dep["path"],
            "found_by": dep["found_by"],
            "note": dep["note"],
            "candidates": list(dep.get("candidates") or []),
        }

    # ------------------------------------------------------------------
    # Legacy markers
    # ------------------------------------------------------------------

    @classmethod
    def _is_remap(cls, rect: Optional[Sequence[float]]) -> bool:
        """Whether a legacy marker's *rect* says its UVs were squeezed."""
        return bool(rect) and [float(v) for v in rect] != list(cls.IDENTITY_SCALE_OFFSET)

    @classmethod
    def _transform_lightmap_uvs(
        cls, node: Any, uv_set: str, rect: Sequence[float], invert: bool = False
    ) -> None:
        """Affine-transform *node*'s *uv_set* by a ``[sx, sy, ox, oy]`` rect.

        The LEGACY primitive: current packs never edit UVs (the rect is an engine
        binding), so its callers are the ``uvRect`` restores -- :meth:`migrate_legacy`
        and :meth:`revert`. Forward (default) maps the unit square into the rect
        (``uv' = uv * s + o``); ``invert=True`` applies the exact inverse, restoring the
        original layout.

        Raises:
            RuntimeError: *node* has no *uv_set*."""
        cls.HOST.scale_uvs(node, uv_set, rect, invert)

    @classmethod
    def _restore_lightmap_uvs(cls, node: Any, info: Mapping[str, Any]) -> bool:
        """Undo a LEGACY pack-time UV remap recorded on a marker (``uvRect``).

        Returns True when a non-identity rect was present and inverted."""
        rect = (info or {}).get("uvRect")
        if not cls._is_remap(rect):
            return False
        uv_set = info.get("uv_set") or cls.HOST.lightmap_set(node)
        if not uv_set:
            return False
        try:
            cls._transform_lightmap_uvs(node, uv_set, rect, invert=True)
        except Exception as e:
            cls.logger.warning(
                "Could not restore atlased lightmap UVs on %s: %s", cls._label(node), e
            )
            return False
        return True

    @classmethod
    def _label(cls, node: Any) -> str:
        """*node* as a message names it: by its own name alone."""
        return cls.HOST.hierarchy(node)[-1]

    @classmethod
    def _mesh(cls, obj: Any) -> Optional[Any]:
        """The node of *obj*, or ``None`` when it is gone or holds no mesh."""
        node = cls.HOST.node(obj)
        return None if node is None or cls.HOST.uv_sets(node) is None else node

    @classmethod
    def _meshes(cls, objects: Any) -> List[Any]:
        """The node of each of *objects*; ``ValueError`` for one with no mesh."""
        nodes = []
        for obj in IterUtils.make_iterable(objects):
            node = cls._mesh(obj)
            if node is None:
                raise ValueError(f"{obj!r} is not a mesh")
            nodes.append(node)
        return nodes

    # ------------------------------------------------------------------
    # The export manifest
    # ------------------------------------------------------------------

    @classmethod
    def _publish(cls, taken_back: Optional[List[str]] = ()) -> Optional[str]:
        """Publish :meth:`_record` as the scene's record.

        Regenerating from the markers (not the last bake) keeps incremental bakes
        additive; what leaves the record is what a revert has *taken_back* (``None``: all
        of it). Never makes a carrier just to write an empty manifest. Returns the
        published JSON string, or ``None``."""
        cls._prune_folder_hints()
        # A refused record (a lightmap set off the second slot) states nothing, said
        # with its fix: the scene keeps its record for when the set is put back, a write
        # ships none (:meth:`export_record`), and the bake or revert goes on. What the
        # commit stored; one it refused is said there, left as stored.
        record = LightmapRecord.unless_refused(cls._record, cls.logger)
        return cls.HOST.publish(SceneRecords.LIGHTMAPS, record, taken_back)

    @classmethod
    def _uv_placements(
        cls, markers: Iterable[Tuple[Any, Mapping[str, Any]]]
    ) -> List[Tuple[str, str, Optional[int]]]:
        """``(name, committed lightmap set, its UV index)`` for each marked object of
        *markers* (:meth:`_marker_records`) whose marker names a set -- the index ``None``
        where its mesh no longer has it, renamed or removed since the bake -- what
        ``LightmapRecord.check_uv_sets`` refuses a record by. The record reads every map
        through the second UV set and names none, so each set's REAL place is read, never
        assumed."""
        placed: List[Tuple[str, str, Optional[int]]] = []
        for node, info in markers:
            uv_set = info.get("uv_set")
            sets = cls.HOST.uv_sets(node) if uv_set else None
            if sets is not None:
                index = sets.index(uv_set) if uv_set in sets else None
                placed.append((cls._label(node), uv_set, index))
        return placed

    @classmethod
    def _record(
        cls,
        objects: Optional[Iterable[Any]] = None,
        unit: Optional[Callable[[Callable[[], float]], float]] = None,
    ) -> Optional[Record]:
        """(Re)build the lightmap manifest record from the scene's markers.

        One entry per marked object, in the one marker enumeration's order
        (:meth:`_marker_records`); *objects* scopes it like that enumeration (``None`` =
        the scene), and *unit* is the writer's (``ExportContext.unit``), for a file that
        is written in a unit of its own. Its shape -- the probe in the frame (meters, +Y
        up), no light, the version stamped -- is the record's model's
        (``LightmapRecord.payload``): an importer binds an engine's native lightmap slots
        by it. ``None`` when no lightmapped object remains (the publisher then clears the
        channel).

        Raises:
            LightmapRecord.UvSetRefused: Some object's lightmap set is not its second UV
                set, through which the record reads every map
                (:attr:`UV_SET_FIX` says what to do)."""
        markers = cls._marker_records(objects)
        LightmapRecord.check_uv_sets(cls._uv_placements(markers), fix=cls.UV_SET_FIX)
        entries: List[Dict[str, Any]] = []
        for node, info in markers:
            # Its name as a written file gives it, namespace included, and where the object
            # sits, root first: two may share a name, and no file finds one by it.
            hierarchy = cls.HOST.hierarchy(node)
            entries.append(
                {
                    # The keys LightmapRecord declares (camelCase where it does).
                    "name": hierarchy[-1],
                    **cls.HOST.store().record_paths(name=node),
                    "map": info.get("map"),
                    # The object's rect into its (possibly shared) lightmap: the identity
                    # for a map of its own, or an atlas rect. Old markers predate the key.
                    "scaleOffset": info.get("scaleOffset", list(cls.IDENTITY_SCALE_OFFSET)),
                    "hierarchy": hierarchy,
                }
            )
        if not entries:
            return None

        # Objects only, no folder: wherever the manifest becomes a GLB the maps are
        # EMBEDDED, and the host hands that build where they live (:meth:`search_dirs`) --
        # a build-time hint that does not belong in a deliverable. The bake's reflection
        # probe rides beside them, by file name like a map
        # (``MeshConvert.apply_glb_lightmaps`` embeds it).
        probe = cls.probe()
        framed, meters = cls.HOST.framed_probe(probe, unit) if probe else (None, 1.0)
        payload = LightmapRecord.payload(entries, probe=framed, unit_scale=meters)
        return SceneRecords.LIGHTMAPS.make(payload) if payload else None


class LightmapRecordsBase(_LightmapRecordsInternal):
    """A scene's lightmap markers and manifest, and the files they name.

    A host library's ``LightmapRecords`` (this and ``LoggingMixin``) binds :attr:`HOST`.
    """

    #: The identity binding: an object's 0-1 lightmap UVs cover its whole map.
    IDENTITY_SCALE_OFFSET: Tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0)

    #: The marker's name on its object: a JSON record of a lighting-only lightmap, which
    #: map, on which UV set, at what intensity and rect -- never its folder, which is
    #: build-time state (:meth:`_folder_hints`), while the marker rides every written
    #: file. Non-destructive bookkeeping (the material and UVs are untouched): what the
    #: engine composites and what to republish into the manifest.
    LIGHTMAP_INFO_ATTR: str = LightmapRecord.MARKER

    #: How a dependency was located. ``"hint"`` -- its recorded folder still holds the
    #: map; ``"search"`` -- found elsewhere (the texture folders, then a walk), so the
    #: hint is stale and worth healing; ``None`` -- on disk nowhere.
    FOUND_BY_HINT: str = FileDependencies.FOUND_BY_HINT
    FOUND_BY_SEARCH: str = FileDependencies.FOUND_BY_SEARCH

    #: The reader :meth:`claims` gives a map another scene file wrote: never one of a
    #: bake's owners, so the map is never theirs to replace.
    FOREIGN = "<another scene file>"

    # ------------------------------------------------------------------
    # Questions
    # ------------------------------------------------------------------

    @classmethod
    def project_root(cls) -> Optional[str]:
        """The project this scene's lightmaps belong to; ``None`` without one
        (``SceneStoreBase.scene_project_root``: the scene file's own project -- a foreign
        scene opened as new: its source's -- the session's while unsaved). A bake writes
        no map outside it (the baker's ``beside_textures``) and sets none aside there
        (:meth:`superseding`)."""
        return cls._data_nodes().scene_project_root()

    @classmethod
    def baked_objects(
        cls, objects: Optional[Iterable[Any]] = None, unmarked: bool = False
    ) -> List[str]:
        """The objects baked here: the names of those of *objects* that carry a lightmap
        marker (a name is answered as it was given), or, with ``None``, of every object
        in the scene whose marker names a map. With *unmarked*, every one :meth:`revert`
        would take a lightmap from, as a confirmation states before it runs: a marker
        that names no map counts, and so does an object the ``lightmaps`` record alone
        names (a delivery opened again, a marker deleted by hand)."""
        if objects is None:
            if not unmarked:
                return list(cls._markers())
            baked = [cls.HOST.name(node) for node, _text in cls.HOST.markers()]
            return baked + [n for n in cls._recorded() if n not in baked]
        objects = IterUtils.make_iterable(objects)
        recorded = set(cls._recorded(objects)) if unmarked else ()
        return [
            o if isinstance(o, str) else cls._name(o)
            for o in objects
            if cls.HOST.marker(o) is not None or (recorded and cls._name(o) in recorded)
        ]

    @classmethod
    def lightmap_info(cls, obj: Any) -> Dict[str, Any]:
        """*obj*'s committed lightmap -- its marker plus where the map is NOW.

        The marker's own keys (``map``, ``uv_set``, ``intensity``, ``scaleOffset`` -- the
        identity for a marker that predates it -- ``mode``) plus ``path``: the map
        resolved on disk by :meth:`lightmap_dependencies`' rules, ``None`` when it is
        nowhere. ``{}`` when *obj* carries no marker. What a tool that carries a bake to
        another object reads (:meth:`transfer_lightmaps`) instead of parsing the marker
        itself."""
        info = dict(cls._marker_info(obj))
        if not info.get("map"):
            return {}
        info.setdefault("scaleOffset", list(cls.IDENTITY_SCALE_OFFSET))
        # By its node, never its name: a linked object may share one with another's.
        name = cls._name(obj)
        found = cls._resolve([cls.HOST.node(obj)])
        info["path"] = next((d["path"] for d in found if name in d["owners"]), None)
        return info

    # ------------------------------------------------------------------
    # Commit / revert
    # ------------------------------------------------------------------

    @classmethod
    def commit(
        cls,
        mapping: Dict[str, str],
        scale_offsets: Optional[Dict[str, List[float]]] = None,
        intensity: float = 1.0,
        written: bool = True,
        cells: Optional[Dict[str, Dict[str, Any]]] = None,
        lighting: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        """Record a lighting-only bake for the engine (fully non-destructive).

        Nothing about the object's material or UV order changes: the full PBR material
        and texture UV0 are kept, and the lightmap stays a separate HDR on UV channel
        index 1 (where engines bind it), composited ``albedo x lightmap`` by the engine.
        Per object it stamps the marker and records the map's folder and writer (this
        scene) in the private records. Then the bake baseline steps forward
        (:meth:`bake_state`): each recorded object as baked now, against the scene as it
        stands (:meth:`scene_state`) -- what a later re-bake of the changed objects diffs
        against; a baseline that cannot be read or written is logged and never costs the
        commit. Last, the scene's manifest is republished. Files are never touched: a
        re-bake sets aside the maps it superseded around its commit (:meth:`superseding`).

        Parameters:
            mapping: ``{object: lightmap path}``.
            scale_offsets: ``{object: [scaleX, scaleY, offsetX, offsetY]}`` -- THE atlas
                binding, the per-instance rect the engine applies when sampling (a
                renderer's lightmap scale and offset; glTF ``KHR_texture_transform``).
                Absent entries are the identity (a map of its own).
            intensity: Recorded in the marker, informationally: whatever multiplier the
                maps' texels already carry (the baker's ``bake(intensity=)``).
            written: Whether THIS scene wrote the maps (a bake). ``False`` binds objects
                to maps that already exist -- a lightmap carried to another object -- and
                leaves the writer record alone: stamping this scene their writer would
                let a later re-bake set aside a file another scene still reads
                (:meth:`superseding`).
            cells: ``{object: {"cell": [sx, sy, ox, oy], "extent": [w, h], "size": px,
                "packing": "atlas" | "per_object"}}`` -- where in its map each object was
                written: its atlas cell, the extent the cell was sized for and the map's
                size. Only an object whose cell is recorded can be written back into it
                later (the baker's in-place plan); any key may be absent.
            lighting: The lighting the bake rendered with, and the rule that chose it;
                ``None`` records none, and a later lighting change then stales nothing.

        Returns:
            ``{object: lightmap path}`` for each object recorded; one that is gone or has
            no mesh is said and skipped.
        """
        scale_offsets = scale_offsets or {}
        cells = cells or {}
        recorded: Dict[str, str] = {}
        baked: Dict[str, Dict[str, Any]] = {}
        folders: Dict[str, str] = {}
        for obj, path in mapping.items():
            node = cls._mesh(obj)
            if node is None:
                cls.logger.warning("No mesh for %s; skipping.", obj)
                continue
            so = scale_offsets.get(obj) or cls.IDENTITY_SCALE_OFFSET
            # Where the map lives goes in the PRIVATE folder record, never on the marker,
            # which rides every written file. The PORTABLE spelling, read back through
            # the scene's own project (:meth:`search_dirs`) when a build needs the file.
            folders[cls._hint_key(path)] = cls._portable_dir(path)
            info = {
                "map": os.path.basename(path),
                "uv_set": cls.HOST.lightmap_set(node) or cls.HOST.UV_SET,
                "intensity": float(intensity),
                "scaleOffset": [float(v) for v in so],
                "mode": "separated",
            }
            # A LEGACY marker's UV remap (see :meth:`migrate_legacy`) is still in the UVs
            # until something restores it, so a re-commit carries its record forward:
            # dropped, the remap would be invisible to revert and migration alike.
            rect = cls._marker_info(obj).get("uvRect")
            if cls._is_remap(rect):
                info["uvRect"] = [float(v) for v in rect]
            cls._write_marker(node, info)
            recorded[obj] = path
            baked[cls.HOST.name(node)] = dict(cells.get(obj) or {}, map=info["map"])

        if recorded:
            hints = cls._folder_hints()
            hints.update(folders)
            cls._save_folder_hints(hints)
            # ...and that THIS scene wrote them: what lets a later re-bake delete them
            # once superseded (:meth:`superseding`).
            if written:
                writers = cls._writers()
                writers.update(dict.fromkeys(folders, cls._data_nodes().writer_stamp()))
                cls._save_writers(writers)
            cls._advance_bake_state(baked, lighting)
            cls._publish()
        return recorded

    @classmethod
    def revert(cls, objects: Optional[Iterable[Any]] = None) -> List[str]:
        """Undo :meth:`commit` -- drop the markers and republish.

        The material and texture UV0 were never changed, so this removes the markers (the
        objects leave the export manifest) and, for a LEGACY atlas commit, restores the
        lightmap UV set to its original unit-square layout (inverting the recorded
        ``uvRect``); the baked texture and the UV set itself are left in place (harmless,
        reused by the next bake). An object the record alone names (a delivery opened
        again, a marker deleted by hand) leaves it too. With ``objects=None`` it clears
        **every** baked object. One undo step, so a single undo puts every marker and the
        manifest back. When no marker is left, the reflection probe's record and the bake
        baseline (:meth:`bake_state`) go too; a partial revert leaves the baseline, which
        then reads the objects it took out as gone from the room (an unbaked mesh moves),
        so their neighbors read as changed.

        Returns the names of what was cleared.
        """
        with cls.HOST.undo_step("Revert Lightmaps"):
            recorded = cls._recorded(objects)
            cleared: List[str] = []
            if objects is None:
                marked = [node for node, _text in cls.HOST.markers()]
            else:
                asked = map(cls.HOST.node, IterUtils.make_iterable(objects))
                marked = [n for n in asked if n is not None and cls.HOST.marker(n) is not None]
            for node in marked:
                info = cls._marker_info(node)
                cleared += [n for n in cls.HOST.unmark(node) if n not in cleared]
                # One that would not go keeps its UV remap recorded, and so in the UVs.
                if cls.HOST.marker(node) is None:
                    cls._restore_lightmap_uvs(node, info)
            if cleared and not cls.HOST.markers():
                # The probe was the bake's: with no bake left, nothing reads it -- nor any
                # baseline: a bake from here is a first bake.
                SceneRecords.LIGHTMAP_PROBE.clear(cls._data_nodes())
                SceneRecords.LIGHTMAP_BAKE_STATE.clear(cls._data_nodes())
            if cleared or recorded:
                cls._publish(taken_back=None if objects is None else recorded)
            return cleared + [
                n for n in recorded if n not in cleared and cls.HOST.marker(n) is None
            ]

    # ------------------------------------------------------------------
    # The bake baseline -- what each map was baked against
    # ------------------------------------------------------------------

    @classmethod
    def bake_state(cls) -> Dict[str, Any]:
        """This scene's bake baseline, decoded (``BakeBaseline.decode``).

        ``{"version", "serial", "objects", "lightings"}``: per object (its name in the
        records, per instance) the state its map was baked against, when it last baked,
        its atlas cell, and the lighting it saw -- the private
        ``SceneRecords.LIGHTMAP_BAKE_STATE`` record, rolled forward by every
        :meth:`commit`. Never on a marker: a marker rides the deliverable, and this is
        build state. An empty record (serial 0) when the scene has none or it cannot be
        read."""
        return BakeBaseline.decode(SceneRecords.LIGHTMAP_BAKE_STATE.load(cls._data_nodes(), None))

    @classmethod
    def scene_state(cls, objects: Optional[Iterable[Any]] = None) -> Dict[str, Any]:
        """The scene as a bake sees it, for ``BakeBaseline``: every static participant's
        state, role and marker.

        The participants are what a bake renders as the room: every object carrying a
        marker, the Exclude set's meshes and the Isolate set's. Per object
        (``LightmapHost.states``): its world matrix and box, fingerprints of its points
        and of its lightmap UV set (``BakeBaseline.signature``), its material assignment
        and primary material (the atlas group), and whether the bake renders it. Its role:
        ``excluded`` (in the Exclude set, which wins), ``isolated``, else ``baked``.

        Parameters:
            objects: Limit the read to these and what lies under them; ``None`` reads
                every participant -- what a commit and the stale rule need, since a change
                anywhere may shade an object.

        Returns:
            ``{name: {"state", "role", "marker"}}`` (see ``BakeBaseline``), each object
            read as the scene rests, as a bake renders it.
        """
        Role = BakeBaseline.Role
        markers = cls._markers()
        excluded, groups = cls.HOST.excluded(), cls.HOST.isolated()
        isolated = {name for group, _carried in groups for name in group}
        # An isolated part's carriers render in its pass, so their changes reach it
        # (``BakeBaseline.carriers``).
        carriers = {name: carried for group, carried in groups for name in group if carried}
        names = list(markers) + sorted((excluded | isolated) - set(markers))
        # What the animation moves is no part of the room: a door baked before reads as
        # gone, and what it shaded as changed.
        moving = cls.HOST.moving(names) if names else set()
        names = [n for n in names if n not in moving]
        if objects is not None:
            names = cls.HOST.beneath(names, IterUtils.make_iterable(objects))
        states = cls.HOST.states(names)
        scene: Dict[str, Any] = {}
        for name in names:
            state = states.get(name)
            if state is None:
                continue
            info = markers.get(name)
            role = (
                Role.EXCLUDED
                if name in excluded
                else Role.ISOLATED
                if name in isolated
                else Role.BAKED
            )
            scene[name] = {
                "state": state,
                "role": role.value,
                "marker": {
                    "map": info.get("map"),
                    "scaleOffset": info.get("scaleOffset", list(cls.IDENTITY_SCALE_OFFSET)),
                }
                if info
                else None,
            }
            if name in carriers and name not in excluded:
                scene[name]["carriers"] = list(carriers[name])
        return scene

    @classmethod
    def untracked(cls, objects: Optional[Iterable[Any]] = None) -> List[str]:
        """The marked objects the bake baseline has never seen, sorted.

        Baked before change tracking, or brought in from another file
        (``BakeBaseline.rematch``): their changes are not detected, so no dry run counts
        them. *objects* narrows it; default: every marked one."""
        untracked = BakeBaseline.rematch(cls.bake_state(), cls.scene_state())[2]
        if objects is None:
            return untracked
        keep = set(map(cls._name, IterUtils.make_iterable(objects)))
        return [name for name in untracked if name in keep]

    @classmethod
    def track(
        cls,
        objects: Optional[Iterable[Any]] = None,
        lighting: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Start tracking the :meth:`untracked` among *objects* -- no render.

        Each is recorded as baked now, against the scene as it stands and *lighting*:
        what vouches that its map matches both, so a change from here on reads as changed.
        Its cell stays unrecorded, so a later re-bake re-packs its atlas whole rather than
        write into a cell it cannot place. Every other participant rolls forward as any
        commit rolls it (:meth:`_advance_bake_state`), and the manifest is republished.
        One undo step.

        Parameters:
            objects: Default: every marked object.
            lighting: As :meth:`commit`'s.

        Returns:
            The names of the objects now tracked.
        """
        untracked = cls.untracked(objects)
        if not untracked:
            return []
        with cls.HOST.undo_step("Track Lightmaps"):
            if not cls._advance_bake_state({name: {} for name in untracked}, lighting):
                return []
            cls._publish()
        return untracked

    # ------------------------------------------------------------------
    # The reflection probe -- the room the bake lit, as an HDR
    # ------------------------------------------------------------------

    @classmethod
    def probe(cls) -> Optional[Dict[str, Any]]:
        """This scene's reflection probe, or ``None``.

        ``{"map", "position", "box", "unit_scale"}``: the HDR's file name, the point it
        was captured from and the box its reflections project onto (``[[min], [max]]``, or
        ``None`` for an open scene), as :meth:`commit_probe` was handed them, and the
        meters per unit at the bake. The manifest states it in the frame, meters and +Y up
        (``LightmapHost.framed_probe``)."""
        data = SceneRecords.LIGHTMAP_PROBE.load(cls._data_nodes(), None)
        if not isinstance(data, dict) or not data.get("map"):
            return None
        return {k: data.get(k) for k in ("map", "position", "box", "unit_scale")}

    @classmethod
    def commit_probe(
        cls,
        path: str,
        position: Sequence[float],
        box: Optional[Sequence[Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        """Record the reflection probe the bake wrote to *path*, and republish.

        The probe is the room the bake lit, captured as an HDR from *position* (the
        baker's ``bake_probe``): what the lightmaps cannot hold -- the reflections on every
        baked surface, which are a metal's whole look, and the light on everything unbaked.
        Its file's folder and writer go in the private records like any map's
        (:meth:`search_dirs` then finds it for a build); the scene's previous probe file,
        when it is another file -- another name, or the same name in another folder -- is
        held for the next save to set aside when this scene wrote it inside its project:
        the rule :meth:`superseding` applies to maps.

        Parameters:
            path: The probe's EXR.
            position: Where it was captured, in the scene's unit and the axes the host's
                probe is read in (``LightmapHost.framed_probe``).
            box: ``[[min], [max]]`` its reflections project onto, as *position*; ``None``
                for an open scene, read as distant.

        Returns:
            The record (see :meth:`probe`).
        """
        previous = cls.probe()
        name = os.path.basename(path)
        record = {
            "map": name,
            "position": [float(c) for c in position],
            "box": [[float(c) for c in corner] for corner in box] if box else None,
        }
        record["unit_scale"] = cls.HOST.framed_probe(record)[1]  # the scene's
        store = cls._data_nodes()
        hints = cls._folder_hints()
        writers = cls._writers()
        # Resolved BEFORE this probe's records replace the previous one's: a re-bake into
        # another folder writes the same NAME, and its record then names the new folder
        # alone -- the old file was left behind, read by nothing.
        superseded = cls._own_probe_file(previous, hints, writers) if previous else None
        SceneRecords.LIGHTMAP_PROBE.save(store, record)
        key = cls._hint_key(name)
        hints[key] = cls._portable_dir(path)
        cls._save_folder_hints(hints)
        writers[key] = store.writer_stamp()
        cls._save_writers(writers)
        if superseded:
            # Kept when it IS the new file, however spelled (the new probe reads it, or
            # will once the save puts it home); held for the save when it is another.
            retired = FileDependencies.superseded([superseded], [("", name, cls._home(path))])
            if retired:
                cls._pending().retire(retired)
                cls.logger.info(
                    "The superseded reflection probe %s goes to the Recycle Bin "
                    "when the scene is saved.",
                    retired[0],
                )
        cls._publish()
        return record

    # ------------------------------------------------------------------
    # What a re-bake leaves behind
    # ------------------------------------------------------------------

    @classmethod
    @contextlib.contextmanager
    def superseding(cls, objects: Iterable[Any]) -> Iterator[List[str]]:
        """Around a re-bake's :meth:`commit`: set aside the maps *objects* stop reading.

        A re-bake that changes where or how its maps are written -- another output folder,
        Beside Material Textures, another name affix, per-object maps folded into an atlas
        or back -- gives its objects new files and leaves the old ones behind, read by
        nobody. They are not just clutter: a same-named leftover is what a reader joining
        names against folders finds (a production room once bound a 17-day-old atlas that
        way), and beside the textures one takes its own name, so the next bake that returns
        to it writes ``_1``. The maps *objects* read on entry that no marker in the scene
        reads on a clean exit (:meth:`FileDependencies.superseded`) are held for the
        scene's next save (:meth:`_pending`): until then the scene file on disk still reads
        them. The save sets aside the ones still unread then (:meth:`_commit_pending`) -- to
        the Recycle Bin, else the ``superseded`` temp store, never deleted, since no scene
        can see another file's reads -- so an undo before it, or no save at all, loses none.
        A home file the scene now reads from the session is not superseded: the save puts
        that copy over it. A block that raises holds nothing.

        Only this scene's own maps are candidates: recorded in its folder record AND written
        by it (``SceneStoreBase.written_here``) -- never a map another scene file still
        reads, such as a Save As copy's source, nor one committed before writers were
        recorded -- never one an object of ANOTHER file reads, which that file may name too,
        and never one outside the scene's project (:meth:`project_root`): a re-bake sent
        another project's room lightmap, which an older bake of it had written beside that
        project's textures, to the Recycle Bin (2026-10-03). A map an excluded, failed or
        out-of-scope object still reads is read, and stays.

        Parameters:
            objects: The objects the block commits new maps for.

        Yields:
            A list, filled on exit with the paths the next save sets aside.
        """
        retired: List[str] = []
        root = cls.project_root()
        # Each read as its home, the file a save sets aside: a map re-baked in place and
        # not saved yet is read from its session copy, which no project holds -- and only
        # a home that is on disk.
        homes = dict.fromkeys(cls._home(p) for p in cls._written_reads(objects))
        before = [
            p
            for p in homes
            if os.path.isfile(p) and root and FileUtils.is_under(os.path.abspath(p), root)
        ]
        yield retired
        if not before:
            return
        reads = [(o, n, cls._home(p) if p else p) for o, n, p in cls._reads()]
        retired.extend(FileDependencies.superseded(before, reads))
        if retired:
            cls._pending().retire(retired)
            cls.logger.info(
                "%d superseded lightmap(s) nothing reads any more go to the "
                "Recycle Bin when the scene is saved: %s",
                len(retired),
                ", ".join(os.path.basename(p) for p in retired),
            )

    # ------------------------------------------------------------------
    # Legacy markers
    # ------------------------------------------------------------------

    @classmethod
    def migrate_legacy(cls, objects: Optional[Iterable[Any]] = None) -> List[str]:
        """Bring markers older than the rect-binding contract up to date, losslessly.

        Two formats predate it. A commit before per-instance markers stamped a part of the
        object (``LightmapHost.marker``); one before rect binding packed an atlas by
        squeezing the object's lightmap UVs into its cell and recording the remap as
        ``uvRect``. The migration moves the marker to the object, restores the UVs to their
        0-1 layout, and folds the rect into the object's ``scaleOffset``
        (:meth:`ImgUtils.compose_rect`) -- so the object samples exactly the texels it
        sampled before, in the scene and in every export.

        Restoring WITHOUT the fold is what a bake used to do on its way in: the marker kept
        pointing at the old atlas with an identity binding over unsqueezed UVs, i.e. at the
        WHOLE atlas instead of its cell. That was harmless only while every bake reverted
        its objects first; an object the bake then failed on would have shipped another
        object's lighting.

        A rect whose recorded UV set the mesh no longer has (deleted, or renamed) is dropped
        with nothing restored or folded: no remap is left to undo, and the identity binding
        samples whatever UVs the object has exactly as its map was baked. Kept, it rode the
        next commit onto the set that bake builds, for a later migration to invert over a
        fresh unwrap.

        A marker's legacy folder moves to the private record on the way
        (:meth:`migrate_folder_hints`).

        A bake runs this over its own objects before it plans or renders anything; *objects*
        ``None`` migrates the whole scene. Idempotent. Returns the names of the objects whose
        marker changed.
        """
        lifted = cls.migrate_folder_hints(objects)
        legacy = [
            (node, info)
            for node, info in cls._marker_records(objects)
            if "uvRect" in info or cls._holder(node) != node
        ]
        if not legacy:  # the common case: no undo step for nothing
            return lifted
        from pythontk.img_utils._img_utils import ImgUtils

        changed: List[str] = []
        with cls.HOST.undo_step("Migrate Lightmap Markers", own=False):
            for node, info in legacy:
                rect = info.get("uvRect")
                recorded, sets = info.get("uv_set"), cls.HOST.uv_sets(node)
                if not cls._is_remap(rect):
                    pass
                elif recorded and sets is not None and recorded not in sets:
                    cls.logger.info(
                        "%s: the lightmap UV set %r its legacy atlas rect was "
                        "squeezed into is gone; the rect is dropped.",
                        cls._label(node),
                        recorded,
                    )
                elif cls._restore_lightmap_uvs(node, info):
                    info["scaleOffset"] = ImgUtils.compose_rect(info.get("scaleOffset"), rect)
                else:
                    cls.logger.warning(
                        "%s: legacy lightmap UVs could not be restored; its "
                        "marker is left as it was.",
                        cls._label(node),
                    )
                    continue
                info.pop("uvRect", None)
                cls._write_marker(node, info)
                changed.append(cls.HOST.name(node))
            if changed:
                cls.logger.info(
                    "Migrated %d legacy lightmap marker(s) to the rect binding.",
                    len(changed),
                )
                cls._publish()
        return lifted + [name for name in changed if name not in lifted]

    @classmethod
    def migrate_folder_hints(cls, objects: Optional[Iterable[Any]] = None) -> List[str]:
        """Lift a legacy marker's ``dir`` into the private folder record.

        Until 2026-09-23 every marker carried its map's folder, and a marker rides every
        written file as a property of its object: build-setup data on the deliverable. The
        folder now lives in ``SceneRecords.LIGHTMAP_DIRS`` (:meth:`_folder_hints`); this
        moves an old marker's folder there -- a folder the record already holds for that map
        wins -- and strips it from the marker. Lossless and idempotent (the record is written
        first, so an interrupted move loses none). A bake runs it through
        :meth:`migrate_legacy`, and every export stages it, once for good: there is nothing
        to put back.

        A marker of ANOTHER scene file's object is left alone: it is that file's to move,
        and a strip here would hide a later bake of it. Its folder is read past
        (:meth:`_folder_hint`); in a written file it is a hint to where the map was, which no
        record states and no engine reads.

        Returns:
            The names of the objects whose marker changed.
        """
        legacy = [(n, i) for n, i in cls._marker_records(objects) if "dir" in i]
        if legacy:
            referenced = cls.HOST.referenced(node for node, _info in legacy)
            legacy = [(node, info) for node, info in legacy if node not in referenced]
        if not legacy:
            return []
        lifted: List[str] = []
        with cls.HOST.undo_step("Lift Lightmap Folders", own=False):
            hints = cls._folder_hints()
            for _node, info in legacy:
                folder = str(info.pop("dir") or "")
                if folder:
                    hints.setdefault(cls._hint_key(info.get("map")), folder)
            cls._save_folder_hints(hints)
            for node, info in legacy:
                try:
                    cls._write_marker(cls._holder(node), info)
                except RuntimeError as e:  # a locked attribute
                    cls.logger.warning(
                        "%s: its lightmap marker keeps its folder (%s); it rides "
                        "the export until the marker can be written.",
                        cls._label(node),
                        e,
                    )
                    continue
                lifted.append(cls.HOST.name(node))
        cls.logger.info(
            "Moved %d lightmap marker folder(s) into the scene's private record.",
            len(lifted),
        )
        return lifted

    # ------------------------------------------------------------------
    # The export manifest
    # ------------------------------------------------------------------

    @classmethod
    def export_record(cls, ctx: ExportContext) -> Optional[Record]:
        """The ``lightmaps`` record for this scene, or ``None`` when no lightmapped object
        remains -- the ``SceneRecords.LIGHTMAPS`` producer. Pure: it reads the markers and
        never writes.

        Parameters:
            ctx: The export's decisions; its ``scope`` and its writer's unit are read. A
                scoped export names the export set's objects alone (the record is
                ``export_scoped``): a marker outside it -- a hidden group of stale copies --
                would ship its map with nothing to bind it to.

        A record refused -- some object's lightmap set off the second UV set
        (:meth:`_record`) -- is said on *ctx* with its fix and none ships
        (``ExportContext.withhold``): the write's materials keep their occlusion, and the
        scene keeps its record for when the set is put back.
        """
        return LightmapRecord.unless_refused(
            lambda: cls._record(ctx.scope, ctx.unit),
            cls.logger,
            note=lambda why: ctx.withhold(SceneRecords.LIGHTMAPS, why),
        )

    @classmethod
    def refresh_export_metadata(cls) -> Optional[str]:
        """Rebuild the ``lightmaps`` export channel from the scene's markers.

        The authoring-time publish of :meth:`export_record`: what the scene stored stands
        where no marker states anything in its place (``ExportSnapshot.commit``). An export
        pipeline runs the producer itself.

        Returns:
            The published JSON string, or ``None`` when there is none.
        """
        return cls._publish()

    # ------------------------------------------------------------------
    # Who wrote, and who reads, each map
    # ------------------------------------------------------------------

    @classmethod
    def claims(cls, objects: Optional[Iterable[Any]] = None) -> Dict[str, FrozenSet[str]]:
        """``{file name: objects}`` -- which objects read which map, by lower-case name.

        What a bake hands :meth:`FileUtils.unique_path` (``claims=``) with the objects it is
        writing as ``owners``. A map only the bake's own objects read is theirs to replace,
        so re-baking an object keeps its file name. A map anyone else reads is left alone: an
        object outside the bake, or one inside it the bake then fails on, goes on reading its
        own lighting instead of whatever landed on its file. Names, not paths, because a
        reader finds a map by joining its name onto a list of folders (:meth:`search_dirs`),
        so one name in two folders is a hazard of its own.

        A map another scene file wrote (:meth:`foreign_writer`) is claimed by
        :attr:`FOREIGN` too, whoever reads it here -- or whether anything here reads it at
        all: a Save As copy carries its source's markers, which name the source's maps as the
        copy's objects', and a re-bake of the copy replaced the file its source still reads.
        Once the copy baked under other names its markers named none of them, and a later bake
        back under the source's name wrote over it all the same. So is a map an object of
        another file reads that this scene did not write: that file's own, which every scene
        that brings it in reads.
        """
        markers = cls._marker_records(objects)
        claims = dict(
            FileDependencies.claims((cls.HOST.name(node), info["map"]) for node, info in markers)
        )
        writers = cls._writers()  # read once: one record load, not one per map
        for key in set(claims) | set(writers):
            if cls.foreign_writer(key, writers):
                claims[key] = claims.get(key, frozenset()) | {cls.FOREIGN}
        # A host's bake of a module's objects replaced the module's atlas.
        for key in cls._read_from_elsewhere(markers):
            readers = claims.get(key, frozenset())
            if cls.FOREIGN not in readers and not cls.wrote(key, writers):
                claims[key] = readers | {cls.FOREIGN}
        return claims

    @classmethod
    def wrote(cls, map_name: str, writers: Optional[Mapping[str, str]] = None) -> bool:
        """Whether this scene wrote *map_name*: its writer record says so
        (``SceneStoreBase.written_here``). A map with no entry is not known to be its own.
        *writers*: the record, when the caller has read it already."""
        writers = cls._writers() if writers is None else writers
        writer = writers.get(cls._hint_key(map_name))
        return writer is not None and cls._data_nodes().written_here(writer)

    @classmethod
    def foreign_writer(
        cls, map_name: str, writers: Optional[Mapping[str, str]] = None
    ) -> Optional[str]:
        """The other scene file that wrote *map_name* (its writer record's entry), or
        ``None``: this scene wrote it, the scene that did is gone (but one a Save As left,
        ``SceneStoreBase.written_here``), or nothing recorded who did (a legacy map -- left as
        its markers say). *writers*: the record, when the caller has read it already."""
        writers = cls._writers() if writers is None else writers
        writer = writers.get(cls._hint_key(map_name))
        if not writer or cls._data_nodes().written_here(writer):
            return None
        return writer

    @classmethod
    def strangers(
        cls,
        folder: str,
        stem: str,
        ext: str = ".exr",
        claims: Optional[Mapping[str, FrozenSet[str]]] = None,
    ) -> Set[str]:
        """The files in *folder* a bake naming ``<stem>`` must not replace: ``<stem><ext>`` /
        ``<stem>_<k><ext>`` on disk that nothing here reads (*claims*, :meth:`claims` when
        ``None``) and this scene did not write (its writer record) -- another scene's.

        :meth:`claims` knows only this scene's readers: two scenes in one project whose
        materials share a texture set name the same atlas, and the second's bake replaced the
        first's (2026-10-21). A file this scene wrote and no longer reads (a revert) stays its
        own to replace. Absolute paths; empty when *folder* does not exist. The rule is
        ``FileDependencies.strangers``.
        """
        if not os.path.isdir(folder):
            return set()
        claims = cls.claims() if claims is None else claims
        writers = cls._writers()  # read once: one record load, not one per file
        return FileDependencies.strangers(
            folder, stem, ext, claims, lambda key: cls.wrote(key, writers)
        )

    # ------------------------------------------------------------------
    # Dependencies -- the maps the markers name, on disk NOW
    # ------------------------------------------------------------------
    #
    # A committed lightmap is a texture dependency no texture node references: the marker
    # records a file name plus the folder the bake was COMMITTED from, and that folder is
    # history, not a contract (a reorganized project, a scene migrated to another module,
    # another machine). A migration that copied every texture left the EXRs behind and the
    # deliverable shipped unlit with one log line nobody read. These methods are the
    # lightmap-side answer every texture tool consumes.

    @classmethod
    def lightmap_dependencies(
        cls,
        objects: Optional[Iterable[Any]] = None,
        search_dirs: Optional[List[str]] = None,
        walk: bool = True,
    ) -> List[Dict[str, Any]]:
        """Every lightmap the scene's markers name, resolved on disk NOW.

        One record per unique map::

            {"map": basename, "dir": recorded folder, "objects": [names],
             "path": absolute path or None, "found_by": "hint" | "search" | None,
             "note": "" | why an unresolved map stayed unresolved,
             "candidates": [] | the different same-named files it could mean}

        The map's recorded folder (:meth:`_folder_hint`) first. A map it does not hold is
        searched: every same-named file in *search_dirs* and, with *walk*, under the whole
        texture tree is a candidate, and ONE file (or identical copies) resolves it
        (``found_by`` = ``"search"``); several different files leave it unresolved with its
        ``candidates`` -- never the first search folder's, which is how a stale same-named
        map got healed in. The rule every texture tool rebinds a file by name with
        (:meth:`FileDependencies.resolve`).

        Parameters:
            objects: Objects (roots) to scope to, what is under them included; ``None`` for
                every marker in the scene. The scene's reflection probe comes along whenever
                the scope holds a baked object, as it does in the manifest, with no object of
                its own.
            search_dirs: Folders to join the basename against after the hint; default: the
                folders the host's texture tools look in.
            walk: Whether to fall back to the recursive walk.
        """
        return [cls._as_lightmap(d) for d in cls._resolve(objects, search_dirs, walk)]

    @classmethod
    def search_dirs(
        cls, objects: Optional[Iterable[Any]] = None, also: Iterable[Dict[str, Any]] = ()
    ) -> List[str]:
        """Where this scene's lightmaps can be found NOW, for a consumer that joins.

        The folders the bake markers' maps resolve to FIRST -- most-named first (by the
        objects baked into each), ties broken on the path -- then the folders the host's
        texture tools look in (the order rule is :meth:`FileDependencies.search_dirs`). A
        consumer that can only join a basename against a list (the GLB applier's
        ``search_dirs``, the preview's ``lightmap_search_dirs`` hook) takes the first folder
        holding a file of the right name, so the order is a priority: the texture folders
        routinely hold a same-named atlas from an earlier bake, and reaching them first bound
        a 17-day-old map on a production room. The deliverable names no folder of its own (the
        GLB embeds the maps), so this is the one answer to where they are. *also*: the other
        files a delivery takes in (``{"path", "owners"}``), whose folders are weighed with the
        maps'.
        """
        texture_dirs = cls.HOST.texture_dirs()
        return FileDependencies.search_dirs(
            [*cls._resolve(objects, search_dirs=texture_dirs), *also], then=texture_dirs
        )

    @classmethod
    def heal_lightmap_paths(cls, objects: Optional[Iterable[Any]] = None) -> Dict[str, Any]:
        """Rewrite stale marker hints to where the maps actually are; republish.

        The lightmap half of an exporter's path repair: a map found by search has a hint that
        resolves nowhere, so the scene's own answer to where its maps live
        (:meth:`search_dirs`, which every GLB build is handed) rests on a guess. The map's
        recorded folder becomes the one it was found in, in the portable spelling -- only when
        the search found ONE file of its name: an ambiguous map stays as it is, named in
        ``missing`` with its candidates. Files are never touched.

        Returns:
            ``{"healed": [(map, old_dir, new_dir)], "missing": [records]}``.
        """
        deps = cls.lightmap_dependencies(objects)
        moves: Dict[str, str] = {}
        healed: List[Tuple[str, str, str]] = []
        for dep in deps:
            if dep["path"] and dep["found_by"] == cls.FOUND_BY_SEARCH:
                new_dir = os.path.dirname(dep["path"])
                moves[dep["map"].lower()] = new_dir
                healed.append((dep["map"], dep["dir"], new_dir))
        if moves:
            cls.repath_lightmaps(moves, objects)
        return {"healed": healed, "missing": [d for d in deps if not d["path"]]}

    @classmethod
    def normalize_lightmap_paths(
        cls, objects: Optional[Iterable[Any]] = None, relative: bool = True
    ) -> int:
        """Rewrite every in-scope marker's folder to its portable (or absolute) spelling.

        The lightmap half of a texture path editor's *Normalize Paths* / *Make Paths
        Absolute*: files are never touched, the folder is re-spelled relative to the project
        when it lies inside it (``relative=True``) or expanded to absolute
        (``relative=False``), and the manifest is republished. Returns how many markers
        changed."""
        dirs_by_map: Dict[str, str] = {}
        hints = cls._folder_hints()
        modules: _Folders = {}
        for node, info in cls._marker_records(objects):
            basename = os.path.basename(str(info.get("map") or ""))
            folder = cls._resolved_dir(cls._folder_hint(info, hints, node, modules), basename)
            if folder:
                dirs_by_map[basename.lower()] = folder
        if not dirs_by_map:
            return 0
        return cls.repath_lightmaps(dirs_by_map, objects, relative=relative)

    @classmethod
    def relocate_lightmaps(
        cls,
        dest_dir: str,
        source_dir: str = "",
        mode: str = "copy",
        objects: Optional[Iterable[Any]] = None,
        dry_run: bool = False,
        maps: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """Gather the scene's lightmaps into *dest_dir* and repoint the markers.

        The lightmap half of a texture path editor's *Find & Copy*, a Collect
        (:meth:`FileDependencies.relocate`): a map that resolves is its own source; one that
        does not is searched for under *source_dir*, and several different same-named files
        leave it in ``ambiguous`` -- never the newest. A map lands flat in *dest_dir* unless a
        different file of its name is already there, then under its own parent folder; a source
        already in *dest_dir* needs no file operation and still gets its hint rewritten. *mode*
        is ``"copy"`` or ``"move"``; a move copies a map another scene reads instead
        (:meth:`keep_sources`). With *dry_run* nothing is created, copied or written -- the plan
        comes back as it would run. *maps* narrows it to those file names -- the reflection
        probe's too, which no object reads -- where *objects* narrows it to their readers.

        Returns::

            {"relocate": [(src, dst)], "in_place": [src], "missing": [records],
             "ambiguous": [records], "copied": [(src, dst)], "plan": [rows],
             "updated": markers rewritten}
        """
        deps = cls._resolve(objects, maps=maps)
        cls.keep_sources(deps, mode)
        plan = FileDependencies.relocate(
            deps,
            dest_dir,
            source_dir=source_dir,
            mode=mode,
            dry_run=dry_run,
            find_files=cls.HOST.find_files,
            copy=cls.HOST.copy_files,
        )
        result: Dict[str, Any] = dict(
            plan,
            missing=[cls._as_lightmap(d) for d in plan["missing"]],
            ambiguous=[cls._as_lightmap(d) for d in plan["ambiguous"]],
            updated=0,
        )
        if dry_run:
            return result
        landed = [dst for _src, dst in plan["copied"]] + list(plan["in_place"])
        if landed:
            result["updated"] = cls.repath_lightmaps(cls.landed_dirs(landed), objects)
        return result

    @classmethod
    def keep_sources(cls, deps: List[Dict[str, Any]], mode: str) -> List[str]:
        """Mark the records a MOVE must copy instead (``keep_source``), and say so.

        A map another scene reads (:attr:`FOREIGN` in :meth:`claims`: a Save As source's,
        another file's objects'): only this scene's records follow a file, so moving it would
        leave that scene unlit. Returns their names."""
        if mode != "move":
            return []
        kept = FileDependencies.keep_read_elsewhere(deps, cls.claims(), cls.FOREIGN)
        if kept:
            cls.logger.info(
                "Copied, not moved -- another scene reads them: %s", ", ".join(sorted(kept))
            )
        return kept

    @staticmethod
    def landed_dirs(paths: Iterable[str]) -> Dict[str, str]:
        """``{lower-case map name: its folder}`` for maps now at *paths* -- what
        :meth:`repath_lightmaps` takes after a Collect, each map at its OWN folder (one kept
        apart from a namesake sits a level down)."""
        return {
            os.path.basename(p).lower(): FileUtils.format_path(os.path.dirname(p)) for p in paths
        }

    @classmethod
    def repath_lightmaps(
        cls,
        dirs_by_map: Mapping[str, str],
        objects: Optional[Iterable[Any]] = None,
        relative: bool = True,
    ) -> int:
        """Point every in-scope marker naming a map in *dirs_by_map* at its new folder.

        Keys are lower-case basenames. The manual repath (a texture path editor's Browse for
        File / typed path on a lightmap row) and the last step of :meth:`heal_lightmap_paths`
        and :meth:`relocate_lightmaps`. Files are never touched. The folder is stored -- in this
        scene's private folder record, per map (:meth:`_folder_hints`) -- in its portable
        spelling unless ``relative=False`` -- the Make Paths Absolute case; a LEGACY marker's
        own ``dir`` naming the map is lifted off it on the way. Returns how many markers it
        changed: each that now resolves to a different folder, and each legacy marker rewritten
        without its ``dir``; one already there, in the current shape, is untouched.
        """
        count = 0
        with cls.HOST.undo_step("Repath Lightmaps", own=False):
            hints = cls._folder_hints()
            before = dict(hints)
            modules: _Folders = {}
            for node, info in cls._marker_records(objects):
                name = os.path.basename(str(info.get("map") or ""))
                folder = dirs_by_map.get(name.lower())
                if folder is None:
                    continue
                spelling = cls._spelled_dir(folder, name, relative)
                # As it was before: one map's readers share its entry, and all move.
                current = cls._folder_hint(info, before, node, modules)
                changed = FileUtils.format_path(current) != spelling
                hints[cls._hint_key(name)] = spelling
                if "dir" in info:  # the marker itself is rewritten: a change
                    info.pop("dir")
                    cls._write_marker(cls._holder(node), info)
                    changed = True
                count += changed
            # The probe has no marker and no objects: it follows when its file is named,
            # whatever the scope.
            probe = cls.probe()
            name = os.path.basename(str(probe["map"])) if probe else ""
            folder = dirs_by_map.get(name.lower()) if name else None
            if folder is not None:
                spelling = cls._spelled_dir(folder, name, relative)
                current = hints.get(cls._hint_key(name), "")
                count += FileUtils.format_path(current) != spelling
                hints[cls._hint_key(name)] = spelling
            if hints != before:
                cls._save_folder_hints(hints)
            if count:
                cls._publish()
        return count

    @classmethod
    def rename_lightmap(cls, old_name: str, new_name: str) -> int:
        """Re-stamp every record naming map *old_name* with *new_name*.

        A lightmap is bound by its file NAME: the markers (``info["map"]``), this scene's
        folder and writer records (keyed by the lower-case name), the bake baseline's entries
        (:meth:`bake_state`), the reflection probe's record and the manifest the deliverable
        ships all name it, so a file renamed on disk read as a missing lightmap -- and a
        baseline left naming the old file refused the next re-bake in place ("recorded against
        another map"). The rename follows the file -- which the caller renames; files are never
        touched here. Matched case-insensitively, scene-wide (a map is one file whoever reads
        it). One undo step.

        Parameters:
            old_name: The map's file name (or path) as the records name it.
            new_name: Its new file name (or path; only the name is kept).

        Returns:
            How many records now name *new_name*: the markers, plus one for the probe.

        Raises:
            ValueError: A marker that names the map cannot be written here
                (``LightmapHost.referenced``); nothing is re-stamped.
        """
        old_key = cls._hint_key(old_name)
        new_name = os.path.basename(str(new_name or ""))
        if not old_key or not new_name or os.path.basename(str(old_name)) == new_name:
            return 0
        named = [
            (node, info)
            for node, info in cls._marker_records()
            if cls._hint_key(info.get("map")) == old_key
        ]
        origins = cls.HOST.referenced(node for node, _info in named)
        locked = [cls.HOST.name(node) for node, writable in origins.items() if not writable]
        if locked:
            raise ValueError(
                f"{old_name} is bound by linked object(s) {', '.join(locked)}: "
                "their markers are their library's -- rename it there."
            )
        count = len(named)
        with cls.HOST.undo_step("Rename Lightmap"):
            for node, info in named:
                info["map"] = new_name
                cls._write_marker(cls._holder(node), info)
            store = cls._data_nodes()
            probe = SceneRecords.LIGHTMAP_PROBE.load(store, None)
            if isinstance(probe, dict) and cls._hint_key(probe.get("map")) == old_key:
                probe["map"] = new_name
                SceneRecords.LIGHTMAP_PROBE.save(store, probe)
                count += 1
            new_key = cls._hint_key(new_name)
            for load, save in (
                (cls._folder_hints, cls._save_folder_hints),
                (cls._writers, cls._save_writers),
            ):
                record = load()
                if old_key in record:
                    record[new_key] = record.pop(old_key)
                    save(record)
            state = cls.bake_state()
            entries = [e for e in state["objects"].values() if e["map"] == old_key]
            for entry in entries:
                entry["map"] = new_key
            if entries:
                SceneRecords.LIGHTMAP_BAKE_STATE.save(store, BakeBaseline.encode(state))
            if count:
                cls._publish()
        return count

    @classmethod
    def fork_lightmap(cls, old_name: str, new_name: str) -> int:
        """Make *new_name* -- this scene's copy of a map another scene file wrote
        (:meth:`foreign_writer`) -- the map its readers here read.

        :meth:`rename_lightmap`'s re-stamp, except that *old_name* keeps its writer entry: its
        source still reads it, and :meth:`claims` keeps this scene off it. *new_name* is this
        scene's (``SceneStoreBase.writer_stamp``). How a Save As copy's first re-bake writes
        into its source's atlas without touching it.

        Returns:
            :meth:`rename_lightmap`'s count.
        """
        old_key, new_key = cls._hint_key(old_name), cls._hint_key(new_name)
        writer = cls._writers().get(old_key)
        count = cls.rename_lightmap(old_name, new_name)
        writers = cls._writers()
        if writer:
            writers[old_key] = writer
        writers[new_key] = cls._data_nodes().writer_stamp()
        cls._save_writers(writers)
        return count

    # ------------------------------------------------------------------
    # Transfer
    # ------------------------------------------------------------------

    @classmethod
    def transfer_lightmaps(
        cls,
        targets: Any,
        source: Any,
        *,
        output_dir: Optional[str] = None,
        output_name: Optional[str] = None,
        size: Optional[int] = None,
        supersample: int = 2,
        padding: int = -1,
    ) -> Dict[str, Dict[str, str]]:
        """Carry each source mesh's committed lightmap onto its paired target.

        A lightmap is not a material map, so the host's ``TextureTransfer.transfer`` never
        sees it: it is a separate HDR the engine composites over the material, laid out in the
        object's own lightmap UV set and bound per object by its marker (:meth:`commit`). It
        travels pair by pair, paired as that transfer pairs them (matching leaf name, else
        order; identical topology required). It lives here, not on the transfer: the pass needs
        these records.

        * **Rebound** -- the target's lightmap layout IS the source's: the target is bound to
          the same map and atlas rect. Nothing is resampled or written, and a shared atlas
          stays shared.
        * **Resampled** -- the layouts differ: the source's texels, read through its rect, are
          re-mapped into the target's layout and written as a half-float EXR,
          ``<output_name>_Lightmap.exr`` (several targets append each one's name; without
          *output_name*, the target's name): :meth:`UvTransfer.resample_lightmaps`.

        Either way the target is committed (:meth:`commit`) with the source's intensity, so the
        export manifest carries it, and takes its source's place in the bake baseline
        (:meth:`bake_state`): baked when and under the lighting its source was -- in its source's
        cell, when rebound. A target with no lightmap UV set is GIVEN the source's: the pair
        shares topology, so that layout fits it loop for loop, and the lightmap is then rebound
        -- where a fresh projection would force a lossy resample into a layout the source was
        never lit through. Its other UV sets are never written. A source with no committed
        lightmap is skipped quietly; one whose map or lightmap UV set is gone, with a warning.

        Parameters:
            targets: Target mesh(es).
            source: Source mesh(es) -- the meshes whose lightmaps travel.
            output_dir: Where resampled maps go; as the texture transfer's.
            output_name: Base name for resampled maps (see above).
            size: Resampled map resolution; default = the texels the object owned in its source
                map (see ``UvTransfer.remap_lightmap``).
            supersample / padding: As the texture transfer's.

        Returns:
            ``{target: {"path": lightmap path, "how": "rebound" | "resampled"}}`` for each
            target now carrying its source's lightmap.

        Raises:
            ValueError: No targets or sources, or a pair whose topology differs.
        """
        try:
            import numpy  # noqa: F401 -- the resample's array math
        except ImportError:
            raise RuntimeError("numpy is required") from None
        from pythontk.geo_utils.uv.transfer import UvTransfer

        host, transfer = cls.HOST, cls.HOST.transfer()
        targets = cls._meshes(targets)
        sources = cls._meshes(source) if source is not None else []
        if not targets:
            raise ValueError("no target meshes")
        if not sources:
            raise ValueError("a lightmap travels between meshes: name the source(s)")
        if len(sources) > len(targets):
            # Each source's lightmap is its own object's lighting, bound per object --
            # several cannot become one without a re-bake.
            raise ValueError(
                "a lightmap travels one mesh to one mesh; a target joined "
                "from several sources needs its own (Lightmap Baker)"
            )

        # ---- plan: what each pair carries, before anything is written ----
        checked: List[Tuple[Any, Any, Dict[str, Any], str]] = []
        for tgt, src in transfer.pair_sources(targets, sources).items():
            info = cls.lightmap_info(src)
            label = cls._label(tgt)
            if not info:
                continue
            if not info.get("path"):
                cls.logger.warning(
                    f"{label}: the source's lightmap {info['map']!r} is not on "
                    "disk; skipped. Repair its path first (Texture Path Editor)."
                )
                continue
            ok, why = transfer.topology_matches(tgt, src)
            if not ok:
                raise ValueError(f"{host.name(tgt)} / {host.name(src)}: topology differs ({why})")
            if not transfer.positions_match(tgt, src):
                # Carried anyway -- asked for -- but a lightmap is the light AT the source's
                # place, so a copy standing elsewhere is lit wrong.
                cls.logger.warning(
                    f"{label}: target and source stand in different places; it "
                    "now carries the lighting baked where the source stands."
                )
            uv_set = info.get("uv_set")
            if uv_set not in (host.uv_sets(src) or ()):
                uv_set = host.lightmap_set(src)
            if not uv_set:
                cls.logger.warning(
                    f"{label}: the source's lightmap UV set is gone; skipped. "
                    "Re-bake the source first (Lightmap Baker)."
                )
                continue
            checked.append((tgt, src, info, uv_set))

        # ---- a target without lightmap UVs takes the source's layout ------
        # Only now, every pair having passed its checks: a run that raises writes nothing.
        plan: List[Dict[str, Any]] = []
        for tgt, src, info, s_set in checked:
            label = cls._label(tgt)
            t_set = host.lightmap_set(tgt)
            if not t_set:
                t_set = host.give_layout(src, s_set, tgt)
                if not t_set:
                    cls.logger.warning(
                        f"{label}: could not be given the source's lightmap UVs; skipped."
                    )
                    continue
                cls.logger.info(
                    f"{label}: no lightmap UV set -- given the source's ({s_set} -> {t_set})."
                )
            corr = transfer.correspondence(tgt, src, source_uv_set=s_set, target_uv_set=t_set)
            if corr["dropped"]:
                cls.logger.warning(
                    f"{label}: {corr['dropped']} triangle(s) have no lightmap UVs "
                    "in one of the two sets and were skipped."
                )
            plan.append(
                {
                    "owner": host.name(tgt),
                    "source": host.name(src),
                    "name": label,
                    "path": info["path"],
                    "scale_offset": info["scaleOffset"],
                    "intensity": float(info.get("intensity", 1.0)),
                    "src": corr["src_tris"],
                    "dst": corr["dst_tris"],
                }
            )

        # ---- resample the pairs whose layouts differ -----------------------
        # Resolved only when something is written: the default output folder and the claims
        # scan cost nothing a pure rebind needs. Written to the session until the scene is
        # saved (_stage); the names, which claims alone decide, are the folder's own.
        resample = [j for j in plan if not UvTransfer.layouts_match(j["src"], j["dst"])]
        written = (
            UvTransfer.resample_lightmaps(
                resample,
                output_dir=cls._pending().folder(transfer.resolve_output_dir(output_dir)),
                read=host.read_map,
                write=host.write_map,
                output_name=output_name,
                claims=cls.claims(),
                size=size,
                supersample=supersample,
                padding=padding,
                log=cls.logger.info,
            )
            if resample
            else {}
        )

        # ---- bind: one commit per (intensity, written) group ---------------
        groups: Dict[Tuple[float, bool], Tuple[Dict[str, str], Dict[str, Any]]] = {}
        for job in plan:
            name, fresh = job["owner"], job["owner"] in written
            mapping, rects = groups.setdefault((job["intensity"], fresh), ({}, {}))
            mapping[name] = written[name] if fresh else job["path"]
            if not fresh:
                rects[name] = job["scale_offset"]
        results: Dict[str, Dict[str, str]] = {}
        for (intensity, fresh), (mapping, rects) in groups.items():
            recorded = cls.commit(mapping, rects, intensity=intensity, written=fresh)
            how = "resampled" if fresh else "rebound"
            results.update({name: {"path": path, "how": how} for name, path in recorded.items()})
        # The bake baseline: a target's map was baked when its source's was.
        cls._inherit_bake_state(
            {
                job["owner"]: (job["source"], job["owner"] not in written)
                for job in plan
                if job["owner"] in results
            }
        )
        return results


class LightmapRowsMixin:
    """The lightmap half of a texture path editor: its rows with no texture node behind them.

    A committed lightmap is referenced by a bake marker (its file name and the folder it was
    baked into), never by a texture node, so every command on nodes was blind to it: a
    migration that copied every texture left the EXRs behind and the export shipped unlit. The
    records are :class:`LightmapRecordsBase`'s (list, heal, relocate and repoint); an editor
    shows them as rows, and this hands what a person does to one back to them.

    The editor adds ``_lightmap_records()`` (its host's ``LightmapRecords``, imported on use)
    and ``_log(message, level)``.
    """

    @staticmethod
    def _lightmap_objects(lightmaps: Iterable[Mapping[str, Any]]) -> List[str]:
        """The objects the rows *lightmaps* name -- the records' scope argument."""
        return list(dict.fromkeys(o for dep in lightmaps for o in (dep.get("objects") or [])))

    def _lightmap_entries(
        self, lightmaps: Sequence[Mapping[str, Any]], source_dir: str, dest_dir: str, mode: str
    ) -> List[Dict[str, Any]]:
        """The rows *lightmaps* as a Collect plans them beside the textures: the records' own
        dry Collect (:meth:`LightmapRecordsBase.relocate_lightmaps`: their search under
        *source_dir*, the maps a move must keep). A row IS its file, so the file names scope
        it: the reflection probe's row names no object at all."""
        if not lightmaps:
            return []
        planned = self._lightmap_records().relocate_lightmaps(
            dest_dir,
            source_dir=source_dir,
            mode=mode,
            maps=list(dict.fromkeys(dep["map"] for dep in lightmaps)),
            dry_run=True,
        )
        return [dict(row, kind="lightmap") for row in planned["plan"]]

    def _repoint_lightmaps(self, rows: Sequence[Mapping[str, Any]]) -> int:
        """Repoint the markers of the landed lightmap *rows*, each map at the folder it landed
        in (:meth:`LightmapRecordsBase.landed_dirs`)."""
        if not rows:
            return 0
        records = self._lightmap_records()
        markers = records.repath_lightmaps(records.landed_dirs(r["destination"] for r in rows))
        self._log(f"{markers} bake marker(s) repointed.", "success")
        return markers

    def normalize_lightmaps(self, lightmaps: Sequence[Mapping[str, Any]], relative: bool) -> int:
        """Re-spell the scoped lightmap markers' folders (Normalize / Make Absolute).

        Files never move: inside the project the recorded folder becomes relative to it
        (*relative*) -- what lets a teammate's copy of the project, mounted on another drive,
        still resolve it -- or is expanded to absolute. A scope with no lightmaps is a silent
        no-op. Returns how many markers changed."""
        if not lightmaps:
            return 0
        try:
            count = self._lightmap_records().normalize_lightmap_paths(
                self._lightmap_objects(lightmaps), relative=relative
            )
        except Exception as e:  # noqa: BLE001 -- the texture half already ran
            self._log(f"Lightmap folders not rewritten: {e}", "warning")
            return 0
        if count:
            self._log(
                f"{count} lightmap marker(s) now record their folder "
                f"{'relative to the project' if relative else 'as an absolute path'}."
            )
        return count

    def repath_lightmap(self, dep: Mapping[str, Any], folder: str) -> bool:
        """Point every marker naming *dep*'s map at *folder*.

        The manual counterpart of Find & Copy's relocation (Browse for File and a typed path on
        a lightmap row): files are not touched, the markers' recorded folder changes and the
        manifest is republished."""
        folder = str(folder or "").replace("\\", "/").rstrip("/")
        if not folder:
            self._log("A lightmap path needs a folder.", "warning")
            return False
        try:
            count = self._lightmap_records().repath_lightmaps(
                {dep["map"].lower(): folder}, dep.get("objects")
            )
        except Exception as e:  # noqa: BLE001
            self._log(f"Failed to repath lightmap {dep['map']}: {e}", "warning")
            return False
        self._log(f"{dep['map']}: lightmap folder -> '{folder}' ({count} marker(s))")
        return True

    def lightmap_revert_scope(
        self, lightmaps: Iterable[Mapping[str, Any]]
    ) -> Tuple[List[str], List[str]]:
        """``(objects, kept)``: the objects reverting the rows *lightmaps* would clear, and
        those it must leave, whose markers are another scene file's
        (``LightmapHost.referenced``)."""
        owners = self._lightmap_objects(lightmaps)
        origins = self._lightmap_records().HOST.referenced(owners)
        kept = [name for name, writable in origins.items() if not writable]
        return [name for name in owners if name not in kept], kept

    def revert_lightmaps(self, objects: Iterable[Any]) -> List[str]:
        """The Lightmap Baker's Revert Selected on *objects*: their markers are cleared and the
        manifest republished, so nothing is left bound to the map (a legacy atlas UV layout is
        restored too); the map stays on disk. One undo step. Returns the objects cleared."""
        return self._lightmap_records().revert(list(objects))
