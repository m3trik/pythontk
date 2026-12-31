# !/usr/bin/python
# coding=utf-8
"""What a transfer reads, mesh by mesh: sources paired with targets by topology.

A texture or UV transfer between meshes needs, for each target, the mesh (or
the several meshes it was joined from) whose faces are its own. What makes two
meshes twins, which sources a target takes and how a bare selection reads are
the same in every host and written here, over the arithmetic of
:class:`~pythontk.UvTransfer`; so is what each pair then gives a transfer
(:meth:`MeshPairing.transfer_jobs`). The meshes are the host's:
:class:`MeshPairing` reaches them through :attr:`~MeshPairing.HOST`, a
:class:`MeshPairingHost`.
"""

from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from pythontk.geo_utils.uv.transfer import UvTransfer
from pythontk.iter_utils._iter_utils import IterUtils


@runtime_checkable
class MeshPairingHost(Protocol):
    """What a pairing asks of the host whose meshes it reads. A mesh is
    whatever the host names one by; it must be hashable."""

    #: The host's word for several meshes made one ("combined", "joined").
    JOINED: str

    def topology(self, mesh: Any) -> Tuple[Any, Any, Any]:
        """``(counts, verts, points)`` of *mesh*: corners per face, each
        corner's vertex index (flat, face order), and the ``(n, 3)``
        world-space vertices. Raises ``ValueError`` for what is no mesh."""

    def face_count(self, mesh: Any) -> int:
        """How many faces *mesh* has."""

    def label(self, mesh: Any) -> str:
        """*mesh*'s own name, for a message."""

    def pair_by_name(self, targets: Sequence, sources: Sequence) -> Dict[Any, Any]:
        """Target -> source, one to one, by the host's names; what no name
        settles goes by order. Raises ``ValueError`` when the two cannot
        pair."""

    def mesh(self, given: Any) -> Any:
        """The mesh a caller's *given* names. Raises ``ValueError`` for none."""

    def correspondence(
        self,
        target: Any,
        source: Any,
        *,
        source_uv_set: Optional[str] = None,
        target_uv_set: Optional[str] = None,
    ) -> Dict[str, Any]:
        """The triangles of *target* in both layouts: ``src_tris`` and
        ``dst_tris``, ``(n, 3, 2)`` each, the face each is of (``faces``), how
        many have no UVs in one of them (``dropped``) and the ``target_uv_set``
        read. *source* may be several meshes (:meth:`MeshPairing.pair_sources`),
        or ``None``: *target*'s own other UV set."""

    def face_materials(self, mesh: Any) -> Tuple[List[Any], Any]:
        """``(materials, each face's index among them, -1 for none)`` of *mesh*,
        which may be several. A material is its name, or has one (``name``)."""

    def source_spec(self, material: Any) -> Dict[str, Any]:
        """What a transfer reads of *material* (one of
        :meth:`~pythontk.UvTransfer.transfer_materials`'s ``sources``)."""


class PureMeshPairingHost:
    """The :class:`MeshPairingHost` with no scene: it has no mesh to read, and
    pairs by order alone."""

    JOINED = "combined"

    def topology(self, mesh: Any) -> Tuple[Any, Any, Any]:
        raise ValueError(f"No scene to read {mesh!r} in.")

    def face_count(self, mesh: Any) -> int:
        return 0

    def label(self, mesh: Any) -> str:
        return str(mesh)

    def pair_by_name(self, targets: Sequence, sources: Sequence) -> Dict[Any, Any]:
        if len(targets) != len(sources):
            raise ValueError(
                f"cannot pair {len(targets)} target(s) with {len(sources)} source(s)"
            )
        return dict(zip(targets, sources))

    def mesh(self, given: Any) -> Any:
        return given

    def correspondence(self, target: Any, source: Any, **_uv_sets) -> Dict[str, Any]:
        raise ValueError(f"No scene to read {target!r} in.")

    def face_materials(self, mesh: Any) -> Tuple[List[Any], Any]:
        raise ValueError(f"No scene to read {mesh!r} in.")

    def source_spec(self, material: Any) -> Dict[str, Any]:
        return {"name": str(material), "maps": {}}


class MeshPairing:
    """Meshes told apart and paired by their topology (see the module
    docstring). A host library's ``TextureTransfer`` binds :attr:`HOST`.

    Where a mesh is asked for, a tuple of meshes stands for the one mesh they
    join into, in that order.
    """

    HOST: MeshPairingHost = PureMeshPairingHost()

    @staticmethod
    def _parts(mesh) -> list:
        """*mesh* as its parts: a tuple / list is several meshes that together
        form ONE mesh, in concatenation order (see :meth:`pair_sources`)."""
        return list(mesh) if isinstance(mesh, (list, tuple)) else [mesh]

    @classmethod
    def _topology(cls, mesh) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(counts, verts, world points)`` of *mesh*, or of its parts joined
        end to end (each part's vertex indices offset by those before it)."""
        counts, verts, points = [], [], []
        for part in cls._parts(mesh):
            c, v, p = cls.HOST.topology(part)
            counts.append(np.asarray(c, dtype=np.int64))
            verts.append(np.asarray(v, dtype=np.int64) + sum(map(len, points)))
            points.append(p)
        return np.concatenate(counts), np.concatenate(verts), np.concatenate(points)

    @classmethod
    def topology_matches(cls, a, b) -> Tuple[bool, str]:
        """``(ok, why)``: the same polygon vertex lists on both meshes, else
        the first thing that differs."""
        ca, va, pa = cls._topology(a)
        cb, vb, pb = cls._topology(b)
        if len(ca) != len(cb) or len(pa) != len(pb):
            return False, f"{len(ca)} faces / {len(pa)} verts vs {len(cb)} / {len(pb)}"
        if len(va) != len(vb):
            return False, f"face-corner counts differ ({len(va)} vs {len(vb)})"
        if not np.array_equal(ca, cb):
            return False, "per-face vertex counts differ"
        if not np.array_equal(va, vb):
            return False, "face vertex order differs"
        return True, ""

    @classmethod
    def positions_match(
        cls, a, b, tolerance: float = UvTransfer.POSITION_TOLERANCE
    ) -> bool:
        """World-space vertices coincide, within *tolerance*."""
        pa, pb = cls._topology(a)[2], cls._topology(b)[2]
        return pa.shape == pb.shape and float(np.abs(pa - pb).max()) <= tolerance

    @classmethod
    def pair_by_name(cls, targets: Sequence, sources: Sequence) -> Dict[Any, Any]:
        """Target -> source, one to one, by the host's names
        (:meth:`MeshPairingHost.pair_by_name`)."""
        return cls.HOST.pair_by_name(targets, sources)

    @classmethod
    def pair_sources(cls, targets: Sequence, sources: Sequence) -> Dict[Any, Any]:
        """Target -> its source: one mesh, or the TUPLE it was joined from.

        * **One source** feeds every target (re-unwrapped copies of one mesh).
        * **As many sources as targets** (or fewer) pair one to one,
          :meth:`pair_by_name`.
        * **More sources than targets** means a target was joined from several:
          each target takes the sources whose topologies, joined in some order,
          are exactly its own (:meth:`pythontk.UvTransfer.concatenation_order`:
          positions tell identical pieces apart), as a tuple in that order.
          Sources no target was built from are left out.

        Raises:
            ValueError: A target no ordering of the remaining sources builds.
        """
        if len(sources) == 1:
            return {t: sources[0] for t in targets}
        if len(sources) <= len(targets):
            return cls.pair_by_name(targets, sources)
        topologies = [cls._topology(s) for s in sources]
        free = list(range(len(sources)))
        pairs: Dict[Any, Any] = {}
        for target in targets:
            order = UvTransfer.concatenation_order(
                cls._topology(target), [topologies[i] for i in free]
            )
            if order is None:
                joined = cls.HOST.JOINED
                raise ValueError(
                    f"{cls.HOST.label(target)}: no combination of the {len(free)} "
                    f"source(s) has its topology -- a {joined} target must be its "
                    f"sources {joined}, faces unedited"
                )
            picked = [free[i] for i in order]
            pairs[target] = (
                sources[picked[0]]
                if len(picked) == 1
                else tuple(sources[i] for i in picked)
            )
            free = [i for i in free if i not in picked]
        return pairs

    @classmethod
    def find_combined(cls, meshes: Sequence) -> Optional[Tuple[Any, Tuple]]:
        """The mesh among *meshes* joined from ALL the others, if any.

        Reads a selection without being told which mesh is which
        (:meth:`pythontk.UvTransfer.find_combined`): face counts first, and a
        full topology read only when they allow a joined mesh. Needs three or
        more meshes: of two copies, neither is more "joined" than the other.

        Returns:
            ``(target, sources in the order they were joined)``, or ``None``.
        """
        meshes = list(meshes)
        found = UvTransfer.find_combined(
            [cls.HOST.face_count(m) for m in meshes],
            lambda i: cls._topology(meshes[i]),
        )
        if found is None:
            return None
        target, order = found
        return meshes[target], tuple(meshes[i] for i in order)

    @classmethod
    def auto_source(cls, meshes: Sequence, stored: Sequence = ()) -> Tuple[str, Any]:
        """Source: Auto's reading of a selection's *meshes*: ``(mode, target)``.

        ``"last"`` with the mesh joined from all the others (three or more:
        :meth:`find_combined`) as the target; ``"stored"`` when the live
        *stored* source meshes, none of them selected, pair with the selection
        at matching topology; ``"uvset"`` for one mesh (its textures move
        between its own UV sets); else ``"first"``. *target* is ``None``
        unless the mode is ``"last"``.
        """
        if len(meshes) >= 3:
            try:
                found = cls.find_combined(meshes)
            except ValueError:
                found = None
            if found:
                return "last", found[0]
        if stored and meshes and not set(stored) & set(meshes):
            try:
                pairs = cls.pair_sources(list(meshes), list(stored))
                if all(cls.topology_matches(t, s)[0] for t, s in pairs.items()):
                    return "stored", None
            except ValueError:
                pass
        return ("uvset" if len(meshes) == 1 else "first"), None

    @classmethod
    def transfer_jobs(
        cls,
        targets,
        source=None,
        *,
        source_uv_set: Optional[str] = None,
        target_uv_set: Optional[str] = None,
        assign: bool = False,
        assign_from: str = "target",
        log: Optional[Callable[[str], None]] = None,
        warn: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """What a transfer onto *targets* paints, read off the meshes: the jobs
        of :meth:`pythontk.UvTransfer.layout_jobs`, each with the UV set its maps
        are written for by target (``uv_sets``) and ``(target, the material it
        wears there)`` for ``members``.

        The unit of a transfer is a LAYOUT, which ``layout_jobs`` groups the
        targets into by overlap. Where a target stands never enters it: the
        correspondence is topological and the maps are read through the UV
        layouts alone, a normal map's XY included.

        Parameters:
            targets: The mesh(es) that receive.
            source: The mesh(es) that give, paired by :meth:`pair_sources`;
                ``None`` moves each target's textures between its own UV sets.
            source_uv_set / target_uv_set: The sets read; the host's own choice
                by default.
            assign / assign_from: As the transfer takes them. Assigned in place,
                each output is ONE material's, so the materials it re-uses keep
                their own texture sets.
            log / warn: Told how the layouts came out; told what is left out.

        Raises:
            ValueError: No target, one whose source differs from it, or nothing
                a target's face could read.
        """
        warn = warn or (lambda _text: None)
        label = cls.HOST.label
        targets = [cls.HOST.mesh(t) for t in IterUtils.make_iterable(targets)]
        if not targets:
            raise ValueError("no target meshes")
        sources = (
            [] if source is None else [cls.HOST.mesh(s) for s in IterUtils.make_iterable(source)]
        )
        pairs = cls.pair_sources(targets, sources) if sources else dict.fromkeys(targets)
        read = {s for given in pairs.values() if given is not None for s in cls._parts(given)}
        unused = sorted(label(s) for s in sources if s not in read)
        if unused:
            warn(
                f"{len(unused)} source(s) are part of no target and were not "
                "read: " + ", ".join(unused)
            )
        parts: List[Dict[str, Any]] = []
        worn: List[Any] = []  # the source materials, in the order they are met
        uv_sets: Dict[Any, str] = {}
        for target, given in pairs.items():
            if given is not None:
                ok, why = cls.topology_matches(target, given)
                if not ok:
                    names = " + ".join(map(label, cls._parts(given)))
                    raise ValueError(f"{label(target)} / {names}: topology differs ({why})")
            read_as = cls.HOST.correspondence(
                target, given, source_uv_set=source_uv_set, target_uv_set=target_uv_set
            )
            if read_as["dropped"]:
                warn(
                    f"{label(target)}: {read_as['dropped']} triangle(s) "
                    "have no UVs in one of the two sets and were skipped."
                )
            uv_sets[target] = read_as["target_uv_set"]
            faces = read_as["faces"]
            mine, my_faces = cls.HOST.face_materials(target)
            theirs, their_faces = cls.HOST.face_materials(target if given is None else given)
            worn += [m for m in theirs if m not in worn]
            # The last place is what -1 reads: a face that wears nothing gives nothing.
            ids = np.array([worn.index(m) for m in theirs] + [-1], dtype=np.int64)
            gives = ids[their_faces[faces]]
            # A target's face that wears nothing (-1) still receives: where texels go
            # is the layout's business, not the material's.
            for i in np.unique(my_faces[faces]).tolist():
                pick = (my_faces[faces] == i) & (gives >= 0)
                if not pick.any():
                    continue
                material = mine[i] if i >= 0 else None
                parts.append(
                    {
                        "material": getattr(material, "name", material),
                        "uv_set": uv_sets[target],
                        "src": read_as["src_tris"][pick],
                        "dst": read_as["dst_tris"][pick],
                        "ids": gives[pick],
                        "members": [(target, material)],
                    }
                )
        if not parts:
            raise ValueError(
                "nothing to transfer: no UV-mapped target face reads a shaded source face"
            )
        jobs = UvTransfer.layout_jobs(
            parts,
            [cls.HOST.source_spec(m) for m in worn],
            per_material=assign and assign_from == "in_place",
            log=log,
        )
        for job in jobs.values():
            job["uv_sets"] = {target: uv_sets[target] for target, _m in job["members"]}
        return jobs
