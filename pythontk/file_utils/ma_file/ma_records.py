# !/usr/bin/python
# coding=utf-8
"""The records a ``.ma`` keeps: its shots, its emissive groups, its sounds.

A scene's records are text on two nodes of it (``ptk.SceneStoreBase``), with part of what they
say held beside them: the keys of a render effect, the tags and the emission of a material, the
switches of a sound. :class:`MaRecords` reads both off the file, as a hand-off's sections.
"""

import json
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Type

from pythontk.audio_utils._audio_utils import AudioUtils
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords, Scope
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.core_utils.engines.shots.shot_model import PureShotsHost, ShotStore
from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer
from pythontk.core_utils.engines.textures.emissive_groups import EmissiveGroupsModel, PureEmissiveGroupsHost
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.ma_file.ma_math import MaCurve
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shaders import MaShaders
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.file_utils.workspace import Workspace


class _Read:
    """What the owners of the records read of the scene."""

    def __init__(self, store: Type["MaRecords"]):
        self.store, self.scene = store, store.scene
        self.text, self.values = store.scene.scene, store.scene.values

    def curve(self, node: MaNode, plug: str) -> Optional[MaNode]:
        """The key curve wired into *plug*."""
        source = self.scene.source(node, plug)
        return source[0] if source and source[0].type.startswith("animCurve") else None

    def keys(self, curve: Optional[MaNode]) -> List[Tuple[float, float, int]]:
        """``[(frame, value, how it leaves the key)]`` of a curve over time."""
        if curve is None or not curve.type.startswith("animCurveT"):
            return []
        held = self.values.curve(curve)
        unit = self.values.shown(curve)
        return [(x * self.values.fps, y / unit, kind) for x, y, kind in zip(held.xs, held.ys, held.kinds_out)]

    def numbers(self, node: MaNode, plug: str) -> List[float]:
        held = self.scene.get(node, plug)
        return [float(v) for v in held] if isinstance(held, (list, tuple)) else [float(held or 0.0)]


class _KeptShots(ShotStore):
    """A store as a file keeps it: no scene is open behind it."""

    @classmethod
    def running_host(cls) -> PureShotsHost:
        return PureShotsHost()


class _Shots(_Read):
    """The shots, with the ledger of their keys, the render effects' channels and the sounds."""

    #: A render effect's attributes: each is a record whether it is keyed or not.
    EFFECTS = frozenset(("opacity", "highlight", *(f"highlightColor{stop}{c}" for stop in ("", "Dim") for c in "RGB")))
    NUMBERS = frozenset(("Double", "Float", "Int", "Long", "Short", "Byte", "Boolean", "enum", "distance", "angle", "time"))
    WORDS = {MaCurve.STEP: "step", MaCurve.STEP_NEXT: "step", MaCurve.LINEAR: "linear"}
    TRACK = "audio_clip_"
    HOPS = 3  # how many nodes a curve may pass on the way to what it moves

    def transfer_out(self, ctx: Any) -> Optional[Dict[str, Any]]:
        data = SceneRecords.SHOT_STORE.load(self.store)
        kept = _KeptShots.from_dict(data) if data else _KeptShots()
        kept.rescale_to_fps(self.values.fps)  # the frames its keys are told in
        return ShotTransfer.encode(
            kept.to_dict(),
            spell=ctx.rename,
            curve_ref=self._moved_by,
            objects=ctx.objects,
            channels=self.channels(),
            audio=self.sounds(),
        )

    def _moved_by(self, name: str) -> Optional[Tuple[str, str]]:
        """``(the path of what curve *name* moves, the attribute)``."""
        at = next(iter(self.text.find(name)), None)
        for _hop in range(self.HOPS) if at is not None else ():
            end = next((end for ends in at.outs.values() for end in ends), None)
            if end is None:
                return None
            at = self.text.nodes[end[0]]
            if self.text.is_a(at, "dagNode"):
                return self.scene.path(at), end[1]
        return None

    def channels(self) -> Dict[str, Dict[str, Dict[str, Any]]]:
        """``{path: {attribute: {"value", "keys": [[frame, value, word]]}}}`` of every render
        effect, and of every other number a person gave a transform and keyed."""
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for node in self.text.nodes.values():
            if not node.added or not self.text.is_a(node, "transform"):
                continue
            for name, row in node.added.items():
                if row[1] not in self.NUMBERS:
                    continue
                curve = self.curve(node, name)
                if curve is None and name not in self.EFFECTS:
                    continue
                keys = [[x, y, self.WORDS.get(kind, "smooth")] for x, y, kind in self.keys(curve)]
                out.setdefault(self.scene.path(node), {})[name] = {"value": self.numbers(node, name)[0], "keys": keys}
        return out

    def sounds(self) -> List[Dict[str, Any]]:
        """Every span a track of the scene sounds for, in order."""
        carrier = self.store.carrier(Scope.PRIVATE)
        files = SceneRecords.AUDIO_FILE_MAP.load(self.store, {}) or {}
        root, rate, out = self.store.project_root() or "", self.values.fps, []
        project = Workspace.for_scene(self.store.scene_path())
        caches = [project.cache_dir("audio")] if project is not None else []
        for name in sorted(carrier.added) if carrier is not None else ():
            track = name[len(self.TRACK) :] if name.startswith(self.TRACK) else ""
            path = files.get(track)
            if not track or not isinstance(path, str):
                continue
            path = FileUtils.resolve_portable_path(path, root)
            long = None
            for start, stop in AudioUtils.spans([(x, y) for x, y, _kind in self.keys(self.curve(carrier, name))]):
                if stop is None:
                    long = AudioUtils.clip_frames(path, rate, caches)[0] if long is None else long
                    stop = start + long
                out.append({"name": track, "file": path, "start": start, "end": stop, "offset": 0.0})
        return sorted(out, key=lambda sound: sound["start"])


class _Glow(_Read, PureEmissiveGroupsHost):
    """What the emissive groups' materials hold, read for ``EmissiveGroupsModel.transfer_out``."""

    GROUP, BASE, STRENGTH = "emissiveGroup", "emissiveGroupBase", "emissiveGroupStrength"
    COLOR, STATES = "emissiveGroupColour", "emissiveGroupStates"
    #: What a Lambert, a Blinn or a Phong glows by.
    GLOW = "incandescence"

    def _one(self, name: str) -> Optional[MaNode]:
        return next(iter(self.text.find(name)), None)

    def copies(self) -> Dict[str, Dict[str, Any]]:
        out = {}
        for node in self.text.nodes.values():
            if self.GROUP in node.added:
                base = self.values.source(node, self.BASE)
                out[node.name] = {
                    "group": self.values.get(node, self.GROUP) or "",
                    "base": base[0].name if base else None,
                    "strength": self.numbers(node, self.STRENGTH)[0],
                }
        return out

    def material_faces(self, material: str) -> Dict[str, List[int]]:
        return {path: [0] for path, worn in self.store.worn.items() if material in worn}

    def _weight(self, node: MaNode) -> Optional[str]:
        return MaShaders.EMISSION_WEIGHT_ATTRS.get(node.type)

    def _lead(self, node: MaNode) -> Optional[Tuple[str, float]]:
        """``(the plug the weight is read off, what it is there at 1)``."""
        weight = self._weight(node)
        if weight:
            return weight, 1.0
        if not self.text.row(node, self.GLOW):
            return None
        full = self.numbers(node, self.COLOR if self.COLOR in node.added else self.GLOW)
        best = max(range(3), key=lambda i: full[i])
        return (f"{self.GLOW}{'RGB'[best]}", full[best]) if full[best] > 0.0 else None

    def _weight_keys(self, material: str) -> Tuple[List[Tuple[float, float, int]], float]:
        node = self._one(material)
        lead = self._lead(node) if node else None
        return (self.keys(self.curve(node, lead[0])), lead[1]) if lead else ([], 1.0)

    def emission_keys(self, material: str) -> List[Tuple[float, float]]:
        keys, full = self._weight_keys(material)
        return [(x, y / full) for x, y, _kind in keys]

    def stepped_emission_frames(self, material: str) -> List[float]:
        return [x for x, _y, kind in self._weight_keys(material)[0] if kind in (MaCurve.STEP, MaCurve.STEP_NEXT)]

    def emission_states(self, material: str) -> Dict[str, Any]:
        node = self._one(material)
        try:
            found = json.loads(self.values.get(node, self.STATES) or "{}") if node and self.STATES in node.added else {}
        except ValueError:
            return {}
        return found if isinstance(found, dict) else {}

    # ------------------------------------------------------------------ the tint
    def _tinted(self, node: MaNode) -> List[str]:
        """The three plugs a tint multiplies."""
        attr = MaShaders.constant_attr(node.type, "emission") if self._weight(node) else None
        kids = self.text.children_of(node, attr) if attr and self.text.row(node, attr) else ()
        return list(kids) if len(kids) == 3 else []

    def _plain(self, node: MaNode) -> List[float]:
        """What a tint multiplies."""
        if self.COLOR in node.added:
            return self.numbers(node, self.COLOR)
        return [self.numbers(node, plug)[0] for plug in self._tinted(node)]

    def _mapped(self, node: MaNode, plug: str) -> bool:
        source = self.values.source(node, plug)
        while source and source[0].type == "unitConversion":
            source = self.values.source(source[0], "input")
        return bool(source) and not source[0].type.startswith("animCurve")

    def tint_refusal(self, material: str) -> Optional[str]:
        node = self._one(material)
        plugs = self._tinted(node) if node else []
        if not plugs:
            return "it has no emission color to tint"
        slot = MaShaders.get_attr(node.type, "emission")
        held = [MaShaders.constant_attr(node.type, "emission"), *([slot[0]] if slot else [])]
        if any(self._mapped(node, plug) for plug in (*held, *plugs)):
            return "its emission color is a map"
        return "its emission color has a black channel" if min(self._plain(node)) <= 0.0 else None

    @staticmethod
    def _over(values: Sequence[float], full: Sequence[float]) -> List[float]:
        return [v / f if f > 1e-9 else 1.0 for v, f in zip(values, full)]

    def emission_tint(self, material: str) -> List[float]:
        node = self._one(material)
        return self._over([self.numbers(node, plug)[0] for plug in self._tinted(node)], self._plain(node))

    def emission_tint_keys(self, material: str) -> List[Tuple[float, List[float], bool]]:
        node = self._one(material)
        curves = [self.curve(node, plug) for plug in self._tinted(node)]
        rows = [self.keys(curve) for curve in curves]
        leads = next((row for row in rows if row), [])
        holds = {x for x, _y, kind in leads if kind in (MaCurve.STEP, MaCurve.STEP_NEXT)}
        full, now = self._plain(node), [self.numbers(node, plug)[0] for plug in self._tinted(node)]
        out = []
        for frame in sorted({x for row in rows for x, _y, _kind in row}):
            at = frame / self.values.fps
            values = [self.values.curve(curve).at(at) if row else value for curve, row, value in zip(curves, rows, now)]
            out.append((frame, self._over(values, full), frame in holds))
        return out


class _Groups(EmissiveGroupsModel):
    """The emissive groups of one file (:attr:`HOST`, its :class:`_Glow`)."""


class MaRecords(SceneStoreBase):
    """The records of one ``.ma``, a store that is only read.

    Example:
        >>> store = MaRecords.of(MaTextScene(MaText.load(path)), path)
        >>> store.transfer_sections(spell, paths)  # {"shots": ..., "records": ...}
    """

    scene: MaTextScene
    path: str = ""
    #: ``{a transform's path: the materials it wears}``.
    worn: Dict[str, Iterable[str]] = {}

    @classmethod
    def of(cls, scene: MaTextScene, path: str, worn: Optional[Dict[str, Iterable[str]]] = None) -> Type["MaRecords"]:
        """The store of *scene*, the file at *path*."""
        return type(cls.__name__, (cls,), {"scene": scene, "path": path, "worn": worn or {}})

    @classmethod
    def carrier(cls, scope: Scope) -> Optional[MaNode]:
        """The node that keeps the records of *scope*."""
        return next(iter(cls.scene.named(cls.name(scope))), None)

    @classmethod
    def read(cls, scope: Scope, key: str) -> Optional[str]:
        node = cls.carrier(scope)
        value = cls.scene.values.stored(node, key) if node is not None and key in node.added else None
        return value if isinstance(value, str) and value else None

    @classmethod
    def values(cls, scope: Scope) -> Dict[str, Any]:
        node = cls.carrier(scope)
        return {key: cls.read(scope, key) for key in node.added} if node is not None else {}

    @classmethod
    def own(cls) -> Dict[str, str]:
        """``{key: its text}`` of each record that is this scene's alone, so no hand-off carries
        it: the keys a person parked, an export's baseline, what a light bake last saw. Not the
        sounds' files, which ride the shots."""
        rides = SceneRecords.AUDIO_FILE_MAP.key
        keys = [spec.key for spec in SceneRecords.all() if spec.scope is Scope.PRIVATE and not spec.portable and spec.key != rides]
        return {key: text for key in keys for text in [cls.read(Scope.PRIVATE, key)] if text}

    @classmethod
    def scene_path(cls) -> str:
        return cls.path

    @classmethod
    def flush_owners(cls) -> None:
        """Nothing is waiting to be kept."""

    @classmethod
    def owners(cls) -> Dict[str, Any]:
        glow = type(_Groups.__name__, (_Groups,), {"HOST": _Glow(cls)})
        return {SceneRecords.SHOT_STORE.key: _Shots(cls), SceneRecords.EMISSIVE_REGISTRY.key: glow}


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
