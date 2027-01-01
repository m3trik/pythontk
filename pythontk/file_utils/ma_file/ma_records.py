# !/usr/bin/python
# coding=utf-8
"""The records a ``.ma`` keeps: its shots, its emissive groups, its sounds.

A scene's records are text on two nodes of it (``ptk.SceneStoreBase``), with part of what they
say held beside them: the keys of a render effect, the tags and the emission of a material, the
switches of a sound. :class:`MaRecords` reads both off the file, as a hand-off's sections, and
states those a sender has of its scene on the same nodes, so the file alone holds them.
"""

import itertools
import json
import os
import re
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Type

from pythontk.audio_utils._audio_utils import AudioUtils
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords, Scope
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.core_utils.engines.shots.shot_model import PureShotsHost, ShotStore
from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer
from pythontk.core_utils.engines.textures.emissive_groups import EmissiveGroupsModel, PureEmissiveGroupsHost
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.ma_file.ma_math import MaCurve
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shaders import MaShaders
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.workspace import Workspace
from pythontk.file_utils.remote_paths import RemotePaths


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
        """``[(frame, value, how it leaves the key)]`` of a curve as the scene plays it: a key a
        frame through the scene's Time Warp, as what it moves arrives keyed (``MaEval.key_curve``);
        none of one that something but the clock tells the time."""
        if curve is None or not self.values.warped(curve):
            return self.stated(curve)
        kinds = {"step": MaCurve.STEP, "linear": MaCurve.LINEAR}
        return [(key.time, key.value, kinds[key.interpolation]) for key in self.scene.key_curve(curve).keys]

    def stated(self, curve: Optional[MaNode]) -> List[Tuple[float, float, int]]:
        """:meth:`keys` where a person set them, whatever the scene's clock runs through."""
        if curve is None or not self.values.in_time(curve):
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

    def transfer_in(self, payload: Dict[str, Any], ctx: Any) -> None:
        """State the ``shots`` section *payload*: the shots on the node Maya keeps them on, each
        sound a track beside them. What plays an attribute is its node's (``MaLanding``)."""
        decoded = ShotTransfer.decode(
            payload,
            resolve=self._path,
            curve_key=lambda path, plug: next((curve.name for node in self.text.find(path) for curve in [self.curve(node, plug)] if curve), None),
            scene_fps=self.values.fps,
            write_audio=self._tracks,
        )
        if decoded.get("shots") or decoded.get("markers"):
            SceneRecords.SHOT_STORE.save(self.store, ShotTransfer.merge_record(None, decoded, ctx) or decoded)

    def _path(self, name: str) -> Optional[str]:
        """The path of the one transform the file names *name*, as Maya lists a member."""
        found = [node for node in self.text.find(name) if self.text.is_a(node, "transform")]
        return self.scene.path(found[0]) if len(found) == 1 else None

    def _tracks(self, clips: Iterable[Dict[str, Any]]) -> None:
        """Each of *clips* as a track: a switch its spans key, the file it plays, and the
        ``audio`` node Maya plays it by, from where it first sounds and as much of the file as it does."""
        files = SceneRecords.AUDIO_FILE_MAP.load(self.store, {}) or {}
        spans: Dict[str, List[Tuple[float, int, str]]] = {}
        here = RemotePaths.of_run().here  # a sound is where it is for the person who asked for this file
        plays = {self.values.stored(node, AudioUtils.NODE_TRACK) for node in self._audio() if AudioUtils.NODE_TRACK in node.added}
        last: Dict[str, Optional[float]] = {}  # {a track: where its last span ends}
        called: Dict[str, str] = {}  # {a track: what the first of its sounds is called}
        parts: Dict[str, Tuple[float, Optional[float]]] = {}  # {a track: from where in its file its first span sounds, and how long}
        for clip in sorted((clip for clip in clips if clip.get("file")), key=lambda clip: float(clip.get("start") or 0.0)):
            file = FileUtils.portable_path(here(clip["file"]), self.store.project_root())
            start, end = float(clip.get("start") or 0.0), clip.get("end")
            end, into = float(end) if end is not None and float(end) > start else None, max(float(clip.get("offset") or 0.0), 0.0)

            def free(track: str) -> bool:  # none has it, or this sound does, from there in its file, and is not heard then
                ends = last.get(track)
                return track not in files or files[track] == file and parts.get(track, (into, None))[0] == into and (ends is None or ends <= start)

            own = self._own_name(str(clip.get("name") or ""), clip["file"])
            track = next(filter(free, self._names(own)))
            called.setdefault(track, own)
            files[track], last[track] = file, end
            parts.setdefault(track, (into, end - start if end is not None else None))
            spans.setdefault(track, []).extend([(start, 1, "step"), *([(end, 0, "step")] if end is not None else [])])
        if not spans:
            return
        SceneRecords.AUDIO_FILE_MAP.save(self.store, files)
        carrier = self.store.carrier(Scope.PRIVATE)
        for track, keys in spans.items():
            switch = f"{AudioUtils.TRACK_SWITCH}{track}"
            if switch not in carrier.added:
                self.text.say(carrier, f'addAttr -ci true -k true -sn "{switch}" -ln "{switch}" -min 0 -max 1 -en "off:on" -at "enum"')
                # A clip that starts where the last one ends goes on: one key a frame, the later said.
                MaParts(self.text).play_record(carrier, switch, [(x, *rest) for x, rest in sorted({x: rest for x, *rest in sorted(keys)}.items())])
            if track not in plays:
                name = called[track] if self._track_of(called[track]) == track else track  # a person knows it by that
                node = self.text.make("audio", name)
                if node.name != name:
                    self.text.give(node, MaText.GIVEN_NAME, name)
                path = FileUtils.resolve_portable_path(files[track], self.store.project_root() or "")
                self.text.put(node, "f", path.replace("\\", "/"), kind="string")
                first, (into, long) = min(start for start, _on, _kind in keys), parts[track]
                self.text.put(node, "o", first)
                if into:
                    self.text.put(node, "ss", into)
                if long is not None:
                    self.text.put(node, "se", into + long)
                    self.text.put(node, "ef", first + long)
                self.text.give(node, AudioUtils.NODE_TRACK, track)

    @staticmethod
    def _own_name(name: str, file: str) -> str:
        """What the sound *name* of *file* is called, less the file's ending and the number an app tells copies by
        (``vo.001``); as the file where it has no name."""
        stem, ending = os.path.splitext(os.path.basename(file))
        own = name if name in ("", stem) else re.sub(r"\.\d{3,}$", "", name)
        return (own[: -len(ending)] if ending and own.lower().endswith(ending.lower()) else own) or stem

    @staticmethod
    def _track_of(name: str) -> str:
        """What the track of a sound called *name* is called; ``sound`` where that holds no letter a track's may."""
        try:
            return AudioUtils.track_id(name)
        except ValueError:
            return "sound"

    @classmethod
    def _names(cls, name: str) -> Iterator[str]:
        """What the track of the sound called *name* may be called, the best first: :meth:`_track_of`, then that numbered."""
        called = cls._track_of(name)
        yield called
        for n in itertools.count(2):
            yield f"{called}_{n}"

    def _audio(self) -> List[MaNode]:
        """The sounds Maya itself plays."""
        return [node for node in self.text.nodes.values() if node.type == "audio"]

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
        effect, and of every other number a transform was given (``MaEval.given``: a
        person's, a HumanIK effector's reach) and keyed."""
        out: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for node in self.text.nodes.values():
            if not self.text.is_a(node, "transform"):
                continue
            for name, row in self.values.given(node).items():
                if row[1] not in self.NUMBERS:
                    continue
                curve = self.curve(node, name)
                if curve is None and name not in self.EFFECTS:
                    continue
                keys = [[x, y, self.WORDS.get(kind, "smooth")] for x, y, kind in self.keys(curve)]
                out.setdefault(self.scene.path(node), {})[name] = {"value": self.numbers(node, name)[0], "keys": keys}
        return out

    def sounds(self) -> List[Dict[str, Any]]:
        """Every span a track of the scene sounds for, and every sound a person placed in it
        (an ``audio`` node no track is played by, unless it is muted), in order. A track's keys
        are read as set: the ``audio`` node it is heard by starts there, a Time Warp or none."""
        carrier = self.store.carrier(Scope.PRIVATE)
        files = SceneRecords.AUDIO_FILE_MAP.load(self.store, {}) or {}
        root, rate, out = self.store.project_root() or "", self.values.fps, []
        project = Workspace.for_scene(self.store.scene_path())
        caches = [project.cache_dir("audio")] if project is not None else []
        heard = {self.values.stored(node, AudioUtils.NODE_TRACK): node for node in self._audio() if AudioUtils.NODE_TRACK in node.added}
        for name in sorted(carrier.added) if carrier is not None else ():
            track = name[len(AudioUtils.TRACK_SWITCH) :] if name.startswith(AudioUtils.TRACK_SWITCH) else ""
            path = files.get(track)
            if not track or not isinstance(path, str):
                continue
            path = RemotePaths.of_run().there(FileUtils.resolve_portable_path(path, root))
            long, into = None, self.numbers(heard[track], "sourceStart")[0] if track in heard else 0.0
            called = MaText.own_name(MaText.given(heard[track])) if track in heard else track
            called = called if self._track_of(called) == track else track  # its node's, while that comes to this track
            for start, stop in AudioUtils.spans([(x, y) for x, y, _kind in self.stated(self.curve(carrier, name))]):
                if stop is None:
                    long = AudioUtils.clip_frames(path, rate, caches)[0] if long is None else long
                    stop = start + long - into if long else None  # nobody here can say: to its end
                out.append({"name": called, "file": path, "start": start, "end": stop, "offset": into})
        for node in self._audio():
            path = self.values.stored(node, "filename")
            if not path or AudioUtils.NODE_TRACK in node.added or AudioUtils.NODE_MIX in node.added or self.values.get(node, "mute"):
                continue
            path = FileUtils.resolve_portable_path(path, root)
            start, first, last = (self.numbers(node, plug)[0] for plug in ("offset", "sourceStart", "sourceEnd"))
            long = (last if last > first else AudioUtils.clip_frames(path, rate, caches)[0]) - first
            out.append({"name": node.name, "file": path, "start": start, "end": start + long if long > 0 else None, "offset": first})
        return sorted(out, key=lambda sound: sound["start"])


class _Glow(_Read, PureEmissiveGroupsHost):
    """What the emissive groups' materials hold, read for ``EmissiveGroupsModel.transfer_out``
    and stated for its ``transfer_in``. How one glows, and what plays it, is its shader's: a
    written file has both, so what is stated here is the tags alone."""

    GROUP, BASE, STRENGTH = "emissiveGroup", "emissiveGroupBase", "emissiveGroupStrength"
    COLOR, STATES = "emissiveGroupColour", "emissiveGroupStates"
    #: What a Lambert, a Blinn or a Phong glows by.
    GLOW = "incandescence"

    def _one(self, name: str) -> Optional[MaNode]:
        return next((node for node in self.text.nodes.values() if node.type in MaShaders.SHADER_ATTRS and node.name == name), None)

    def material(self, name: str) -> Optional[str]:
        return name if self._one(name) else None

    def tag(self, copy: str, group: str, base: str, strength: float) -> None:
        node, origin = self._one(copy), self._one(base)
        self.text.give(node, self.GROUP, group)
        self.text.give(node, self.STRENGTH, float(strength))
        if self.BASE not in node.added:
            self.text.say(node, f'addAttr -ci true -sn "{self.BASE}" -ln "{self.BASE}" -at "message"')
        if self.BASE not in node.sources:
            self.text.wire(origin, "msg", node, self.BASE)
        attr = MaShaders.constant_attr(origin.type, "emission")
        if attr and self.COLOR not in node.added:  # what a tint multiplies: the color its base has
            self.text.give(node, self.COLOR, [self.numbers(origin, plug)[0] for plug in self.text.children_of(origin, attr)])

    def set_emission_states(self, material: str, states: Dict[str, Dict[str, Any]]) -> None:
        self.text.give(self._one(material), self.STATES, json.dumps(states))

    def sync_copy(self, copy: str, base: str) -> None:
        """Nothing: the copy's shader is in the file as its sender shows it."""

    def set_emission_tint(self, material: str, tint: Sequence[float]) -> None:
        """Nothing, as :meth:`sync_copy`: its color is its base's by that tint."""

    def key_emission(self, material: str, value: float, frame: Optional[float] = None, stepped: bool = False) -> None:
        """Nothing, as :meth:`set_emission_tint`: what plays it is in the file."""

    def key_emission_tint(self, material: str, tint: Sequence[float], frame: Optional[float] = None, stepped: bool = False) -> None:
        """Nothing, as :meth:`key_emission`."""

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
        fed = self.values.driver(node, plug)
        return fed is not None and not fed[0].type.startswith("animCurve")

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
        frames = sorted({x for row in rows for x, _y, _kind in row})
        played = [self.values.played(curve, frames) if row else [value] * len(frames) for curve, row, value in zip(curves, rows, now)]
        return [(frame, self._over(list(map(float, values)), full), frame in holds) for frame, *values in zip(frames, *played)]


class _Groups(EmissiveGroupsModel):
    """The emissive groups of one file (:attr:`HOST`, its :class:`_Glow`)."""


class MaRecords(SceneStoreBase):
    """The records of one ``.ma``, on the nodes Maya keeps them on.

    Example:
        >>> store = MaRecords.of(MaTextScene(MaText.load(path)), path)
        >>> store.transfer_sections(spell, paths)  # {"shots": ..., "records": ...}
        >>> store.receive_sections({"shots": ...})  # stated in the file, as it is written
    """

    HOST = "maya"
    #: What Maya keeps the records of each scope on.
    KINDS = {Scope.PRIVATE: "network", Scope.DELIVERABLE: "transform"}
    #: The input that keeps the private one: Maya's *Optimize Scene Size* deletes a node with none.
    KEPT = "keepAlive"

    scene: MaTextScene
    path: str = ""
    #: ``{a transform's path: the materials it wears, each by its shader's name}``.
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
    def write(cls, scope: Scope, key: str, text: Optional[str]) -> Optional[str]:
        node = cls.carrier(scope)
        if node is None and text is None:
            return None
        if node is None:
            node = cls.scene.scene.make(cls.KINDS[Scope(scope)], cls.name(scope))
            cls.scene = MaTextScene(cls.scene.scene, cls.scene.values)  # that lists it
            cls.keep(scope)
        if text is not None or key in node.added:
            cls.scene.scene.give(node, key, text or "")
        return node.name

    @classmethod
    def values(cls, scope: Scope) -> Dict[str, Any]:
        node = cls.carrier(scope)
        return {key: cls.read(scope, key) for key in node.added} if node is not None else {}

    @classmethod
    def keep(cls, scope: Scope) -> None:
        """State what keeps the carrier of *scope*, where the file has one, as the tools that
        make one in Maya keep it: the private one is held by the clock; the other stays
        where it is, draws nothing and is in no outliner."""
        node, text = cls.carrier(scope), cls.scene.scene
        if node is None:
            return
        if cls.KINDS[Scope(scope)] == "network":
            text.say(node, f'addAttr -s false -ci true -sn "{cls.KEPT}" -ln "{cls.KEPT}" -at "message"')
            text.wire(text.find("time1")[0], "msg", node, cls.KEPT)
            return
        text.say(node, *(f'setAttr -l on -k off ".{family}{axis}"' for family in "trs" for axis in "xyz"))
        for held in (node, *(kid for kid in map(text.nodes.get, node.children) if text.is_a(kid, "shape"))):
            text.put(held, "hiddenInOutliner", True)
            if held.type == "locator":
                text.put(held, "localScale", 0, 0, 0, kind="double3")

    @classmethod
    def scene_path(cls) -> str:
        return cls.path

    @classmethod
    def flush_owners(cls) -> None:
        """Nothing is waiting to be kept."""

    @classmethod
    def owner_rows(cls) -> Dict[str, Tuple[str, str]]:
        """None: an owner a package registers is a class of Maya's. A record one declares
        crosses as any the file holds that nothing here knows (``RecordTransfer.held``)."""
        return {}

    @classmethod
    def owners(cls) -> Dict[str, Any]:
        glow = type(_Groups.__name__, (_Groups,), {"HOST": _Glow(cls)})
        return {SceneRecords.SHOT_STORE.key: _Shots(cls), SceneRecords.EMISSIVE_REGISTRY.key: glow}


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
