# !/usr/bin/python
# coding=utf-8
"""The keys a person parked beside what plays, in a ``.ma`` (:class:`MaKeyStash`)."""

import mmap
import os
import re
import uuid
from typing import Any, Dict, Iterable, List, Mapping, Optional, Type

from pythontk.core_utils.engines.key_stash.key_stash_model import KeyStash, StashedClip
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_records import MaRecords
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class MaKeyStash:
    """How Maya's Key Stash keeps a clip: each curve a copy of the live one with the parked
    keys alone, wired to no channel, locked, and kept by a list on a node of its own
    (:attr:`REGISTRY`); the clips themselves are the scene's ``key_stash`` record, which names
    each copy and the plug its keys left.

    A clip in between is a ``ptk.StashedClip`` whose curves each say ``node`` and ``plug``,
    what the keys left (the node's own channel, a constraint's mix over it or not), and
    ``curve``, the keys: in a file read, the copy's node; in one written, a ``ptk.KeyCurve``
    in the file's units.

    Example:
        >>> clips = MaKeyStash.read(MaTextScene(MaText.load(path)), path)
        >>> MaKeyStash.write(MaTextScene(text), path, clips, fps=24.0)
    """

    #: The node that keeps the copies, what marks it as that, its list of them, and what a
    #: copy's name ends in.
    REGISTRY, MARKER, CURVES, SUFFIX = "stash_registry", "stashRegistry", "key_stash_curves", "__keyStash"
    #: The socket of an animation layer a layer's own keys go to, which add to what is below.
    LAYER = "input"

    @classmethod
    def is_in(cls, path: str) -> bool:
        """Whether the ``.ma`` at *path* keeps any clip, told without reading its scene."""
        if not os.path.getsize(path):
            return False
        with open(path, "rb") as said, mmap.mmap(said.fileno(), 0, access=mmap.ACCESS_READ) as held:
            return FileUtils.find_mapped(held, f'"{cls.CURVES}"'.encode()) >= 0

    @classmethod
    def read(cls, scene: MaTextScene, home: str, notices: Optional[List[str]] = None) -> List[StashedClip]:
        """The clips *scene*, the file at *home*, keeps, each curve that is still there with
        what it left; one parked from an animation layer, whose values add to others, is said
        in *notices*."""
        store = MaRecords.of(scene, home)
        out, added = [], {}
        for clip in KeyStash.from_dict(SceneRecords.KEY_STASH.load(store) or {}).clips:
            curves = []
            for said in clip.curves:
                left, copy = said.get("plug") or {}, cls._found(store, said.get("stash"))
                node = cls._found(store, left)
                if node is None or copy is None or not store.scene.is_a(copy, "animCurve"):
                    continue
                if ((said.get("socket") or {}).get("attr") or "").startswith(f"{cls.LAYER}B"):
                    added[clip.label] = None
                    continue
                curves.append({"times": list(said.get("times") or ()), "node": node, "plug": MaText.leaf(str(left.get("attr") or "")), "curve": copy})
            if curves:
                clip.curves = curves
                out.append(clip)
        if added and notices is not None:
            notices.append(f"Key Stash: keys parked from an animation layer stay behind; they add to what is under it: {', '.join(map(repr, added))}.")
        return out

    @staticmethod
    def _found(store: Type[MaRecords], ref: Optional[Mapping[str, Any]]) -> Optional[MaNode]:
        """The node *ref* names, by its id where the file has that, else by its name."""
        text, uuid, name = store.scene.scene, (ref or {}).get("uuid"), (ref or {}).get("name")
        by_id = next((node for node in text.nodes.values() if node.uuid == uuid), None) if uuid else None
        return by_id or (next(iter(text.find(name)), None) if name else None)

    @classmethod
    def write(cls, scene: MaTextScene, home: str, clips: Iterable[StashedClip], fps: float, shots: Optional[Mapping[int, int]] = None) -> List[StashedClip]:
        """Keep *clips* in *scene*, the file at *home*, which plays *fps* frames a second, as
        Maya's Key Stash would have parked them there. *shots* is what each source shot is
        numbered in the file, where they were numbered anew. Returns the clips it keeps."""
        store = MaRecords.of(scene, home)
        text, stash, keeper = scene.scene, KeyStash(scene_fps=fps), None
        for clip in clips:
            curves, holders = [], {}

            def ref(node: MaNode, clip: StashedClip = clip) -> Dict[str, Optional[str]]:
                """*node* as the record names it: its name, and the id it keeps wherever
                the file is brought in, given one where it has none."""
                path = store.scene.path(node)
                node.uuid = node.uuid or str(uuid.uuid5(uuid.NAMESPACE_OID, f"{clip.created}|{clip.label}|{path}")).upper()
                return {"name": node.name if len(text.find(node.name)) == 1 else path, "uuid": node.uuid}

            for said in clip.curves:
                node, plug = said["node"], said["plug"]
                row = text.row(node, MaText.leaf(plug))
                if row is None or not said["curve"].keys:
                    continue
                live = cls._live(store.scene, node, plug)
                called = live.name if live is not None else "_".join((node.name, *re.findall(r"\w+", plug)))
                copy = text.make(MaParts.CURVES.get(row[1], "animCurveTU"), f"{called}{cls.SUFFIX}")
                MaParts(text).key(copy, said["curve"])
                if said.get("axes"):
                    text.give(copy, MaEval.KEYED_AXES, said["axes"])
                if keeper is None:
                    keeper = cls._keeper(text)
                text.wire(copy, "msg", keeper, cls.CURVES, words="-na")
                text.say(copy, "lockNode -l 1")
                curves.append({"times": said["curve"].times(), "curve": live and ref(live), "plug": {**ref(node), "attr": plug}, "stash": ref(copy)})
                holders[store.scene.path(node)] = None
            if curves:
                shot = clip.source_shot_id
                shot = shot if shot is None or shots is None else shots.get(int(shot))
                kept = stash.add_clip(list(holders), curves, label=clip.label, source_shot_id=shot, metadata=dict(clip.metadata))
                kept.created = clip.created or kept.created
        if stash.clips:
            SceneRecords.KEY_STASH.save(store, stash.to_dict())
        return stash.clips

    @staticmethod
    def _live(scene: MaTextScene, node: MaNode, plug: str) -> Optional[MaNode]:
        """The curve that keys *plug* as the scene plays, whose keys a retrieve joins: beneath
        the mix, where a constraint takes the channel in part."""
        at, own = scene.values.mixed(node, plug) or (node, plug)
        wired = at.sources.get(own)
        held = scene.scene.nodes[wired[0]] if wired else None
        return held if held is not None and scene.is_a(held, "animCurve") else None

    @classmethod
    def _keeper(cls, text: MaText) -> MaNode:
        """The node that keeps the copies, made as Maya's Key Stash makes it."""
        flag = f'addAttr -ci true -sn "{cls.MARKER}" -ln "{cls.MARKER}" -min 0 -max 1 -at "bool"'
        many = f'addAttr -r false -s false -ci true -m -im false -sn "{cls.CURVES}" -ln "{cls.CURVES}" -at "message"'
        return text.make("network", cls.REGISTRY, None, flag, many)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
