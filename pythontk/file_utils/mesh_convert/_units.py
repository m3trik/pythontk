# !/usr/bin/python
# coding=utf-8
"""A GLB's length unit, changed on the file as written: its roots scaled.

A writer that writes one unit of its scene as glTF's meter, whatever that unit
is, leaves a file the wrong size; the cure is the FBX route's, a scale on the
export's roots, with every node under a root riding it.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the container's helpers through the facade it holds (``self._mc``).
"""

import struct
from typing import Dict, List, Tuple

from pythontk.file_utils.mesh_convert.glb.edit import GlbTarget

#: glTF's FLOAT component type: what a translation's or a scale's keys are.
_FLOAT = 5126


class _Units:
    """A GLB's roots scaled, keys included.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    def scale_glb_roots(self, glb: GlbTarget, factor: float) -> int:
        if abs(factor - 1.0) <= 1e-9:
            return 0
        with self._mc.open_glb(glb) as edit:  # raises: writes nothing
            gltf = edit.gltf
            nodes = gltf.get("nodes") or []
            under = {child for node in nodes for child in node.get("children") or ()}
            roots = {index for index in range(len(nodes)) if index not in under}
            if not roots:
                return 0
            accessors = gltf.get("accessors") or []
            clips = gltf.get("animations") or []
            readers: Dict[Tuple[int, int], int] = {}  # (clip, sampler) -> its channels
            for number, clip in enumerate(clips):
                for channel in clip.get("channels") or ():
                    key = (number, channel.get("sampler"))
                    readers[key] = readers.get(key, 0) + 1
            slots: Dict[int, int] = {}  # an old output -> its scaled payload
            payloads: List[bytes] = []
            wired = []
            for number, clip in enumerate(clips):
                for channel in clip.get("channels") or ():
                    target = channel.get("target") or {}
                    if target.get("node") not in roots or target.get("path") not in ("translation", "scale"):
                        continue
                    output = clip["samplers"][channel["sampler"]]["output"]
                    if output not in slots:
                        keys = self._mc._accessor_elements(edit, output)
                        if keys is None or accessors[output].get("componentType") != _FLOAT:
                            raise ValueError(f"GLB units: the keys of accessor {output} cannot be rewritten.")
                        raw = b"".join(keys)  # a spline's tangents scale as its values
                        values = struct.unpack(f"<{len(raw) // 4}f", raw)
                        slots[output] = len(payloads)
                        payloads.append(struct.pack(f"<{len(values)}f", *(v * factor for v in values)))
                    wired.append((number, clip, channel, output))
            views = self._mc._append_bin_views(edit, payloads) if payloads else []
            if payloads and not views:
                raise ValueError("GLB units: the file's buffer is external, so its root keys cannot be scaled.")
            made: Dict[int, int] = {}
            for number, clip, channel, output in wired:
                if output not in made:
                    old = accessors[output]
                    accessors.append(
                        {"bufferView": views[slots[output]], "componentType": _FLOAT, "count": old["count"], "type": old["type"]}
                    )
                    made[output] = len(accessors) - 1
                sampler = clip["samplers"][channel["sampler"]]
                if readers[(number, channel["sampler"])] > 1:  # shared: this channel's own copy
                    readers[(number, channel["sampler"])] -= 1
                    clip["samplers"].append(dict(sampler))
                    channel["sampler"] = len(clip["samplers"]) - 1
                    sampler = clip["samplers"][-1]
                sampler["output"] = made[output]
            for index in roots:
                node = nodes[index]
                if "matrix" in node:  # column-major: its top three rows scale
                    node["matrix"] = [v if i % 4 == 3 else v * factor for i, v in enumerate(node["matrix"])]
                    continue
                if "translation" in node:
                    node["translation"] = [v * factor for v in node["translation"]]
                node["scale"] = [v * factor for v in node.get("scale", (1.0, 1.0, 1.0))]
            if slots and self._mc._drop_orphaned_accessors(edit, set(slots)):
                self._mc._compact_bin(edit)
            edit.dirty = True
            return len(roots)
