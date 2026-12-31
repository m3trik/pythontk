# !/usr/bin/python
# coding=utf-8
"""Animated render effects, realized as channels the GLB can play.

The ``render_effects`` record (version 3) states each effect's curve per take,
in seconds from the take's start (:meth:`_Visibility.record_curves`), and the
settings they scale. Presence (``visibility``, and ``opacity`` at 0) becomes a
STEP ``scale`` channel per clip, or a factor of the ``scale`` channel the node has
there; every material value becomes a
``KHR_animation_pointer`` channel per clip (:class:`GlbFades`).

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import bisect
import itertools
import logging
import math
import struct
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Eager: the channel keys below are SceneRecords' own, read at class
# definition.
from pythontk.core_utils.engines.scene_export._effect_keys import EffectKeys
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_records import RecordSpec, SceneRecords
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, GlbTarget, Track, _SamplerBatch
from pythontk.file_utils.mesh_convert.glb.fades import STEP_SECONDS

logger = logging.getLogger(__name__)

#: ``{clip: {(target, channel): [(seconds, value, interpolation), ...]}}``.
EffectCurves = Dict[str, Dict[Tuple[str, str], List[List[Any]]]]


class _Visibility:
    """Presence gates, pointer channels and the record's curves.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    #: The glTF extension a node's presence is also stated by, beside its
    #: stepped scale: ``extensionsUsed`` only, so every viewer opens the file.
    NODE_VISIBILITY = "KHR_node_visibility"
    #: How long a cut is given in a pointer channel's LINEAR sampler, seconds.
    EFFECT_STEP_SECONDS = STEP_SECONDS
    #: Decimal places a record's floats (its colors) are published at.
    VISIBILITY_TRACK_DIGITS = 6

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    # ------------------------------------------------------------- the record
    def build_visibility_tracks(
        self,
        tracks: Sequence[Dict[str, Any]],
        materials: Optional[Sequence[Dict[str, Any]]] = None,
        curves: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not tracks and not materials and not curves:
            return None
        digits = self.VISIBILITY_TRACK_DIGITS
        payload: Dict[str, Any] = {
            "version": SceneRecords.VISIBILITY.version,
            "tracks": self._rounded(list(tracks or ()), digits),
        }
        if materials:
            payload["materials"] = self._rounded(list(materials), digits)
        if curves:
            payload["curves"] = self._rounded(list(curves), digits)
        return payload

    def clip_effect_curves(
        self,
        curves: Sequence[Dict[str, Any]],
        takes: Sequence[Dict[str, Any]],
        fps: float,
        window: Optional[Tuple[float, float]] = None,
    ) -> List[Dict[str, Any]]:
        if not fps or float(fps) <= 0:
            raise ValueError("Effect curves need the rate their frames are quoted in.")
        rate = float(fps)
        clips = [
            (str(t["name"]), float(t["start"]), float(t["end"]))
            for t in takes or ()
            if t.get("name") is not None and t.get("start") is not None and t.get("end") is not None
        ]
        if not clips and window:
            clips = [("", float(window[0]), float(window[1]))]
        framed = [
            (
                {key: entry[key] for key in ("target", "target" + RecordSpec.PATH) if key in entry},
                str(entry.get("channel")),
                [
                    (float(k[0]), float(k[1]), str(k[2]) if len(k) > 2 else "linear")
                    for k in entry.get("keys") or ()
                    if isinstance(k, (list, tuple)) and len(k) >= 2
                ],
            )
            for entry in curves or ()
            if isinstance(entry, dict) and entry.get("target")
        ]
        out: List[Dict[str, Any]] = []
        for name, first, last in clips:
            span = (last - first) / rate
            for target, channel, keys in framed:
                cut = self._needed(EffectKeys.cut([((t - first) / rate, v, i) for t, v, i in keys], span))
                if cut:
                    out.append(
                        {
                            "clip": name,
                            **target,
                            "channel": channel,
                            "keys": [[round(t, 6) + 0.0, v, i] for t, v, i in cut],
                        }
                    )
        return out

    def fbx_curves(self, fbx: Any) -> List[Dict[str, Any]]:
        """The ``Visibility`` *fbx* (an ``FbxFile``) keys, as a ``render_effects`` record's
        curves say it: of each Model a take hides, in every take, one that keys nothing of
        it holding it as it rests. How another program's file says when it shows an object
        (:meth:`with_own`). None of one those keys do not say whole, as its curve repeats past
        them or a layer over the base one plays it too: a warning says it is shown throughout.
        None where its record speaks of each: they are not read then, which takes a second
        parse."""
        prop, second = "Visibility", 1.0 / fbx.TICKS_PER_SECOND
        carried = self._mc._fbx_materials._carried(fbx, SceneRecords.VISIBILITY.key)
        stated = self._node_curves(SceneRecords.accepted(SceneRecords.VISIBILITY, carried)[0])
        driven = {label for channels in fbx.take_curves().values() for label, held, _part in channels if held == prop}
        said = {str(c.get("target")).rsplit("|", 1)[-1] for c in stated}
        if driven <= said:
            return []
        records = {record["props"][0]: record for record in fbx.iter_objects() if record["props"]}
        takes = fbx._take_model()["takes"]
        keyed: Dict[int, Dict[str, List[Tuple[int, float, str]]]] = {}
        seen: Dict[int, Set[bool]] = {}
        beyond: Set[int] = set()
        for take in takes:
            beyond.update(uid for uid, held, layer in take["nodes"] if held == prop and layer)
            for (uid, held, _part, layer), channel in take["channels"].items():
                if held != prop or records.get(uid, {}).get("name") != "Model":
                    continue
                curve = channel["curve"]
                seen.setdefault(uid, set()).update(map(fbx._shown, curve.values))
                if not {"constant", "linear"}.issuperset(fbx.infinities(fbx._arrays_of(records[channel["id"]]))):
                    beyond.add(uid)
                if not layer:
                    keys = list(zip(curve.times, curve.values, fbx._interpolations_of(curve)))
                    keyed.setdefault(uid, {})[take["name"]] = keys
        windows, ticks = fbx.take_windows(), fbx.take_ticks()
        names = [take["name"] for take in takes]
        spans = {t: windows.get(t) or [at * second for at in ticks[t]] for t in names if t in windows or t in ticks}
        frame = fbx.TICKS_PER_SECOND / (fbx._fps() or 30.0) * 1.001
        repeats = Counter(fbx.object_name(record) for record in records.values() if record["name"] == "Model")
        found: List[Tuple[int, List[Dict[str, Any]]]] = []
        untold: List[str] = []
        for uid in seen:
            model = records[uid]
            name, lineage = fbx.object_name(model), fbx.lineage(model)
            blocks = [child["children"] for child in model["children"] if child["name"] == "Properties70"]
            held = {row["props"][0]: row["props"][4] for rows in blocks for row in rows if len(row["props"]) > 4}
            rest = held.get(prop.encode(), 1.0)
            if uid in beyond:
                if False in seen[uid] and (True in seen[uid] or fbx._shown(rest)) and name not in said:
                    untold.append(name)
                continue
            place, id = RecordSpec.place(lineage), held.get(SceneRecords.OBJECT_ID.encode())
            target = {"target": place if repeats[name] > 1 else name, "target" + RecordSpec.PATH: [place]}
            if isinstance(id, bytes):
                target["target" + RecordSpec.ID] = id.decode("utf-8", "replace")
            curves: List[Dict[str, Any]] = []
            for take, (start, end) in spans.items():
                keys = keyed[uid].get(take) or [(start / second, rest, "step")]
                # A ramp up from 0 is seen from its first key on. A bake's keys, one a frame, are no ramp.
                switch = [
                    (at * second, float(fbx._shown(value) or (how != "step" and then - at > frame and fbx._shown(after))), "step")
                    for (at, value, how), (then, after, _how) in zip(keys, keys[1:] + keys[-1:])
                ]
                whole = [{"name": take, "start": start, "end": end}]
                cut = self.clip_effect_curves([{**target, "channel": "visibility", "keys": switch}], whole, 1.0)
                curves += [{**target, **curve} for curve in cut]
            if any(not key[1] for curve in curves for key in curve["keys"]):
                found.append((len(lineage), curves))
        if untold:
            logger.warning(
                "Shown throughout, as a layer over the base one or a loop past the last key plays when the FBX shows it: %s",
                ", ".join(sorted(untold)),
            )
        # The deepest first: a path names each it ends, so a root's names one of its name below too.
        return [curve for _depth, curves in sorted(found, key=lambda f: -f[0]) for curve in curves]

    @staticmethod
    def _node_curves(record: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """The curves of *record* that show, hide or fade an object."""
        curves = [c for c in (record or {}).get("curves") or () if isinstance(c, dict)]
        return [c for c in curves if c.get("channel") in SceneRecords.TRANSPORT.node_channels]

    @classmethod
    def with_own(cls, record: Optional[Dict[str, Any]], curves: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """*record* with those of *curves*, its file's own (:meth:`fbx_curves`), of the objects
        it says nothing of."""
        nodes = cls._node_curves(record)
        said = {str(c.get("target" + RecordSpec.ID) or c.get("target")).rsplit("|", 1)[-1] for c in nodes}
        own = [
            c
            for c in curves
            if said.isdisjoint((c.get("target" + RecordSpec.ID), str(c["target"]).rsplit("|", 1)[-1]))
        ]
        return {**(record or {}), "curves": [*((record or {}).get("curves") or ()), *own]} if own else record

    def _rounded(self, value: Any, digits: int) -> Any:
        """*value* with every float rounded to *digits* places, containers
        rebuilt, everything else (ints, bools, strings) as given.  ``-0.0``
        comes out as ``0.0``: a sign on nothing is noise too."""
        if isinstance(value, float):
            return round(value, digits) + 0.0
        if isinstance(value, dict):
            return {k: self._rounded(v, digits) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._rounded(v, digits) for v in value]
        return value

    # ------------------------------------------------------ the record's view
    @staticmethod
    def record_curves(
        record: Optional[Dict[str, Any]], offsets: Optional[Dict[str, float]] = None
    ) -> EffectCurves:
        """A ``render_effects`` record's curves as the GLB writers take them:
        ``{clip: {(target, channel): keys}}``, each key ``[seconds, value,
        interpolation]`` -- shifted by *offsets*' seconds for its clip, where
        the file's clip puts its t=0 before its take's start (FBX2glTF opens a
        clip on its first key floored to its grid). The target as
        ``EffectKeys.target`` says it."""
        shifts = {str(clip).lower(): float(seconds) for clip, seconds in (offsets or {}).items()}
        curves: EffectCurves = {}
        for entry in (record or {}).get("curves") or ():
            if not isinstance(entry, dict) or not entry.get("target"):
                continue
            clip = str(entry.get("clip") or "")
            shift = shifts.get(clip.lower(), 0.0)
            keys = [
                [round(float(k[0]) + shift, 9) + 0.0, float(k[1]), str(k[2])]
                for k in entry.get("keys") or ()
                if isinstance(k, (list, tuple)) and len(k) >= 3
            ]
            if keys:
                curves.setdefault(clip, {})[(EffectKeys.target(entry), str(entry.get("channel")))] = keys
        return curves

    @staticmethod
    def target_nodes(objects: RecordIds, key: str) -> List[int]:
        """The ones of *objects*, a file's, that ``EffectKeys.target`` says."""
        return objects.find(key) or objects.at(key)

    @staticmethod
    def in_takes(curves: EffectCurves, takes: Iterable[str]) -> EffectCurves:
        """*curves* under the names the file gives its *takes*: a clip is the
        take of its name, matched ignoring case, and ``""`` (a file with no
        shots) its one take. A clip that is none of them keeps its name."""
        names = [str(take) for take in takes]
        own = {name.lower(): name for name in reversed(names)}
        if len(names) == 1:
            own.setdefault("", names[0])
        out: EffectCurves = {}
        for clip in sorted(curves, key=lambda clip: clip not in names):  # the exact name's own first
            placed = out.setdefault(clip if clip in names else own.get(clip.lower(), clip), {})
            for key, keys in curves[clip].items():
                placed.setdefault(key, keys)
        return out

    @staticmethod
    def _clip_names(gltf: Dict[str, Any]) -> List[str]:
        return [str(a.get("name") or "") for a in gltf.get("animations") or ()]

    @staticmethod
    def channels_view(record: Optional[Dict[str, Any]], curves: EffectCurves) -> Optional[Dict[str, Any]]:
        """The per-target plan the GLB writers build from: each target
        *curves* animate (in any clip) an entry naming the ``channels`` it
        plays and its ``key`` there (``EffectKeys.target``), its settings the
        *record*'s entry of it -- an entry made for a target with curves and
        no settings. ``None`` for no record."""
        if not isinstance(record, dict):
            return None
        transport = SceneRecords.TRANSPORT

        def entries(rows: str, field: str) -> Dict[str, Dict[str, Any]]:
            held = [e for e in record.get(rows) or () if isinstance(e, dict) and e.get(field)]
            return {EffectKeys.target(e, field): {**e, "channels": []} for e in held}

        tracks, materials = entries("tracks", "node"), entries("materials", "material")
        named = {key: entry["target"] for key, entry in entries("curves", "target").items()}
        for target, channel in (key for per_clip in curves.values() for key in per_clip):
            if channel in transport.node_channels:
                held = tracks.setdefault(target, {"node": named.get(target, target)})
            elif channel in transport.material_channels:
                held = materials.setdefault(target, {"material": target})
            else:
                continue
            plays = held.setdefault("channels", [])
            if channel not in plays:
                plays.append(channel)
        view = {**record, "tracks": [{**entry, "key": key} for key, entry in tracks.items()]}
        if materials:
            view["materials"] = [{**entry, "key": key} for key, entry in materials.items()]
        return view

    # ------------------------------------------------------------- the clips
    @staticmethod
    def _clip_zero(first: int, rate: float, ticks_per_second: int) -> float:
        """The instant, in seconds, a take's clip puts at t=0: its first key
        (over every curve the take holds) floored to the converter's bake
        grid -- measured on FBX2glTF 0.13.1 (2026-11-05): a take keyed from
        frame 1 at 24 fps opens its 30 fps clip on 1/30 s. In the file's own
        ticks, so the floor is exact."""
        grid = ticks_per_second / rate
        if float(grid).is_integer():
            return (int(first) // int(grid)) * int(grid) / ticks_per_second
        return math.floor(int(first) / grid) * grid / ticks_per_second

    def record_clips(
        self, gltf: Dict[str, Any], curves: EffectCurves
    ) -> Tuple[EffectCurves, Dict[str, float]]:
        """Each clip *curves* play in made a clip of *gltf*, and how long it
        spans: a record states the takes it plays in, and a file written
        without animation carries none of them (a still push the page plays
        as one clip, a shot that holds still). A named clip the file lacks is
        made, empty, in the record's order (``_Animation._synthesize_clips``);
        a file's one take (``""``) is the file's one clip, made when it has
        none. Each curve is pinned at both ends of its take, so its last key
        is its take's end: that is the span a made clip is held to
        (``_Animation._hold_take_spans``).

        Returns:
            *curves* under the names of the clips they play in
            (:meth:`in_takes`), and ``{clip: seconds}`` for each clip made.
        """
        animation = self._mc._animation
        have = self._clip_names(gltf)
        curves = self.in_takes(curves, have)
        named = [clip for clip in curves if clip]
        made = [clip for clip in named if clip not in have]
        if made:
            animation._synthesize_clips(gltf, named)
        if "" in curves and not gltf.get("animations"):
            made.append(str(animation._synthesize_clips(gltf)[0]["name"]))
        curves = self.in_takes(curves, self._clip_names(gltf))
        spans = {
            clip: max(keys[-1][0] for keys in curves.get(clip, {}).values())
            for clip in made
            if curves.get(clip)
        }
        return curves, spans

    # -------------------------------------------------------------- presence
    def apply_glb_visibility(
        self,
        glb: GlbTarget,
        curves: Optional[EffectCurves] = None,
    ) -> Optional[Dict[str, Any]]:
        return self.gate(glb, curves)

    def gate(self, glb: GlbTarget, curves: Optional[EffectCurves], own: bool = False) -> Optional[Dict[str, Any]]:
        """:meth:`apply_glb_visibility`; with *own*, some of *curves* are the source file's
        (:meth:`with_own`), and need no record."""
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            record = self._mc.glb_record(gltf, SceneRecords.VISIBILITY)
            if curves is None:
                curves = self.record_curves(record)
            curves = self.in_takes(curves or {}, self._clip_names(gltf))
            record = self.channels_view({} if own and record is None else record, curves)
            if record is None or not curves:
                return None
            animations = gltf.get("animations") or []
            nodes = gltf.get("nodes") or []
            objects = self._mc._media.record_ids(gltf)
            batch = _SamplerBatch()
            # (its clip, the node, the channel that scales it there, that
            # channel's interpolation, then the slots of the scale's times and
            # values and of the flag's)
            planned: List[Tuple[Dict[str, Any], int, Optional[Dict[str, Any]], str, int, int, int, int]] = []
            missing: Set[str] = set()
            conflicted: Set[str] = set()
            baked: Set[str] = set()
            gated: Set[str] = set()
            clips: Set[str] = set()
            presence = set(SceneRecords.TRANSPORT.stepped) | {"opacity"}
            for animation in animations:
                clip = str(animation.get("name") or "")
                per_clip = curves.get(clip) or {}
                end = self._mc._animation._animation_time_span(edit, animation)[1]
                channels = animation.get("channels") or []
                scales = {
                    (c.get("target") or {}).get("node"): c
                    for c in channels
                    if (c.get("target") or {}).get("path") == "scale"
                }
                flagged = {GlbEdit.shown_node(c.get("target")) for c in channels}
                for track in record.get("tracks") or ():
                    node, key = str(track["node"]), track["key"]
                    named = presence & set(track.get("channels") or ())
                    visibility = per_clip.get((key, "visibility")) if "visibility" in named else None
                    opacity = per_clip.get((key, "opacity")) if "opacity" in named else None
                    if not visibility and not opacity:
                        continue
                    runs = EffectKeys.presence(visibility, opacity)
                    if not runs or all(on for _t, on in runs):
                        continue  # present for the whole clip: the default
                    indices = self.target_nodes(objects, key)
                    if not indices:
                        missing.add(node)
                        continue
                    last = max(
                        float(k[0]) for k in (visibility or []) + (opacity or [])
                    )
                    tail = max(float(end or 0.0), last, runs[-1][0])
                    if tail > runs[-1][0]:
                        runs = runs + [(tail, runs[-1][1])]
                    times = [max(0.0, t) for t, _v in runs]
                    placed = EffectKeys.increasing(
                        list(zip(times, [v for _t, v in runs]))
                    )
                    for index in indices:
                        if index in flagged:
                            continue  # it has its gate
                        if nodes[index].get("matrix"):
                            baked.add(node)
                            continue
                        scale = nodes[index].get("scale")
                        base = (
                            scale
                            if isinstance(scale, (list, tuple))
                            and len(scale) >= 3
                            and all(isinstance(v, (int, float)) for v in scale[:3])
                            else [1.0, 1.0, 1.0]
                        )
                        channel = scales.get(index)
                        track: Optional[Track] = [placed[0][0]], [tuple(base[:3])], "STEP"
                        if channel is not None:
                            track = self._scale_track(edit, animation, channel)
                        if track is None:
                            conflicted.add(node)
                            continue
                        stamps = batch.slot([t for t, _v in placed])
                        flags = batch.slot([1 if on else 0 for _t, on in placed], batch.UNSIGNED_BYTE)
                        times, output = self._gated(track, placed)
                        slots = batch.slot(times), batch.slot(output), stamps, flags
                        planned.append((animation, index, channel, track[2], *slots))
                        flagged.add(index)
                        gated.add(key)
                        clips.add(clip)
            self._report_skips(missing, conflicted, baked)
            if not planned:
                return None
            if not batch.commit(edit):
                logger.warning(
                    "Visibility: this GLB's buffer is external, so the gates have "
                    "nowhere to live -- presence not applied."
                )
                return None
            # Each gate twice: in the scale, which every viewer plays, and
            # KHR_node_visibility's own flag (a STEP channel of unsigned
            # bytes, as KHR_animation_pointer requires of a bool), which a
            # viewer that reads it plays without the scale.
            for animation, index, channel, how, in_slot, out_slot, stamp_slot, flag_slot in planned:
                channels = animation.setdefault("channels", [])
                if channel is None:
                    channel = {"sampler": -1, "target": {"node": index, "path": "scale"}}
                    channels.append(channel)
                was, sampler = channel["sampler"], batch.sampler(animation, in_slot, out_slot, "VEC3", how)
                channel["sampler"] = sampler
                if was >= 0 and all(c.get("sampler") != was for c in channels):  # no channel reads it now
                    animation["samplers"][was] = animation["samplers"].pop()
                    channel["sampler"] = was
                flagged = batch.sampler(animation, stamp_slot, flag_slot, "SCALAR", "STEP")
                node_extensions = nodes[index].setdefault("extensions", {})
                node_extensions.setdefault(self.NODE_VISIBILITY, {"visible": True})
                channels.append(
                    {
                        "sampler": flagged,
                        "target": {
                            "path": "pointer",
                            "extensions": {
                                "KHR_animation_pointer": {
                                    "pointer": f"/nodes/{index}/extensions/{self.NODE_VISIBILITY}/visible"
                                }
                            },
                        },
                    }
                )
            used = gltf.setdefault("extensionsUsed", [])
            used += [name for name in (self.NODE_VISIBILITY, "KHR_animation_pointer") if name not in used]
            edit.dirty = True
            logger.info(
                "Visibility: %d node(s) gated across %d clip(s) via %d scale "
                "channel(s) -- presence now plays in any glTF viewer.",
                len(gated),
                len(clips),
                len(planned),
            )
            return {"nodes": len(gated), "channels": len(planned), "clips": len(clips)}

    @staticmethod
    def _scale_track(edit: GlbEdit, animation: Dict[str, Any], channel: Dict[str, Any]) -> Optional[Track]:
        """The scale *channel* plays, or ``None`` where it cannot be read or eases
        by tangents, which a gate has no place in."""
        from pythontk.file_utils.mesh_convert.glb.clips import GlbClips

        samplers, at = animation.get("samplers") or [], channel.get("sampler")
        sampler = samplers[at] if isinstance(at, int) and 0 <= at < len(samplers) else {}
        if sampler.get("interpolation") == "CUBICSPLINE":
            return None
        return GlbClips._read_sampler(edit.gltf, edit.bin_data, sampler)

    @classmethod
    def _gated(cls, track: Track, runs: Sequence[Tuple[float, int]]) -> Tuple[List[float], List[float]]:
        """The scale *track* while *runs* (``(seconds, on)``) are on and nothing
        while they are off, as ``(times, values)`` on its keys and the runs' starts.
        Interpolated, it is held to :attr:`EFFECT_STEP_SECONDS` before a run starts."""
        from pythontk.file_utils.mesh_convert.glb.clips import GlbClips

        def stored(seconds: float) -> float:  # as the file's floats hold it: two keys of one time are none
            return struct.unpack("<f", struct.pack("<f", seconds))[0]

        times, values, how = track
        starts = [stored(t) for t, _on in runs]
        before = [stored(t - cls.EFFECT_STEP_SECONDS) for t in starts[1:]] if how != "STEP" else []
        stamps = sorted({*times, *starts, *(t for t in before if t > 0.0)})
        output: List[float] = []
        for at in stamps:
            on = runs[max(0, bisect.bisect_right(starts, at) - 1)][1]
            output += [v * on for v in GlbClips._evaluate(times, values, at, how, False)]
        return stamps, output

    @staticmethod
    def _report_skips(missing: Set[str], conflicted: Set[str], baked: Set[str]) -> None:
        """Name every node that asked for a gate and did not get one."""
        if missing:
            logger.warning(
                "%s; until then, one that is in the file is shown throughout.",
                SceneRecords.unmet(SceneRecords.VISIBILITY, sorted(missing)),
            )
        if conflicted:
            logger.warning(
                "Visibility: %d node(s) already carry a scale animation (%s) that "
                "eases by tangents or cannot be read, so their presence gate was NOT "
                "written -- they stay visible.",
                len(conflicted),
                ", ".join(sorted(conflicted)),
            )
        if baked:
            logger.warning(
                "Visibility: %d node(s) carry a baked matrix (%s), which glTF "
                "forbids animating -- their gate was NOT written. Re-export with "
                "separate translation/rotation/scale.",
                len(baked),
                ", ".join(sorted(baked)),
            )

    # ------------------------------------------------------- pointer channels
    def apply_glb_fades(
        self,
        glb: GlbTarget,
        curves: Optional[EffectCurves] = None,
    ) -> Optional[Dict[str, Any]]:
        from pythontk.file_utils.mesh_convert.glb.fades import GlbFades

        with self._mc.open_glb(glb) as edit:
            record = self._mc.glb_record(edit.gltf, SceneRecords.VISIBILITY)
            if curves is None:
                curves = self.record_curves(record)
            curves = self.in_takes(curves or {}, self._clip_names(edit.gltf))
            record = self.channels_view(record, curves)
            if record is None or not curves:
                return None
            objects = self._mc._media.record_ids(edit.gltf)
            return GlbFades.apply_curves(edit, record, curves, lambda key: self.target_nodes(objects, key))

    # ---------------------------------------------------------------- preview
    def effect_preview_channels(
        self,
        nodes: Iterable[Tuple[str, Sequence[str]]],
        channel: str,
        keys: Sequence[Sequence[float]],
        colors: Optional[Sequence[Optional[Sequence[float]]]] = None,
        fps: float = 30.0,
    ) -> Dict[str, Any]:
        from pythontk.file_utils.mesh_convert.glb.fades import CHANNELS

        spec = CHANNELS.get(channel)
        if spec is None or spec.target != "node":
            raise KeyError(
                f"Unknown render-effect channel {channel!r}; expected one of "
                f"{', '.join(n for n, s in CHANNELS.items() if s.target == 'node')}."
            )
        shown = {tuple(places): str(name) for name, places in nodes or () if name}
        if not shown:
            raise ValueError("An effect preview needs at least one node.")
        if not fps or float(fps) <= 0:
            raise ValueError("An effect preview needs the rate its keys are quoted in.")
        ramp = [(float(frame) / float(fps), float(value), "linear") for frame, value in keys]
        if len(ramp) < 2:
            raise ValueError("An effect preview needs a ramp of at least two keys.")
        ramp = EffectKeys.cut(ramp, max(t for t, _v, _i in ramp))
        tracks = []
        for places, name in shown.items():
            track: Dict[str, Any] = {"node": name, "node" + RecordSpec.PATH: list(places)}
            if spec.color_stops is not None:
                for key, rgb in zip(spec.color_stops.keys, colors or ()):
                    if rgb is not None:
                        track[key] = [float(c) for c in list(rgb)[:3]]
            if len(track) > 2:
                tracks.append(track)
        curves = [
            {"clip": "", "target": name, "target" + RecordSpec.PATH: list(places), "channel": channel, "keys": [list(k) for k in ramp]}
            for places, name in shown.items()
        ]
        return {
            SceneRecords.VISIBILITY.key: self._mc.build_visibility_tracks(tracks, curves=curves),
            SceneRecords.SHOTS.key: None,
        }

    @classmethod
    def _needed(cls, keys: List[Tuple[float, float, str]]) -> List[Tuple[float, float, str]]:
        """*keys* less each one the segments around it say without it: on the
        line between its neighbors, or a held value held again. A host samples
        an eased segment each frame, its straight stretches with it. A jump (two
        keys at one time) and both ends stay; every value the curve plays is kept
        to the record's own places (:attr:`VISIBILITY_TRACK_DIGITS`)."""
        from pythontk.file_utils.mesh_convert.glb.key_reduction import GlbKeyReduction

        def kind(i: int) -> str:
            return "jump" if keys[i + 1][0] == keys[i][0] else keys[i][2]

        keep = {0, len(keys) - 1} if keys else set()
        for how, run in itertools.groupby(range(len(keys) - 1), kind):
            segments = list(run)
            lo = segments[0]
            span = keys[lo : segments[-1] + 2]
            values = [(v,) for _t, v, _i in span]
            if how == "linear":
                tolerance = 10.0**-cls.VISIBILITY_TRACK_DIGITS
                kept = GlbKeyReduction._keep_linear([t for t, _v, _i in span], values, False, tolerance)
            else:
                kept = GlbKeyReduction._keep_step(values) if how == "step" else range(len(span))
            keep.update(lo + i for i in kept)
        return [keys[i] for i in sorted(keep)]
