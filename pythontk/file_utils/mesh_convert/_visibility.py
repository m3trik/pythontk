# !/usr/bin/python
# coding=utf-8
"""Animated render effects, realized as channels the GLB can play.

The ``render_effects`` record (version 3) states each effect's curve per take,
in seconds from the take's start (:meth:`_Visibility.record_curves`), and the
settings they scale. Presence (``visibility``, and ``opacity`` at 0) becomes a
STEP ``scale`` channel per clip; every material value becomes a
``KHR_animation_pointer`` channel per clip (:class:`GlbFades`).

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import itertools
import logging
import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Eager: the channel keys below are SceneRecords' own, read at class
# definition.
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.glb.edit import GlbTarget, _SamplerBatch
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
                str(entry["target"]),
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
                cut = self._needed(self._windowed([((t - first) / rate, v, i) for t, v, i in keys], span))
                if cut:
                    out.append(
                        {
                            "clip": name,
                            "target": target,
                            "channel": channel,
                            "keys": [[round(t, 6) + 0.0, v, i] for t, v, i in cut],
                        }
                    )
        return out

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
        clip on its first key floored to its grid). The target is named as the
        record names it; the writers join it to a node or a material
        (``SceneRecords.TRANSPORT.join``)."""
        curves: EffectCurves = {}
        for entry in (record or {}).get("curves") or ():
            if not isinstance(entry, dict) or not entry.get("target"):
                continue
            clip = str(entry.get("clip") or "")
            shift = float((offsets or {}).get(clip, 0.0))
            keys = [
                [round(float(k[0]) + shift, 9) + 0.0, float(k[1]), str(k[2])]
                for k in entry.get("keys") or ()
                if isinstance(k, (list, tuple)) and len(k) >= 3
            ]
            if keys:
                curves.setdefault(clip, {})[(str(entry["target"]), str(entry.get("channel")))] = keys
        return curves

    @staticmethod
    def one_take(curves: EffectCurves, gltf: Dict[str, Any]) -> EffectCurves:
        """*curves* with a file's one take (clip ``""``, a file with no shots)
        named as the GLB's one animation, the clip it is."""
        if "" not in curves:
            return curves
        names = [str(a.get("name") or "") for a in gltf.get("animations") or ()]
        if len(names) != 1 or names[0] in curves:
            return curves
        out = dict(curves)
        out[names[0]] = out.pop("")
        return out

    @staticmethod
    def channels_view(record: Optional[Dict[str, Any]], curves: EffectCurves) -> Optional[Dict[str, Any]]:
        """The per-target plan the GLB writers build from: each target
        *curves* animate (in any clip) an entry naming the ``channels`` it
        plays, its settings the *record*'s entry of its name -- an entry made
        for a target with curves and no settings. ``None`` for no record."""
        if not isinstance(record, dict):
            return None
        transport = SceneRecords.TRANSPORT

        def settings(entry: Dict[str, Any]) -> Dict[str, Any]:
            return {k: v for k, v in entry.items() if k != "channels"}

        tracks = {
            str(t["node"]): settings(t) for t in record.get("tracks") or () if isinstance(t, dict) and t.get("node")
        }
        materials = {
            str(m["material"]): settings(m)
            for m in record.get("materials") or ()
            if isinstance(m, dict) and m.get("material")
        }
        for target, channel in (key for per_clip in curves.values() for key in per_clip):
            if channel in transport.node_channels:
                held = tracks.setdefault(target, {"node": target})
            elif channel in transport.material_channels:
                held = materials.setdefault(target, {"material": target})
            else:
                continue
            named = held.setdefault("channels", [])
            if channel not in named:
                named.append(channel)
        view = dict(record)
        view["tracks"] = list(tracks.values())
        if materials:
            view["materials"] = list(materials.values())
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
            *curves* with ``""`` named as the clip it plays in
            (:meth:`one_take`), and ``{clip: seconds}`` for each clip made.
        """
        animation = self._mc._animation
        named = [clip for clip in curves if clip]
        have = {str(a.get("name") or "") for a in gltf.get("animations") or ()}
        made = [clip for clip in named if clip not in have]
        if made:
            animation._synthesize_clips(gltf, named)
        if "" in curves and not gltf.get("animations"):
            made.append(str(animation._synthesize_clips(gltf)[0]["name"]))
        curves = self.one_take(curves, gltf)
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
        from pythontk.file_utils.mesh_convert.glb.fades import GlbFades

        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            record = self._mc.glb_record(gltf, SceneRecords.VISIBILITY)
            if curves is None:
                curves = self.record_curves(record)
            curves = self.one_take(curves or {}, gltf)
            record = self.channels_view(record, curves)
            if record is None or not curves:
                return None
            animations = gltf.get("animations") or []
            nodes = gltf.get("nodes") or []
            paths = GlbFades._paths(gltf)
            batch = _SamplerBatch()
            planned: List[Tuple[Dict[str, Any], int, int, int, int]] = []
            missing: Set[str] = set()
            tied: Set[str] = set()
            conflicted: Set[str] = set()
            baked: Set[str] = set()
            gated: Set[str] = set()
            clips: Set[str] = set()
            presence = set(SceneRecords.TRANSPORT.stepped) | {"opacity"}
            for animation in animations:
                clip = str(animation.get("name") or "")
                per_clip = curves.get(clip) or {}
                end = self._mc._animation._animation_time_span(edit, animation)[1]
                taken = {
                    (c.get("target") or {}).get("node")
                    for c in (animation.get("channels") or [])
                    if (c.get("target") or {}).get("path") == "scale"
                }
                for track in record.get("tracks") or ():
                    if not isinstance(track, dict) or not track.get("node"):
                        continue
                    node = str(track["node"])
                    # The record names the node as its host does, and the
                    # node its curves play on is the one the name states
                    # (``SceneRecords.TRANSPORT.join``).
                    named = presence & set(track.get("channels") or ())
                    visibility = per_clip.get((node, "visibility")) if "visibility" in named else None
                    opacity = per_clip.get((node, "opacity")) if "opacity" in named else None
                    if not visibility and not opacity:
                        continue
                    runs = GlbFades._presence_runs(visibility, opacity)
                    if not runs or all(on for _t, on in runs):
                        continue  # present for the whole clip: the default
                    indices, status = SceneRecords.TRANSPORT.join(node, paths)
                    if not indices:
                        (tied if status == "ambiguous" else missing).add(node)
                        continue
                    last = max(
                        float(k[0]) for k in (visibility or []) + (opacity or [])
                    )
                    tail = max(float(end or 0.0), last, runs[-1][0])
                    if tail > runs[-1][0]:
                        runs = runs + [(tail, runs[-1][1])]
                    times = [max(0.0, t) for t, _v in runs]
                    placed = GlbFades._strictly_increasing(
                        list(zip(times, [v for _t, v in runs]))
                    )
                    for index in indices:
                        if index in taken:
                            conflicted.add(node)
                            continue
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
                        output: List[float] = []
                        for _t, on in placed:
                            output.extend(float(base[axis]) * on for axis in range(3))
                        stamps = [t for t, _v in placed]
                        flags = batch.slot([1 if on else 0 for _t, on in placed], batch.UNSIGNED_BYTE)
                        planned.append((animation, index, batch.slot(stamps), batch.slot(output), flags))
                        gated.add(node)
                        clips.add(clip)
            self._report_skips(missing, conflicted, baked, tied)
            if not planned:
                return None
            if not batch.commit(edit):
                logger.warning(
                    "Visibility: this GLB's buffer is external, so the gates have "
                    "nowhere to live -- presence not applied."
                )
                return None
            # Each gate twice: a stepped scale, which every viewer plays, and
            # KHR_node_visibility's own flag (a STEP channel of unsigned
            # bytes, as KHR_animation_pointer requires of a bool), which a
            # viewer that reads it plays without the scale.
            for animation, index, in_slot, out_slot, flag_slot in planned:
                sampler = batch.sampler(animation, in_slot, out_slot, "VEC3", "STEP")
                flagged = batch.sampler(animation, in_slot, flag_slot, "SCALAR", "STEP")
                node_extensions = nodes[index].setdefault("extensions", {})
                node_extensions.setdefault(self.NODE_VISIBILITY, {"visible": True})
                animation.setdefault("channels", []).extend(
                    [
                        {"sampler": sampler, "target": {"node": index, "path": "scale"}},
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
                        },
                    ]
                )
            used = gltf.setdefault("extensionsUsed", [])
            used += [name for name in (self.NODE_VISIBILITY, "KHR_animation_pointer") if name not in used]
            edit.dirty = True
            logger.info(
                "Visibility: %d node(s) gated across %d clip(s) via %d STEP scale "
                "channel(s) -- presence now plays in any glTF viewer.",
                len(gated),
                len(clips),
                len(planned),
            )
            return {"nodes": len(gated), "channels": len(planned), "clips": len(clips)}

    @staticmethod
    def _report_skips(
        missing: Set[str], conflicted: Set[str], baked: Set[str], tied: Set[str] = frozenset()
    ) -> None:
        """Name every node that asked for a gate and did not get one."""
        if tied:
            logger.warning(
                "Visibility: %d keyed node(s) name a node several nodes share "
                "(%s) -- never guessed, no gate written. Give each node its own "
                "name.",
                len(tied),
                ", ".join(sorted(tied)),
            )
        if missing:
            logger.warning(
                "Visibility: %d keyed node(s) are not in this GLB (%s) -- they "
                "will be visible for the whole deliverable.",
                len(missing),
                ", ".join(sorted(missing)),
            )
        if conflicted:
            logger.warning(
                "Visibility: %d node(s) already carry a scale animation (%s), so "
                "their presence gate was NOT written -- they stay visible.",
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
            curves = self.one_take(curves or {}, edit.gltf)
            record = self.channels_view(record, curves)
            if record is None or not curves:
                return None
            return GlbFades.apply_curves(edit, record, curves)

    # ---------------------------------------------------------------- preview
    def effect_preview_channels(
        self,
        nodes: Sequence[str],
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
        names = list(dict.fromkeys(str(n) for n in nodes or () if n))
        if not names:
            raise ValueError("An effect preview needs at least one node.")
        if not fps or float(fps) <= 0:
            raise ValueError("An effect preview needs the rate its keys are quoted in.")
        ramp = [(float(frame) / float(fps), float(value), "linear") for frame, value in keys]
        if len(ramp) < 2:
            raise ValueError("An effect preview needs a ramp of at least two keys.")
        ramp = self._windowed(ramp, max(t for t, _v, _i in ramp))
        tracks = []
        for name in names:
            track: Dict[str, Any] = {"node": name}
            if spec.color_stops is not None:
                for key, rgb in zip(spec.color_stops.keys, colors or ()):
                    if rgb is not None:
                        track[key] = [float(c) for c in list(rgb)[:3]]
            if len(track) > 1:
                tracks.append(track)
        curves = [
            {"clip": "", "target": name, "channel": channel, "keys": [list(k) for k in ramp]}
            for name in names
        ]
        return {
            SceneRecords.VISIBILITY.key: self._mc.build_visibility_tracks(tracks, curves=curves),
            SceneRecords.SHOTS.key: None,
        }

    @staticmethod
    def _value_at(keys: List[Tuple[float, float, str]], time: float) -> Tuple[float, str]:
        """``(value, interpolation)`` the time-ordered *keys* hold at *time*:
        the last key at or before it (ties: the later), its segment's
        interpolation carried; a step's value held, else interpolated toward
        the next key; the first key's value before it, the last's after."""
        prev = None
        for key in keys:
            if key[0] <= time:
                prev = key
                continue
            if prev is None:
                return key[1], "linear"
            if prev[2] == "step":
                return prev[1], prev[2]
            span = key[0] - prev[0]
            return prev[1] + (key[1] - prev[1]) * (time - prev[0]) / span, prev[2]
        return prev[1], prev[2]

    @classmethod
    def _windowed(
        cls, keys: List[Tuple[float, float, str]], end: Optional[float] = None
    ) -> List[Tuple[float, float, str]]:
        """*keys* (seconds, from the window's start) cut to ``[0, end]``.

        A key before 0 gives way to one at 0 holding the curve's value there
        (glTF has no time before 0). With an *end* -- a clip of a shot, which
        spans its shot -- both ends are pinned at the value the curve holds
        there, so the curve covers the clip whatever it keys inside it; with
        none the curve keeps its own extent after 0, as an animated write's
        one take carries it."""
        keys = sorted(keys, key=lambda k: k[0])
        if not keys:
            return []
        out = [k for k in keys if k[0] >= 0.0 and (end is None or k[0] <= end)]
        pin = end is not None or keys[0][0] < 0.0
        if pin and not (out and out[0][0] == 0.0):
            out.insert(0, (0.0, *cls._value_at(keys, 0.0)))
        if end is not None and out[-1][0] < end:
            out.append((float(end), cls._value_at(keys, end)[0], "linear"))
        return out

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
