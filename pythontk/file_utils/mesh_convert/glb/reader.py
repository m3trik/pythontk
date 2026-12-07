# !/usr/bin/python
# coding=utf-8
"""Read-only structured access to a GLB: accessors, animation sampling, worlds.

The inspection half of the ``mesh_convert`` family. :class:`GlbEdit` owns
container parsing, :class:`MeshConvert` the *editing*;
:class:`GlbClips`/:class:`GlbFades` rewrite
animation; this module only ever **reads** — it decodes accessors of every
component type, evaluates animation samplers (LINEAR / STEP / CUBICSPLINE) at
arbitrary times, and composes node world matrices, which is what deliverable
verification and world-space spot probes need and none of the writers expose.

Proven against production: the world composition here reproduced live-Maya
world positions to under 2 mm across a 2,480-node assembly, and caught a
7.5 cm export defect the DCC's own log never mentioned.
"""

import math
import struct
from bisect import bisect_left
from collections import Counter
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from pythontk.file_utils.mesh_convert._take_setups import Take, TakeSetups
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, Track
from pythontk.math_utils.quaternion import Quaternion


class _GlbReaderInternal:
    """Decode tables and matrix math for :class:`GlbReader`."""

    # ---- animation sampler decode -----------------------------------------

    @staticmethod
    def _sampler_frames(
        times: Sequence[Sequence[float]],
        values: Sequence[Sequence[float]],
        interpolation: str,
    ) -> Optional[List[Tuple[float, ...]]]:
        """One flat pose tuple per key time, or ``None`` if the pair is unusable.

        An output accessor holds more than one element per key whenever the
        target does: ``weights`` carries one scalar per morph target, and
        CUBICSPLINE triples everything into (in-tangents, values,
        out-tangents) per the spec's ``a1..an v1..vn b1..bn`` layout. Both
        are folded here so callers compare like with like -- a plain
        ``len(values) == len(times)`` test silently skips every morph-target
        channel in the file.
        """
        count = len(times)
        if not count or len(values) % count:
            return None
        per_key = len(values) // count
        if interpolation == "CUBICSPLINE":
            if per_key % 3:
                return None
            width = per_key // 3
            # The tangents are not the pose; take the middle third.
            lo, hi = width, 2 * width
        else:
            lo, hi = 0, per_key
        return [
            tuple(
                c
                for element in values[i * per_key + lo : i * per_key + hi]
                for c in element
            )
            for i in range(count)
        ]

    @staticmethod
    def _moving_span(
        poses: Sequence[Sequence[float]], tolerance: float
    ) -> Optional[Tuple[int, int]]:
        """Key indices bracketing the motion in *poses*, or ``None`` if static.

        Trims the leading and trailing HOLDS -- the run of keys still at the
        opening pose, and the run already at the closing pose -- rather than
        looking for change between neighbors.

        The neighbor test this replaces could not see motion that accumulates
        below *tolerance*: measured, 400 keys stepping 0.0005 each (half the
        1e-3 default) travel 0.2 m over 13 seconds and every individual step
        is under the threshold, so the whole pan read as static. The same
        0.2 m as one jump was detected -- the answer depended on how the
        motion was distributed rather than on whether it happened. Comparing
        against the resting pose at each end has no such blind spot, and
        still brackets a single discrete move exactly as before.
        """
        count = len(poses)
        if count < 2:
            return None

        def apart(a, b) -> bool:
            return any(abs(x - y) > tolerance for x, y in zip(a, b))

        first, opening = 0, poses[0]
        while first + 1 < count and not apart(poses[first + 1], opening):
            first += 1
        last, closing = count - 1, poses[-1]
        while last - 1 >= 0 and not apart(poses[last - 1], closing):
            last -= 1
        return (first, last) if first < last else None

    @staticmethod
    def _sampler(
        times: Sequence[float],
        values: Sequence[Tuple[float, ...]],
        interpolation: str,
        path: str,
    ) -> Callable[[float], Tuple[float, ...]]:
        """The channel of *path* as a function of time in seconds: one value a
        key (a cubic spline's value row), as :meth:`GlbReader.sample` reads
        it."""

        def at(time: float) -> Tuple[float, ...]:
            if time <= times[0]:
                return tuple(values[0])
            if time >= times[-1]:
                return tuple(values[-1])
            hi = bisect_left(times, time)
            # Key times are stored as float32 while callers compute *time* in
            # double (``(frame - zero) / fps``), so a sample landing exactly ON
            # a key can fall a few ULPs short of it -- measured at 6.4e-08 s for
            # frame 356 of a 30 fps clip. An exact compare then holds the
            # PREVIOUS key, which on a STEP channel (how visibility ships, as
            # zero-scale keys) reads as a one-frame pop that is not in the file.
            # The tolerance is relative because float32 keeps ~7 significant
            # digits, so the absolute error grows with the clip length.
            on_key = abs(times[hi] - time) <= 1e-6 + abs(time) * 1e-6
            if on_key or interpolation == "STEP":
                return tuple(values[hi if on_key else hi - 1])
            lo = hi - 1
            u = (time - times[lo]) / (times[hi] - times[lo])
            if path == "rotation":
                return Quaternion.slerp(values[lo], values[hi], u)
            return tuple(a + (b - a) * u for a, b in zip(values[lo], values[hi]))

        return at

    # ---- matrix math ------------------------------------------------------
    #
    # Convention: a matrix is four row-lists, world = local x parentWorld,
    # translation in row 3. This is the transpose-view of glTF's column-major
    # flat arrays — reshaping a glTF ``node.matrix`` four floats at a time
    # yields exactly these rows, and composing child-then-parent in this view
    # equals glTF's parent-then-child in column-major. Verified against a DCC
    # ground truth (sub-2 mm over thousands of samples), so keep the
    # convention; "fixing" it to column-major flips every product below.

    @staticmethod
    def _identity() -> List[List[float]]:
        return [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]

    @staticmethod
    def _mat_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
        return [
            [sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)]
            for r in range(4)
        ]

    @staticmethod
    def _trs_matrix(
        t: Sequence[float], r: Sequence[float], s: Sequence[float]
    ) -> List[List[float]]:
        """Compose translation / rotation-quaternion / scale into row form."""
        # Row form: the column-vector matrix, transposed.
        rot = [list(col) for col in zip(*Quaternion.to_matrix(Quaternion.normalize(r)))]
        m = _GlbReaderInternal._identity()
        for r_ in range(3):
            for c in range(3):
                m[r_][c] = rot[r_][c] * s[r_]
        m[3][0], m[3][1], m[3][2] = t[0], t[1], t[2]
        return m

    @staticmethod
    def _rows_from_flat(flat: Sequence[float]) -> List[List[float]]:
        return [list(flat[i : i + 4]) for i in (0, 4, 8, 12)]


class GlbReader(_GlbReaderInternal):
    """Read-only GLB inspector: accessors, animation evaluation, node worlds.

    Wraps :class:`GlbEdit` — one container parser in the
    ecosystem — and never marks the session dirty, so nothing here can write.

    Example:
        >>> reader = GlbReader.load("asset.glb")
        >>> reader.counts()["nodes"]
        2480
        >>> reader.world_position("hand_L", time=1.5)
        (-0.554, 1.054, 2.174)
    """

    #: What a take moves of a node: its transform, and its presence.
    TAKE_PATHS = ("translation", "rotation", "scale", "visible")

    def __init__(self, edit: "GlbEdit"):
        """Wrap an already-open :class:`GlbEdit` session.

        Parameters:
            edit: An open GLB session (see :meth:`load` for the path form).
                The reader holds it for lazy BIN access and never sets
                ``dirty``.
        """
        self._edit = edit
        self.gltf: Dict[str, Any] = edit.gltf
        self.path: Optional[str] = getattr(edit, "path", None)
        self._parents: Optional[Dict[int, int]] = None
        self._names: Optional[Dict[str, int]] = None
        self._repeats: Optional[Counter] = None

    @classmethod
    def load(cls, path: str) -> "GlbReader":
        """Open *path* read-only and return a reader.

        Uses :meth:`GlbEdit.read` — the single owner of GLB
        container parsing — rather than a second parser. The session is
        read-only by construction (nothing here sets ``dirty``), so no
        write-on-close context is needed.
        """
        return cls(GlbEdit.read(path))

    # ---- structure --------------------------------------------------------

    def counts(self) -> Dict[str, int]:
        """Section lengths for the usual census keys (missing -> 0)."""
        return {
            key: len(self.gltf.get(key) or [])
            for key in (
                "scenes",
                "nodes",
                "meshes",
                "materials",
                "images",
                "textures",
                "skins",
                "animations",
                "cameras",
                "accessors",
            )
        }

    def image_mimes(self) -> Dict[str, int]:
        """``{mimeType: count}`` over ``images`` (missing type -> "?")."""
        out: Dict[str, int] = {}
        for image in self.gltf.get("images") or []:
            mime = image.get("mimeType") or "?"
            out[mime] = out.get(mime, 0) + 1
        return out

    def extensions(self) -> Tuple[List[str], List[str]]:
        """``(extensionsUsed, extensionsRequired)`` (each possibly empty)."""
        return (
            list(self.gltf.get("extensionsUsed") or []),
            list(self.gltf.get("extensionsRequired") or []),
        )

    def skins_summary(self) -> Dict[str, int]:
        """Counts the skin checks need: skins, with-IBM, skinned mesh nodes."""
        skins = self.gltf.get("skins") or []
        return {
            "skins": len(skins),
            "with_inverse_bind_matrices": sum(
                1 for s in skins if "inverseBindMatrices" in s
            ),
            "skinned_nodes": sum(
                1 for n in self.gltf.get("nodes") or [] if "skin" in n
            ),
        }

    # ---- accessors --------------------------------------------------------

    def accessor(self, index: int) -> Optional[List[Tuple[float, ...]]]:
        """Decode accessor *index* into element tuples, or ``None``.

        Every component type is supported (unlike :class:`GlbClips`'
        deliberately FLOAT-only fast path); interleaved ``byteStride`` is
        honored. ``None`` for a sparse accessor, an out-of-range index, a
        missing bufferView, a view whose bytes are not this file's BIN (another
        buffer, an external buffer 0, a compressed view --
        :meth:`GlbEdit.bin_view`), or a BIN too short for the promised
        count — callers treat ``None`` as "unreadable", never as empty.
        Integer values are returned raw (``normalized`` is not applied).
        """
        accessors = self.gltf.get("accessors") or []
        if not isinstance(index, int) or not 0 <= index < len(accessors):
            return None
        acc = accessors[index] or {}
        if "sparse" in acc:
            return None
        spec = GlbEdit.ACCESSOR_COMPONENT_TYPES.get(acc.get("componentType"))
        width = GlbEdit.ACCESSOR_TYPE_COUNT.get(acc.get("type"))
        view = GlbEdit.bin_view(self.gltf, acc)
        if spec is None or width is None or view is None:
            return None
        blob = self._edit.bin_data
        if blob is None:
            return None
        fmt, size = spec
        base = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        count = int(acc.get("count", 0))
        stride = int(view.get("byteStride") or 0) or width * size
        end = base + (count - 1) * stride + width * size if count else base
        if end > len(blob):
            return None
        try:
            return [
                struct.unpack_from(f"<{width}{fmt}", blob, base + i * stride)
                for i in range(count)
            ]
        except struct.error:
            return None

    # ---- animation --------------------------------------------------------

    def animations(self) -> List[str]:
        """Clip names, in file order (unnamed -> ``"<i>"``)."""
        return [
            a.get("name") or str(i)
            for i, a in enumerate(self.gltf.get("animations") or [])
        ]

    def animation(self, key: Union[int, str]) -> Optional[Dict[str, Any]]:
        """The animation dict for an index or name, or ``None``."""
        anims = self.gltf.get("animations") or []
        if isinstance(key, int):
            return anims[key] if 0 <= key < len(anims) else None
        for a in anims:
            if a.get("name") == key:
                return a
        return None

    def clip_spans(self, fps: float = 30.0) -> Dict[str, Tuple[float, float, int]]:
        """Per clip: ``(min_seconds, max_seconds, end_frame)``.

        Read from input-accessor ``min``/``max`` fields — no BIN decode —
        so it is safe on a file whose geometry never loads.
        """
        out: Dict[str, Tuple[float, float, int]] = {}
        for i, anim in enumerate(self.gltf.get("animations") or []):
            low, high = self._span(anim)
            out[anim.get("name") or str(i)] = (low, high, round(high * fps))
        return out

    def _span(self, anim: Dict[str, Any]) -> Tuple[float, float]:
        """*anim*'s first and last key times, in seconds, as its inputs state
        them."""
        accessors = self.gltf.get("accessors") or []
        inputs = [accessors[s["input"]] for s in anim.get("samplers") or [] if "input" in s]
        lows = [a["min"][0] for a in inputs if a.get("min")]
        highs = [a["max"][0] for a in inputs if a.get("max")]
        return min(lows, default=0.0), max(highs, default=0.0)

    def motion_span(
        self, key: Union[int, str], tolerance: float = 1e-3
    ) -> Optional[Tuple[float, float]]:
        """The clip's MOTION extent in seconds: ``(low, high)``, or ``None``.

        Key extent is not play extent. A bake writes keys across the whole
        range it is handed, so a clip routinely carries a held pose at one
        or both ends -- frames that occupy the timeline without animating
        anything. This walks each sampler's decoded outputs and reports the
        span between the first and last key where some channel actually
        changes, dropping those holds. ``None`` when nothing moves at all.

        *tolerance* is an absolute per-component threshold. The default
        1e-3 is below visibility on every animated path in a glTF: 1 mm of
        translation (the unit is meters), 0.1% of scale, and ~0.11 degrees
        of quaternion rotation. Bake residue lands well under it; real
        motion does not.

        Decodes BIN data for the named clip only -- pay for it once a
        cheaper extent test has already flagged something.

        Parameters:
            key (int/str): Animation index or clip name.
            tolerance (float): Per-component change treated as movement.

        Returns:
            tuple/None: ``(min_seconds, max_seconds)``, or ``None`` when the
            clip is static (or unreadable).
        """
        # Morph-target `weights` and CUBICSPLINE both pack several elements
        # per key; `_sampler_frames` folds them so every path is comparable.
        anim = self.animation(key)
        if anim is None:
            return None
        lows: List[float] = []
        highs: List[float] = []
        for sampler in anim.get("samplers") or []:
            times = self.accessor(sampler.get("input"))
            values = self.accessor(sampler.get("output"))
            if not times or not values:
                continue
            poses = self._sampler_frames(
                times, values, sampler.get("interpolation") or "LINEAR"
            )
            if poses is None:
                continue
            span = self._moving_span(poses, tolerance)
            if span is not None:
                first, last = span
                lows.append(times[first][0])
                highs.append(times[last][0])
        if not lows:
            return None
        return min(lows), max(highs)

    def channel_table(self, key: Union[int, str]) -> List[Dict[str, Any]]:
        """One row per channel: node index/name, path, interpolation, keys."""
        anim = self.animation(key)
        if anim is None:
            return []
        nodes = self.gltf.get("nodes") or []
        accessors = self.gltf.get("accessors") or []
        rows = []
        for channel in anim.get("channels") or []:
            target = channel.get("target") or {}
            sampler = (anim.get("samplers") or [])[channel.get("sampler", -1)]
            node_index = target.get("node")
            acc = accessors[sampler["input"]] if "input" in sampler else {}
            rows.append(
                {
                    "node": node_index,
                    "name": (
                        nodes[node_index].get("name")
                        if isinstance(node_index, int) and node_index < len(nodes)
                        else None
                    ),
                    "path": target.get("path"),
                    "interpolation": sampler.get("interpolation") or "LINEAR",
                    "keys": int(acc.get("count", 0)),
                }
            )
        return rows

    def sample(
        self,
        key: Union[int, str],
        node: Union[int, str],
        path: str,
        time: float,
    ) -> Optional[Tuple[float, ...]]:
        """Evaluate one channel at *time* seconds, or ``None`` when absent.

        LINEAR interpolates -- a ``rotation`` spherically, along the shorter
        arc, as glTF states (:meth:`Quaternion.slerp`); STEP holds the
        previous key; CUBICSPLINE reads the value row (``values[1::3]``,
        matching :class:`GlbClips`) and interpolates it the LINEAR way --
        tangential easing is not reconstructed, which is exact at the keys and
        conservative between them. Times outside the sampled range clamp to
        the end keys.
        """
        anim = self.animation(key)
        index = self.node_index(node) if isinstance(node, str) else node
        if anim is None or index is None:
            return None
        for channel in anim.get("channels") or []:
            target = channel.get("target") or {}
            if target.get("node") != index or target.get("path") != path:
                continue
            sampler = (anim.get("samplers") or [])[channel.get("sampler", 0)]
            times = self.accessor(sampler.get("input"))
            values = self.accessor(sampler.get("output"))
            if not times or values is None:
                return None
            flat = [t[0] for t in times]
            interpolation = str(sampler.get("interpolation") or "LINEAR")
            if interpolation == "CUBICSPLINE":
                if len(values) != 3 * len(flat):
                    return None
                values = values[1::3]
            if len(values) != len(flat):
                return None
            return self._sampler(flat, values, interpolation, path)(time)
        return None

    # ---- takes ------------------------------------------------------------

    def _clip_tracks(self, anim: Dict[str, Any]) -> Dict[Tuple[int, str], Track]:
        """*anim*'s channels of a node's transform and presence, as ``{(node,
        path): (times, values, interpolation)}``: *path* ``translation``,
        ``rotation``, ``scale`` (a presence gate's left out) or ``visible``."""
        nodes = self.gltf.get("nodes") or []
        samplers = anim.get("samplers") or []
        tracks: Dict[Tuple[int, str], Track] = {}
        for channel in anim.get("channels") or []:
            target = channel.get("target") or {}
            node, path = target.get("node"), target.get("path")
            if path == "pointer":
                node, path = GlbEdit.shown_node(target), "visible"
            if not isinstance(node, int) or not 0 <= node < len(nodes) or path not in self.TAKE_PATHS:
                continue
            sampler = samplers[channel.get("sampler", 0)]
            times, values = self.accessor(sampler.get("input")), self.accessor(sampler.get("output"))
            interpolation = str(sampler.get("interpolation") or "LINEAR")
            rows = self._sampler_frames(times, values, interpolation) if times and values else None
            if rows is None:
                raise ValueError(f"{anim.get('name') or 'a clip'}: the {path} keys of {self.label(node)} cannot be read")
            tracks[(node, path)] = ([t[0] for t in times], rows, interpolation)
        return {
            (node, path): track
            for (node, path), track in tracks.items()
            if path != "scale" or not GlbEdit.is_presence_gate(nodes[node], track, tracks.get((node, "visible")))
        }

    def label(self, node: int) -> str:
        """The name node *node* is told by: its own, ``name#index`` where more
        than one node carries it."""
        name = (self.gltf.get("nodes") or [])[node].get("name") or str(node)
        if self._repeats is None:
            self._repeats = Counter(n.get("name") for n in self.gltf.get("nodes") or [])
        return f"{name}#{node}" if self._repeats[name] > 1 else name

    def moving_nodes(self, key: Union[int, str], tolerance: float = 1e-5) -> List[int]:
        """The nodes a clip moves, shows or hides: each with a keyed transform,
        or ``KHR_node_visibility``, whose values differ.

        Parameters:
            key: Animation index or clip name.
            tolerance: Below this a value did not change: meters of the world
                for a translation, else a component's own.

        Raises:
            ValueError: A channel's keys cannot be read.
        """

        def signed(values: Sequence[Sequence[float]]) -> List[Sequence[float]]:
            """Turns by the quaternion on the first one's side: one and its
            negative are the same rotation."""
            first = values[0]
            return [q if sum(a * b for a, b in zip(q, first)) >= 0.0 else [-v for v in q] for q in values]

        found = [
            node
            for (node, path), (_times, values, _held) in self._clip_tracks(self.animation(key) or {}).items()
            if any(
                (max(column) - min(column)) * self._meters(node, path) > tolerance
                for column in zip(*(signed(values) if path == "rotation" else values))
            )
        ]
        return list(dict.fromkeys(found))

    def _meters(self, node: int, path: str) -> float:
        """What a unit of *node*'s *path* is in the world, at rest: a
        translation's the scale of what it stands under, in meters; 1 of any
        other."""
        above = self.parent_of(node) if path == "translation" else None
        if above is None:
            return 1.0
        return max(math.hypot(*row[:3]) for row in self.world_matrix(above)[:3])

    def take_setup_jumps(self, fps: float = 30.0, hold: float = 1.0, tolerance: float = 1e-3) -> List[Dict[str, Any]]:
        """The clips that end on the NEXT clip's setup, as
        :meth:`FbxFile.take_setup_jumps` says it of an FBX's takes: the clips
        in the file's order, a node the next clip leaves alone starting it at
        rest.

        Parameters:
            fps: The rate the clips were keyed at (the ``animation`` record's).
            hold: The longest a jumped-to pose may show, in seconds, and still
                be read as the next clip's setup.
            tolerance: Below this, in centimeters, degrees or scale, a value
                did not change.

        Returns:
            One ``{take, next, target, frame, shown, properties}`` per clip and
            node: *target* the node's :meth:`label`, *frame* counted from the
            clip's start, *properties* ``translation`` / ``rotation`` /
            ``scale``.

        Raises:
            ValueError: *hold* is negative, or a channel's keys cannot be read.
        """
        if hold < 0:
            raise ValueError(f"hold is a duration in seconds, got {hold}")
        nodes = self.gltf.get("nodes") or []
        animations = self.gltf.get("animations") or []
        tracks = [
            {key: track for key, track in self._clip_tracks(anim).items() if key[1] != "visible"} for anim in animations
        ]
        used = sorted({key for clip in tracks for key in clip})
        units = {(self.label(node), path): self._meters(node, path) for node, path in used}
        rest = {"translation": (0.0, 0.0, 0.0), "rotation": (0.0, 0.0, 0.0, 1.0), "scale": (1.0, 1.0, 1.0)}

        def framed(index: int) -> Take:
            channels = {}
            for node, path in used:
                track = tracks[index].get((node, path))
                if track is None:
                    value = tuple(nodes[node].get(path) or rest[path])
                    read = partial(lambda held, _frame: held, value)
                else:
                    sample = self._sampler(*track, path)
                    read = partial(lambda at, frame: at(frame / fps), sample)
                channels[(self.label(node), path, "")] = read
            return Take(self.animations()[index], int(round(self._span(animations[index])[1] * fps)), channels)

        def differs(channel, a, b) -> bool:
            if channel[1] == "rotation":
                turn = Quaternion.multiply(a, Quaternion.conjugate(b))
                return math.degrees(2.0 * math.asin(min(1.0, math.hypot(*turn[:3])))) > tolerance
            unit = units[channel[:2]] * (100.0 if channel[1] == "translation" else 1.0)
            return any(abs(x - y) * unit > tolerance for x, y in zip(a, b))

        return TakeSetups.jumps([framed(i) for i in range(len(animations))], int(round(hold * fps)), differs)

    def nan_findings(self, huge: float = 1e7, deep: bool = False) -> List[str]:
        """Animation outputs that are NaN or beyond *huge* world units.

        Two tiers, because writers differ in whether a NaN datum poisons the
        stamped accessor bounds (many min/max implementations simply skip
        NaN): the default reads ``min``/``max`` fields only — free on any
        file size — and ``deep=True`` additionally DECODES every animation
        output accessor and scans the values themselves. Deep never touches
        geometry, so even on a production file it costs megabytes, not the
        mesh. Returns human-readable findings; empty means clean.
        """
        findings: List[str] = []
        accessors = self.gltf.get("accessors") or []
        for i, anim in enumerate(self.gltf.get("animations") or []):
            name = anim.get("name") or str(i)
            for j, sampler in enumerate(anim.get("samplers") or []):
                index = sampler.get("output")
                acc = (
                    accessors[index]
                    if isinstance(index, int) and 0 <= index < len(accessors)
                    else {}
                )
                for bound in ("min", "max"):
                    for value in acc.get(bound) or []:
                        if value != value or abs(value) > huge:
                            findings.append(
                                f"clip {name!r} sampler {j} {bound} = {value!r}"
                            )
                            break
                if not deep:
                    continue
                values = self.accessor(index)
                for element in values or []:
                    if any(v != v or abs(v) > huge for v in element):
                        findings.append(
                            f"clip {name!r} sampler {j} value = {element!r}"
                        )
                        break
        return findings

    # ---- hierarchy / worlds ------------------------------------------------

    def node_index(self, name: str) -> Optional[int]:
        """First node index with *name*, or ``None``."""
        if self._names is None:
            self._names = {}
            for i, node in enumerate(self.gltf.get("nodes") or []):
                self._names.setdefault(node.get("name"), i)
        return self._names.get(name)

    def parent_of(self, index: int) -> Optional[int]:
        """Parent node index, or ``None`` for a root. A LOD group's lower level
        (MSFT_lod keeps it out of the tree) answers its LOD0's parent."""
        if self._parents is None:
            from pythontk.file_utils.mesh_convert.glb.lods import GlbLods

            self._parents = GlbLods.parents(self.gltf.get("nodes") or [])
        return self._parents.get(index)

    def local_matrix(
        self,
        index: int,
        time: Optional[float] = None,
        animation: Union[int, str, None] = None,
    ) -> List[List[float]]:
        """Node *index*'s local matrix, animated when *time* is given."""
        node = (self.gltf.get("nodes") or [])[index]
        if "matrix" in node:
            # glTF forbids animating a ``matrix`` node, so the static matrix
            # wins even when time/animation are supplied — falling through to
            # the TRS branch would sample nothing and silently compose
            # identity in place of the authored transform.
            return self._rows_from_flat(node["matrix"])
        t = r = s = None
        if time is not None and animation is not None:
            t = self.sample(animation, index, "translation", time)
            r = self.sample(animation, index, "rotation", time)
            s = self.sample(animation, index, "scale", time)
        t = t or tuple(node.get("translation") or (0.0, 0.0, 0.0))
        r = r or tuple(node.get("rotation") or (0.0, 0.0, 0.0, 1.0))
        s = s or tuple(node.get("scale") or (1.0, 1.0, 1.0))
        return self._trs_matrix(t, r, s)

    def world_matrix(
        self,
        node: Union[int, str],
        time: Optional[float] = None,
        animation: Union[int, str, None] = None,
    ) -> Optional[List[List[float]]]:
        """World matrix of *node* (name or index), or ``None`` when absent."""
        index = self.node_index(node) if isinstance(node, str) else node
        if index is None:
            return None
        m = self.local_matrix(index, time, animation)
        parent, seen = self.parent_of(index), {index}
        while parent is not None and parent not in seen:  # a malformed file's cycle ends
            seen.add(parent)
            m = self._mat_mul(m, self.local_matrix(parent, time, animation))
            parent = self.parent_of(parent)
        return m

    def world_position(
        self,
        node: Union[int, str],
        time: Optional[float] = None,
        animation: Union[int, str, None] = None,
    ) -> Optional[Tuple[float, float, float]]:
        """World-space translation of *node*, or ``None`` when absent."""
        m = self.world_matrix(node, time, animation)
        return (m[3][0], m[3][1], m[3][2]) if m else None

    def walk(self) -> Iterator[Tuple[int, Optional[str]]]:
        """Yield ``(index, name)`` for every node, in file order."""
        for i, node in enumerate(self.gltf.get("nodes") or []):
            yield i, node.get("name")


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
