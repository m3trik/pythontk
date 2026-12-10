# !/usr/bin/python
# coding=utf-8
"""What moves in a USD stage, as glTF states it: the part of
:meth:`MeshConvert.usd_to_glb` that reads time.

A stage has one timeline and no takes, so its clips are the ranges its
``animation`` record states (:class:`UsdDelivery` writes them, seconds on that
timeline), else one clip over the stage's own range. Each clip starts at 0.

A node's transform is sampled where its ops are: at each authored sample inside
the clip and at both its ends, and, between two samples a rotation (or a whole
matrix) turns across, on each frame -- USD interpolates the angles or the
matrix, glTF the quaternion, and they part ways between samples. A joint's and
a shape's weight need no such fill: USD interpolates a ``SkelAnimation`` as
glTF does.

A skeleton is glTF nodes, one per joint, and each mesh it skins a skin over the
joints that mesh names; a blend shape is a morph target. glTF skins linearly:
a dual quaternion skeleton is said.
"""

import json
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.math_utils.quaternion import Quaternion

#: ``{clip: (first, last)}`` in the stage's time codes.
Takes = Dict[str, Tuple[float, float]]


class Channel(NamedTuple):
    """One node's path over one clip, as a sampler takes it."""

    node: int
    path: str  # "translation", "rotation", "scale" or "weights"
    seconds: np.ndarray  # (N,), strictly increasing from 0
    values: np.ndarray  # (N, components)


class _UsdMotion:
    """The clips of one stage (*takes*) and what each animates, gathered node by
    node; :meth:`clips` is what the file states."""

    #: The paths of a transform, in the order :meth:`Quaternion.decompose` returns
    #: them.
    PATHS = ("translation", "rotation", "scale")

    def __init__(self, stage: Any, takes: Takes) -> None:
        self.rate = float(stage.GetTimeCodesPerSecond())
        #: A frame in time codes: what a turning segment is filled by.
        self.frame = self.rate / float(stage.GetFramesPerSecond() or self.rate)
        self.takes = takes
        # (node, path) -> {clip: (seconds, values)}, and its value at rest.
        self._tracks: Dict[Tuple[int, str], Dict[str, Tuple[np.ndarray, np.ndarray]]] = {}
        self._rest: Dict[Tuple[int, str], np.ndarray] = {}
        #: Nodes whose animated transform glTF cannot state exactly (shear).
        self.sheared: Dict[int, None] = {}

    # ----------------------------------------------------------------- takes
    @classmethod
    def takes_of(cls, stage: Any, animation: Optional[Mapping[str, Any]], name: str) -> Takes:
        """The clips *stage* plays: each shot's range the *animation* record
        states, else the stage's own range -- what its animated attributes
        cover where it states none -- as the one clip *name*; ``{}`` for a
        stage with no time in it."""
        rate = float(stage.GetTimeCodesPerSecond())
        frame = rate / float(stage.GetFramesPerSecond() or rate)

        def number(value: Any) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        def code(seconds: float) -> float:
            # A record's seconds are rounded: within a thousandth of a frame
            # of one, they are that frame, where its samples stand.
            whole = round(seconds * rate / frame) * frame
            return whole if abs(seconds * rate - whole) < 1e-3 * frame else seconds * rate

        takes: Takes = {}
        for shot in (animation or {}).get("shots") or ():
            if not isinstance(shot, Mapping) or not shot.get("clip"):
                continue
            start, end = shot.get("start"), shot.get("end")
            if number(start) and number(end) and end > start:
                takes.setdefault(str(shot["clip"]), (code(start), code(end)))
        if takes:
            return takes
        if stage.HasAuthoredTimeCodeRange() and stage.GetEndTimeCode() > stage.GetStartTimeCode():
            return {name: (float(stage.GetStartTimeCode()), float(stage.GetEndTimeCode()))}
        extent = cls._sampled_extent(stage)
        return {name: extent} if extent else {}

    @staticmethod
    def _sampled_extent(stage: Any) -> Optional[Tuple[float, float]]:
        """The first and last time code any attribute of *stage* is sampled at,
        or None where none is sampled twice."""
        lo = hi = None
        for prim in stage.Traverse():
            for attr in prim.GetAuthoredAttributes():
                if attr.GetNumTimeSamples() < 2:
                    continue
                times = attr.GetTimeSamples()
                lo = times[0] if lo is None else min(lo, times[0])
                hi = times[-1] if hi is None else max(hi, times[-1])
        return (float(lo), float(hi)) if lo is not None and hi > lo else None

    @staticmethod
    def unplaced(text: Any) -> Any:
        """The ``animation`` record *text* (JSON) without each shot's
        ``start`` and ``end``: its place on a USD's one timeline, where a
        GLB's shot is a clip of its own. *text* itself where it is no such
        record."""
        try:
            record = json.loads(text)
            shots = [{k: v for k, v in shot.items() if k not in ("start", "end")} for shot in record["shots"]]
        except (TypeError, ValueError, KeyError, AttributeError):
            return text
        return json.dumps({**record, "shots": shots})

    def codes(
        self, samples: Iterable[float], take: str, turns: Optional[Callable[[float, float], bool]] = None
    ) -> np.ndarray:
        """The time codes *take* is read at: its ends, each of *samples* inside
        it, and each frame of a segment *turns* across (``turns(a, b)``). Of
        two a GLB's 32-bit seconds cannot tell apart the later stands, being
        the state from there."""
        lo, hi = self.takes[take]
        codes = sorted({lo, hi, *(float(t) for t in samples if lo < t < hi)})
        told = 2.0 * float(np.spacing(np.float32((hi - lo) / self.rate))) * self.rate
        out = codes[:1]
        for a, b in zip(codes, codes[1:]):
            if turns is not None and b - a > self.frame * 1.001 and turns(a, b):
                whole = np.floor(a / self.frame + 1e-6) + 1
                while whole * self.frame < b - 1e-6:
                    out.append(float(whole * self.frame))
                    whole += 1
            if len(out) > 1 and b - out[-1] < told:
                out.pop()
            out.append(b)
        return np.array(out)

    def seconds(self, codes: np.ndarray, take: str) -> np.ndarray:
        """*codes* as seconds of *take*'s clip, which starts at 0."""
        return np.round((codes - self.takes[take][0]) / self.rate, 9)

    # ------------------------------------------------------------ transforms
    @staticmethod
    def moves(prim: Any) -> bool:
        """Whether *prim*'s own transform changes over time."""
        from pxr import UsdGeom

        return prim.IsA(UsdGeom.Xformable) and any(
            op.GetAttr().GetNumTimeSamples() > 1 for op in UsdGeom.Xformable(prim).GetOrderedXformOps()
        )

    def add_transform(
        self,
        node: int,
        prim: Any,
        rest: np.ndarray,
        conform: Optional[np.ndarray] = None,
        turn: Optional[np.ndarray] = None,
    ) -> None:
        """Gather *prim*'s animated transform as *node*'s: *rest* is the matrix
        (column vectors) the node holds, *conform* what it is under beside its
        parent node (a root's) and *turn* what its own axes are turned by."""
        from pxr import Gf, UsdGeom

        if not self.takes or not self.moves(prim):
            return
        xformable = UsdGeom.Xformable(prim)
        ops = [op for op in xformable.GetOrderedXformOps() if op.GetAttr().GetNumTimeSamples() > 1]
        kinds = UsdGeom.XformOp
        straight = (kinds.TypeTranslate, kinds.TypeScale)
        # A scale around another op that changes is their product, no straight
        # line either (the ops are listed outermost first).
        turning = [
            op.GetAttr()
            for index, op in enumerate(ops)
            if op.GetOpType() not in straight or (op.GetOpType() == kinds.TypeScale and index < len(ops) - 1)
        ]

        def turns(a: float, b: float) -> bool:
            return any(attr.Get(a) != attr.Get(b) for attr in turning)

        for take, (lo, hi) in self.takes.items():
            within = Gf.Interval(lo, hi)
            samples = {t for op in ops for t in op.GetAttr().GetTimeSamplesInInterval(within)}
            codes = self.codes(samples, take, turns if turning else None)
            matrices = np.array([np.array(xformable.GetLocalTransformation(t), float).T for t in codes])
            if conform is not None:
                matrices = conform @ matrices
            if turn is not None:
                matrices = matrices @ turn
            self._add_matrices(node, take, self.seconds(codes, take), matrices, rest)

    def moves_joints(self, query: Any) -> bool:
        """Whether a take moves the joints of *query*, a ``UsdSkel.SkeletonQuery``."""
        animation = query.GetAnimQuery()
        return bool(self.takes and animation and animation.JointTransformsMightBeTimeVarying())

    def add_joints(
        self, nodes: Sequence[int], query: Any, rests: np.ndarray, conform: Optional[np.ndarray] = None
    ) -> None:
        """Gather a skeleton's animated joints as *nodes*', *query* its
        ``UsdSkel.SkeletonQuery``, *rests* what each node holds and *conform*
        what a root joint with no node above it is under."""
        from pxr import Gf

        if not self.moves_joints(query):
            return
        animation = query.GetAnimQuery()
        for take, (lo, hi) in self.takes.items():
            codes = self.codes(animation.GetJointTransformTimeSamplesInInterval(Gf.Interval(lo, hi)), take)
            frames = np.array([np.array(query.ComputeJointLocalTransforms(t), float) for t in codes])  # (N, J, 4, 4)
            frames = np.swapaxes(frames, 2, 3)
            if conform is not None:
                for index in range(len(nodes)):
                    if query.GetTopology().GetParent(index) < 0:
                        frames[:, index] = conform @ frames[:, index]
            seconds = self.seconds(codes, take)
            for index, node in enumerate(nodes):
                self._add_matrices(node, take, seconds, frames[:, index], rests[index])

    def _add_matrices(
        self, node: int, take: str, seconds: np.ndarray, matrices: np.ndarray, rest: np.ndarray
    ) -> None:
        *parts, shear = Quaternion.decompose(matrices)
        if shear > 1e-4:
            self.sheared[node] = None
        *at_rest, _shear = Quaternion.decompose(rest[None])
        for path, values, still in zip(self.PATHS, parts, at_rest):
            self.add(node, path, take, seconds, values, still[0])

    def add(
        self, node: int, path: str, take: str, seconds: np.ndarray, values: np.ndarray, rest: np.ndarray
    ) -> None:
        """Gather *node*'s *path* over *take*, *rest* what the node holds."""
        self._tracks.setdefault((node, path), {})[take] = (seconds, values)
        self._rest[(node, path)] = np.asarray(rest, float)

    def switched(self, attr: Any, on: Callable[[Any], bool]) -> Dict[str, List[List[Any]]]:
        """``{clip: [[seconds, 0 or 1, "step"], ...]}`` of the token *attr*,
        *on* telling which of its values are on: held from sample to sample,
        stated at both ends of each clip."""
        from pxr import Gf

        out: Dict[str, List[List[Any]]] = {}
        for take, (lo, hi) in self.takes.items():
            codes = self.codes(attr.GetTimeSamplesInInterval(Gf.Interval(lo, hi)), take)
            rows = [[float(s), int(on(attr.Get(float(c)))), "step"] for s, c in zip(self.seconds(codes, take), codes)]
            out[take] = [row for i, row in enumerate(rows) if i in (0, len(rows) - 1) or row[1] != rows[i - 1][1]]
        return out

    # -------------------------------------------------------------- the file
    def clips(self) -> Dict[str, List[Channel]]:
        """``{clip: channels}``, every clip of the takes in order. A path no
        take moves from its rest is the node's own and needs no channel; one
        any take moves has a channel in each (a clip holds what it does not
        move, so playing one after another leaves nothing behind), a held one
        on two keys."""
        out: Dict[str, List[Channel]] = {take: [] for take in self.takes}
        for (node, path), tracks in self._tracks.items():
            rest = self._rest[(node, path)]
            if all(self._same(values, rest, path) for _s, values in tracks.values()):
                continue
            for take, (seconds, values) in tracks.items():
                if self._same(values, values[0], path):
                    seconds, values = seconds[[0, -1]], values[[0, -1]]
                out[take].append(Channel(node, path, seconds, values))
        return out

    @staticmethod
    def _same(values: np.ndarray, one: np.ndarray, path: str) -> bool:
        """Whether every row of *values* is *one* (a quaternion's sign aside)."""
        gap = np.abs(values - one)
        if path == "rotation":
            gap = np.minimum(gap.max(axis=1), np.abs(values + one).max(axis=1))
        return bool(gap.max(initial=0.0) <= 1e-7 * max(1.0, float(np.abs(one).max())))


class Skin(NamedTuple):
    """How a skeleton bends one mesh."""

    joints: List[int]  # the skeleton's joint of each the skin names
    inverse_binds: np.ndarray  # (J, 4, 4), column vectors
    indices: np.ndarray  # (points, 4)
    weights: np.ndarray  # (points, 4), each row summing to 1


class Shapes(NamedTuple):
    """The blend shapes of one mesh."""

    names: List[str]
    offsets: np.ndarray  # (shapes, points, 3)
    normals: Optional[np.ndarray]  # (shapes, points, 3), where any states them
    order: List[int]  # each shape's place in its animation's weights, -1 for none


class _UsdSkeletons:
    """The skeletons of one stage, and what each does to a mesh
    (``UsdSkel``'s own queries: joint orders mapped, inheritance resolved)."""

    #: glTF's influences per vertex in one joint set.
    INFLUENCES = 4

    def __init__(self, stage: Any, predicate: Any) -> None:
        from pxr import UsdSkel

        self._cache = UsdSkel.Cache()
        self._bound: Dict[str, Tuple[Any, Any]] = {}
        self._skins: Dict[str, Optional[Skin]] = {}
        self._shapes: Dict[str, Optional[Shapes]] = {}
        #: Skeletons that skin by dual quaternions, which glTF has no way to say.
        self.dual: Dict[str, None] = {}
        #: Meshes with a point more joints hold than glTF's one set does.
        self.trimmed: Dict[str, None] = {}
        #: Blend shapes with in-between shapes, which a morph target has none of.
        self.inbetweens: Dict[str, None] = {}
        for prim in stage.Traverse(predicate):
            if not prim.IsA(UsdSkel.Root):
                continue
            root = UsdSkel.Root(prim)
            self._cache.Populate(root, predicate)
            for binding in self._cache.ComputeSkelBindings(root, predicate):
                for target in binding.GetSkinningTargets():
                    self._bound[str(target.GetPrim().GetPath())] = (binding.GetSkeleton(), target)

    def query(self, skeleton: Any) -> Any:
        """The ``UsdSkel.SkeletonQuery`` of the Skeleton *skeleton*, or None
        where it has no joints."""
        from pxr import UsdSkel

        found = self._cache.GetSkelQuery(UsdSkel.Skeleton(skeleton))
        return found if found and len(found.GetJointOrder()) else None

    def rests(self, query: Any) -> np.ndarray:
        """The pose *query*'s joints hold in the file, ``(J, 4, 4)`` local
        matrices (column vectors): the pose of an animation that holds still,
        else the skeleton's rest, else the animation's first."""
        from pxr import Usd

        animation = query.GetAnimQuery()
        moving = bool(animation) and animation.JointTransformsMightBeTimeVarying()
        found = query.ComputeJointLocalTransforms(Usd.TimeCode.EarliestTime(), moving or not animation)
        if not found:
            found = query.ComputeJointLocalTransforms(Usd.TimeCode.EarliestTime())
        if not found:
            return np.tile(np.eye(4), (len(query.GetJointOrder()), 1, 1))
        return np.swapaxes(np.array(found, float), 1, 2)

    def skeleton_of(self, prim: Any) -> Optional[Any]:
        """The Skeleton prim the mesh *prim* is bound to, or None."""
        found = self._bound.get(str(prim.GetPath()))
        return found[0].GetPrim() if found else None

    @staticmethod
    def _points(prim: Any) -> int:
        """How many points the mesh *prim* has."""
        from pxr import Usd, UsdGeom

        return len(UsdGeom.PointBased(prim).GetPointsAttr().Get(Usd.TimeCode.EarliestTime()) or ())

    def skin(self, prim: Any) -> Optional[Skin]:
        """How the mesh *prim* is skinned, or None."""
        path = str(prim.GetPath())
        if path not in self._skins:
            self._skins[path] = self._read_skin(prim, self._points(prim))
        return self._skins[path]

    def _read_skin(self, prim: Any, points: int) -> Optional[Skin]:
        from pxr import Usd

        found = self._bound.get(str(prim.GetPath()))
        if not found or not found[1].HasJointInfluences():
            return None
        skeleton, target = found
        query = self.query(skeleton.GetPrim())
        influences = target.ComputeVaryingJointInfluences(points, Usd.TimeCode.Default()) if query else None
        if not influences:
            return None
        method = target.GetSkinningMethod() if hasattr(target, "GetSkinningMethod") else ""
        if str(method) == "dualQuaternion":
            self.dual[str(skeleton.GetPath())] = None
        each = target.GetNumInfluencesPerComponent()
        indices = np.array(influences[0], np.int64).reshape(points, each)
        weights = np.clip(np.array(influences[1], float).reshape(points, each), 0.0, None)
        for a in range(each):  # a joint named twice is one influence
            for b in range(a + 1, each):
                twice = (indices[:, a] == indices[:, b]) & (weights[:, b] > 0.0)
                weights[twice, a] += weights[twice, b]
                weights[twice, b] = 0.0
        if each > self.INFLUENCES:  # the strongest glTF's one set holds
            strongest = np.argsort(-weights, axis=1, kind="stable")[:, : self.INFLUENCES]
            whole = weights.sum(axis=1)
            indices = np.take_along_axis(indices, strongest, axis=1)
            weights = np.take_along_axis(weights, strongest, axis=1)
            if (whole - weights.sum(axis=1) > 1e-3 * whole).any():
                self.trimmed[str(prim.GetPath())] = None
        elif each < self.INFLUENCES:
            pad = ((0, 0), (0, self.INFLUENCES - each))
            indices, weights = np.pad(indices, pad), np.pad(weights, pad)
        total = weights.sum(axis=1, keepdims=True)
        bare = total[:, 0] <= 1e-12
        weights[bare, 0] = 1.0  # a point nothing holds stays with the first joint
        weights = weights / np.where(bare[:, None], 1.0, total)
        indices[weights == 0.0] = 0

        order = [str(j) for j in query.GetJointOrder()]
        own = target.GetJointOrder()
        joints = [order.index(str(j)) for j in own] if own else list(range(len(order)))
        binds = np.swapaxes(np.array(query.GetJointWorldBindTransforms(), float), 1, 2)
        geometry = np.array(target.GetGeomBindTransform(Usd.TimeCode.Default()), float).T
        inverse = np.array([np.linalg.inv(binds[j]) @ geometry for j in joints])
        inverse[:, 3] = (0.0, 0.0, 0.0, 1.0)  # exactly: a bind is affine, its host's rounding none of it
        return Skin(joints, inverse, indices, weights)

    def shapes(self, prim: Any) -> Optional[Shapes]:
        """The blend shapes of the mesh *prim*, or None."""
        path = str(prim.GetPath())
        if path not in self._shapes:
            self._shapes[path] = self._read_shapes(prim, self._points(prim))
        return self._shapes[path]

    def _read_shapes(self, prim: Any, points: int) -> Optional[Shapes]:
        from pxr import UsdSkel

        binding = UsdSkel.BindingAPI(prim)
        names = binding.GetBlendShapesAttr().Get() or []
        targets = binding.GetBlendShapeTargetsRel().GetForwardedTargets()
        stage = prim.GetStage()
        kept, offsets, normals = [], [], []
        for name, path in zip(names, targets):
            shape = UsdSkel.BlendShape(stage.GetPrimAtPath(path))
            moved = shape.GetOffsetsAttr().Get() if shape else None
            if not moved:
                continue
            if shape.GetInbetweens():
                self.inbetweens[str(path)] = None
            listed = shape.GetPointIndicesAttr().Get()
            at = np.array(listed, np.int64) if listed else np.arange(len(moved))
            whole = np.zeros((points, 3))
            whole[at] = np.array(moved, float)
            turned = shape.GetNormalOffsetsAttr().Get()
            turn = np.zeros((points, 3))
            if turned:
                turn[at] = np.array(turned, float)
            kept.append(str(name))
            offsets.append(whole)
            normals.append(turn)
        if not kept:
            return None
        skeleton = self.skeleton_of(prim)
        query = self.query(skeleton) if skeleton else None
        animation = query.GetAnimQuery() if query else None
        weighted = [str(n) for n in animation.GetBlendShapeOrder()] if animation else []
        order = [weighted.index(n) if n in weighted else -1 for n in kept]
        states = np.array(normals)
        return Shapes(kept, np.array(offsets), states if states.any() else None, order)

    def weigh(self, motion: _UsdMotion, node: int, prim: Any, shapes: Shapes) -> np.ndarray:
        """Gather the mesh *prim*'s shape weights as *node*'s in *motion*; the
        weights the mesh rests at (0 where no animation states one)."""
        from pxr import Gf, Usd

        rest = np.zeros(len(shapes.names))
        skeleton = self.skeleton_of(prim)
        query = self.query(skeleton) if skeleton else None
        animation = query.GetAnimQuery() if query else None
        held = [(i, at) for i, at in enumerate(shapes.order) if at >= 0]
        if not animation or not held:
            return rest

        def at(time: Any) -> np.ndarray:
            stated = animation.ComputeBlendShapeWeights(time)
            row = np.zeros(len(shapes.names))
            for index, place in held:
                if stated and place < len(stated):
                    row[index] = stated[place]
            return row

        varies = animation.BlendShapeWeightsMightBeTimeVarying()
        rest = at(Usd.TimeCode.EarliestTime() if varies else Usd.TimeCode.Default())
        if varies:
            for take, (lo, hi) in motion.takes.items():
                samples = animation.GetBlendShapeWeightTimeSamplesInInterval(Gf.Interval(lo, hi))
                codes = motion.codes(samples, take)
                motion.add(node, "weights", take, motion.seconds(codes, take), np.array([at(t) for t in codes]), rest)
        return rest
