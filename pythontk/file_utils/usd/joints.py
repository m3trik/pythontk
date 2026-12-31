# !/usr/bin/python
# coding=utf-8
"""What hangs on a joint, in a written USD layer (needs ``pxr``: see :mod:`.layers`).

USD keeps a joint tree as one ``Skeleton`` prim, made for skins: its joints are names
in a list, so nothing can be under one. A rigid prop's joints (a lamp arm's hinges) are
a hierarchy instead, as the same scene's FBX and GLB have them: each joint a node its
parts hang under, found by its name and turned by whatever poses the prop. An exporter
writes the first whatever the tree is for, and then leaves out what hangs on it, or
bakes it beside the skeleton. These give the layer the second where the tree skins
nothing, and keep what rides a skin's tree standing where it did. A skeleton made only
to carry a mesh's blend shapes, which USD states through one alone, is no object of a
host's read.
"""

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.file_utils.usd.layers import _UsdLayersInternal


class _UsdJointsInternal:
    """Where a prim stands over time, and the specs that state it."""

    #: The largest difference of two matrices' elements read as none.
    STILL = 1e-5

    @classmethod
    def _same(cls, a: Any, b: Any) -> bool:
        return all(abs(a[i][j] - b[i][j]) <= cls.STILL for i in range(4) for j in range(4))

    @staticmethod
    def _chain(prim: Any) -> List[Any]:
        """*prim* and what it stands under, the stage's root aside."""
        out = []
        while prim and not prim.IsPseudoRoot():
            out.append(prim)
            prim = prim.GetParent()
        return out

    @classmethod
    def _times(cls, prims: Sequence[Any]) -> List[float]:
        """Every time one of *prims*' transforms is sampled at."""
        from pxr import UsdGeom

        times = set()
        for prim in prims:
            xformable = UsdGeom.Xformable(prim)
            if xformable:
                times.update(xformable.GetTimeSamples())
        return sorted(times)

    @staticmethod
    def _world(prim: Any, time: Any) -> Any:
        from pxr import Gf, UsdGeom

        if not prim or prim.IsPseudoRoot():
            return Gf.Matrix4d(1.0)
        return UsdGeom.XformCache(time).GetLocalToWorldTransform(prim)

    @classmethod
    def _set_ops(cls, prim: Any, at: Mapping[Any, Any]) -> None:
        """Give *prim* the transform *at* (``{time code: matrix}``, the default time's
        among them) as translate, orient and scale ops, each sampled only where it moves."""
        from pxr import Gf, UsdGeom

        xformable = UsdGeom.Xformable(prim)
        for name in [n for n in prim.GetPropertyNames() if n.startswith("xformOp")]:
            prim.RemoveProperty(name)
        parts: Dict[Any, Tuple[Any, Any, Any]] = {}
        for time, matrix in at.items():
            place = Gf.Transform(matrix)
            parts[time] = (
                Gf.Vec3d(place.GetTranslation()),
                Gf.Quatf(place.GetRotation().GetQuat()),
                Gf.Vec3f(place.GetScale()),
            )
        ops = (
            xformable.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble),
            xformable.AddOrientOp(UsdGeom.XformOp.PrecisionFloat),
            xformable.AddScaleOp(UsdGeom.XformOp.PrecisionFloat),
        )
        times = sorted((t for t in at if not t.IsDefault()), key=lambda t: t.GetValue())
        default = next(t for t in at if t.IsDefault())
        for i, op in enumerate(ops):
            op.Set(parts[default][i])
            values = [parts[t][i] for t in times]
            if any(v != parts[default][i] for v in values):
                for time, value in zip(times, values):
                    op.Set(value, time)

    @staticmethod
    def _pointers(layer: Any, path: Any) -> List[Any]:
        """The list of targets of each relationship and connection of the specs at and under *path*."""
        from pxr import Sdf

        found: List[Any] = []

        def visit(at) -> None:
            spec = layer.GetPropertyAtPath(at) if at.IsPropertyPath() else None
            if isinstance(spec, Sdf.RelationshipSpec):
                found.append(spec.targetPathList)
            elif isinstance(spec, Sdf.AttributeSpec):
                found.append(spec.connectionPathList)

        layer.Traverse(path, visit)
        return found

    @classmethod
    def _targets(cls, layer: Any, path: Any) -> List[Any]:
        """Each prim the specs at and under *path* point at from a relationship or a connection."""
        held = (p.GetPrimPath() for row in cls._pointers(layer, path) for p in row.GetAddedOrExplicitItems())
        return list(dict.fromkeys(held))

    @classmethod
    def _bring(cls, source: Any, layer: Any, path: Any) -> None:
        """Copy the prim at *path* of *source*, and what it points at in turn, to the same path
        of *layer* where that holds nothing there; the prims above it as bare ones of their type."""
        from pxr import Sdf

        if layer.GetPrimAtPath(path) or not source.GetPrimAtPath(path):
            return
        for above in path.GetParentPath().GetPrefixes():
            if not layer.GetPrimAtPath(above):
                like = source.GetPrimAtPath(above)
                spec = Sdf.CreatePrimInLayer(layer, above)
                spec.specifier = like.specifier
                if like.typeName:
                    spec.typeName = like.typeName
        Sdf.CopySpec(source, path, layer, path)
        for target in cls._targets(layer, path):
            cls._bring(source, layer, target)

    #: What binds a prim's points to its skeleton's joints, in UsdSkel's names.
    _INFLUENCES = (
        "primvars:skel:jointIndices",
        "primvars:skel:jointWeights",
        "primvars:skel:geomBindTransform",
        "skel:joints",
    )

    @classmethod
    def _shape_carriers(cls, stage: Any) -> Dict[str, List[str]]:
        """``{skeleton: the prims bound to it}`` of each ``Skeleton`` of *stage* that does
        nothing but carry blend shapes: one joint at most, at rest where it binds, that
        nothing moves; every prim bound to it rigidly on that joint, and one with blend shapes."""
        from pxr import Gf, UsdGeom, UsdSkel

        if not any(prim.GetTypeName() == "Skeleton" for prim in stage.Traverse()):
            return {}  # the common stage, read at the cost of its prims' types
        bound: Dict[Any, List[Any]] = {}
        for prim in stage.Traverse():
            binding = UsdSkel.BindingAPI(prim)
            if binding.GetJointIndicesAttr().HasAuthoredValue() or binding.GetBlendShapeTargetsRel().HasAuthoredTargets():
                skeleton = binding.GetInheritedSkeleton()
                if skeleton:
                    bound.setdefault(skeleton.GetPrim(), []).append(prim)
        identity = Gf.Matrix4d(1.0)
        carriers = {}
        for skeleton, prims in bound.items():
            schema = UsdSkel.Skeleton(skeleton)
            motion = UsdSkel.BindingAPI(skeleton).GetInheritedAnimationSource()
            still = (
                len(schema.GetJointsAttr().Get() or []) <= 1
                and not UsdGeom.Xformable(skeleton).GetOrderedXformOps()
                and all(child.GetTypeName() == "SkelAnimation" for child in skeleton.GetAllChildren())
                and all(
                    cls._same(m, identity)
                    for attr in (schema.GetBindTransformsAttr(), schema.GetRestTransformsAttr())
                    for m in attr.Get() or []
                )
                and not (
                    motion
                    and any(
                        a.HasAuthoredValue()
                        for a in (
                            UsdSkel.Animation(motion).GetTranslationsAttr(),
                            UsdSkel.Animation(motion).GetRotationsAttr(),
                            UsdSkel.Animation(motion).GetScalesAttr(),
                        )
                    )
                )
            )
            if still and any(UsdSkel.BindingAPI(p).GetBlendShapeTargetsRel().HasAuthoredTargets() for p in prims):
                if all(cls._rigid(UsdSkel.BindingAPI(p), identity) for p in prims):
                    carriers[str(skeleton.GetPath())] = [str(p.GetPath()) for p in prims]
        return carriers

    @classmethod
    def _rigid(cls, binding: Any, identity: Any) -> bool:
        """Whether *binding* holds its prim where it stands: on the first joint alone, at full
        weight, bound where it is, or on none."""
        indices = binding.GetJointIndicesAttr().Get()
        weights = binding.GetJointWeightsAttr().Get()
        bind = binding.GetGeomBindTransformAttr().Get()
        return (
            not any(indices or ())
            and all(abs(w - 1.0) <= cls.STILL for w in weights or ())
            and (indices is None or binding.GetJointIndicesPrimvar().GetElementSize() == 1)
            and (bind is None or cls._same(bind, identity))
        )


class UsdJoints(_UsdJointsInternal, HelpMixin):
    """What hangs on a joint of a USD layer (see the module)."""

    @staticmethod
    def skins(usd_path: str) -> Dict[str, str]:
        """``{skinned prim: the Skeleton prim it is bound to}`` of *usd_path*, in the stage's order."""
        from pxr import Usd, UsdSkel

        stage = Usd.Stage.Open(_UsdLayersInternal._layer(usd_path))
        found = {}
        for prim in stage.TraverseAll():
            binding = UsdSkel.BindingAPI(prim)
            if binding.GetJointIndicesAttr().HasAuthoredValue():
                skeleton = binding.GetInheritedSkeleton()
                if skeleton:
                    found[str(prim.GetPath())] = str(skeleton.GetPath())
        return found

    @classmethod
    def skinned(cls, usd_path: str) -> List[str]:
        """The ``Skeleton`` prims of *usd_path* a skinned prim is bound to, their paths sorted."""
        return sorted(set(cls.skins(usd_path).values()))

    @staticmethod
    def mark_containers(usd_path: str, key: str) -> int:
        """State ``customData[key]`` true on each ``Skeleton`` of the layer at *usd_path* that only holds its joints, in
        place, for an application that makes a joint of every skeleton not so marked; return how many.

        One with a transform of its own (an object merged into it), or with no prim above to hold its joints, is left
        alone, as is one that states the key already, either way.
        """
        from pxr import Usd, UsdGeom, UsdSkel

        layer = _UsdLayersInternal._editable(usd_path)
        stage = Usd.Stage.Open(layer)
        count = 0
        for prim in stage.Traverse():
            if not prim.IsA(UsdSkel.Skeleton) or prim.HasCustomDataKey(key) or prim.GetParent().IsPseudoRoot():
                continue
            xformable = UsdGeom.Xformable(prim)
            if not (xformable.GetOrderedXformOps() or xformable.GetResetXformStack()):
                prim.SetCustomDataByKey(key, True)
                count += 1
        if count:
            layer.Save()
        return count

    @classmethod
    def graft(cls, source_path: str, usd_path: str, moves: Mapping[str, str]) -> List[str]:
        """Copy prims of the layer at *source_path* into the one at *usd_path*, each standing,
        moving and showing where it did; return the paths written.

        A prim keeps its own transform. What it stood under in the source and does not stand
        under now is one matrix op ahead of it (``xformOp:transform:joint``), sampled where that
        moves, and hides it where that hid it. What it points at outside itself (its materials)
        comes to the same path, unless the layer holds a prim there already; another of *moves*
        it points at where that is now. A ``SkelRoot`` it stood under is one here.

        Parameters:
            source_path: The layer the prims are in.
            usd_path: The layer they are written to, in place (not a ``.usdz``: pxr saves
                into no package). Both state the same unit, up axis and times.
            moves: ``{path in the source: path in the layer}``, the latter's parent a prim the
                layer holds. One the layer or the source cannot take is left out.
        """
        from pxr import Sdf, Usd, UsdGeom

        source = _UsdLayersInternal._layer(source_path)
        layer = _UsdLayersInternal._editable(usd_path)
        was, now = Usd.Stage.Open(source), Usd.Stage.Open(layer)
        written: List[str] = []
        went: Dict[Any, Any] = {}
        for old, new in moves.items():
            prim, home = was.GetPrimAtPath(old), now.GetPrimAtPath(Sdf.Path(new).GetParentPath())
            if not prim or not home or layer.GetPrimAtPath(new):
                continue
            above = cls._chain(prim.GetParent())
            left = [p for p in above if not home.GetPath().HasPrefix(p.GetPath())]
            times = cls._times(above + cls._chain(home))
            codes = [Usd.TimeCode.Default()] + [Usd.TimeCode(t) for t in times]
            ahead = {
                code: cls._world(prim.GetParent(), code) * cls._world(home, code).GetInverse() for code in codes
            }
            Sdf.CopySpec(source, Sdf.Path(old), layer, Sdf.Path(new))
            went[Sdf.Path(old)] = Sdf.Path(new)
            for at in (p.GetPath() for p in above if p.GetTypeName() == "SkelRoot"):
                if home.GetPath().HasPrefix(at) and layer.GetPrimAtPath(at).typeName == "Xform":
                    layer.GetPrimAtPath(at).typeName = "SkelRoot"
            moved = now.GetPrimAtPath(new)
            xformable = UsdGeom.Xformable(moved)
            if xformable and not xformable.GetResetXformStack():
                still = all(cls._same(m, ahead[codes[0]]) for m in ahead.values())
                if not (still and cls._same(ahead[codes[0]], type(ahead[codes[0]])(1.0))):
                    own = xformable.GetOrderedXformOps()
                    op = xformable.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "joint")
                    for code in codes[:1] if still else codes:
                        op.Set(ahead[code], code)
                    xformable.SetXformOpOrder([op] + own)
            cls._hide_as(moved, left)
            written.append(str(new))
        for new in went.values():
            for row in cls._pointers(layer, new):
                for target in list(row.GetAddedOrExplicitItems()):
                    if any(target.HasPrefix(at) for at in went.values()):
                        continue  # the copy's own, or moved already
                    old = max((old for old in went if target.HasPrefix(old)), key=lambda p: p.pathElementCount, default=None)
                    if old:
                        row.ReplaceItemEdits(target, target.ReplacePrefix(old, went[old]))
            for target in cls._targets(layer, new):
                cls._bring(source, layer, target)
        if written:
            layer.Save()
        return written

    @staticmethod
    def _hide_as(prim: Any, above: Sequence[Any]) -> None:
        """Hide *prim* at each time one of *above*, which it stood under, was hidden."""
        from pxr import Usd, UsdGeom

        hiders = [UsdGeom.Imageable(p).GetVisibilityAttr() for p in above if UsdGeom.Imageable(p)]
        hiders = [a for a in hiders if a and a.HasAuthoredValue()]
        imageable = UsdGeom.Imageable(prim)
        if not hiders or not imageable:
            return
        own = imageable.GetVisibilityAttr()
        attrs = hiders + ([own] if own and own.HasAuthoredValue() else [])
        codes = [Usd.TimeCode.Default()] + [
            Usd.TimeCode(t) for t in sorted({t for a in attrs for t in a.GetTimeSamples()})
        ]
        hidden = UsdGeom.Tokens.invisible
        shown = {c: hidden if any(a.Get(c) == hidden for a in attrs) else UsdGeom.Tokens.inherited for c in codes}
        if hidden not in shown.values():
            return
        own = imageable.CreateVisibilityAttr()
        own.Clear()
        for code in codes if len(set(shown.values())) > 1 else codes[:1]:
            own.Set(shown[code], code)

    @classmethod
    def unfold(cls, usd_path: str, skeletons: Mapping[str, Mapping[str, str]]) -> Dict[str, str]:
        """Make each of *skeletons*, which skin nothing, the hierarchy its joints are, with what
        hangs on them under them; return where each part, and each joint by the skeleton's path and
        its own (``/Rig/Rig/hip/knee``), moved to.

        A joint is an ``Xform`` named as the skeleton names it, posed and moving as it did: a root
        joint beside the skeleton (in its place, where it bears its name), each other under its
        parent. The skeleton and its animation go, and a ``SkelRoot`` above that holds no other is
        a plain ``Xform``. A part stands where it did, its transform now its joint's own space's:
        one that only rode its joint holds still under it. It may stand under the skeleton, or where
        a joint is about to (named as one is): the joint has the name. One that names no joint of
        the skeleton, or takes no transform (a ``Scope``), is left where it is.

        Parameters:
            usd_path: The layer, edited in place (not a ``.usdz``).
            skeletons: ``{skeleton prim: {part prim: the name of the joint it hangs on}}``. One a
                skinned prim is bound to is left alone (:meth:`skinned`).
        """
        from pxr import Sdf, Usd, UsdGeom

        layer = _UsdLayersInternal._editable(usd_path)
        skins = set(cls.skinned(usd_path))
        stage = Usd.Stage.Open(layer)
        moved: Dict[Any, Any] = {}
        joints: Dict[str, str] = {}
        edited = False
        for path, parts in skeletons.items():
            prim = stage.GetPrimAtPath(path)
            if path in skins or not prim or prim.GetTypeName() != "Skeleton":
                continue
            places = cls._joint_places(prim)
            if not places:
                continue
            # The joint each part hangs on: named by its path in the skeleton, or by its name alone.
            named = {joint.rpartition("/")[2]: joint for joint in places}
            rides = {part: joint if joint in places else named.get(joint) for part, joint in parts.items()}
            held = {part: stage.GetPrimAtPath(part) for part, joint in rides.items() if joint}
            held = {part: p for part, p in held.items() if p and UsdGeom.Xformable(p)}
            # What each part stands at, read before anything moves.
            at: Dict[str, List[Any]] = {}
            home = prim.GetParent()
            times = sorted(
                {t.GetValue() for place in places.values() for t in place if not t.IsDefault()}
                | set(cls._times([q for p in held.values() for q in cls._chain(p)]))
            )
            codes = [Usd.TimeCode.Default()] + [Usd.TimeCode(t) for t in times]
            for part, p in held.items():
                at[part] = [cls._world(p, c) * cls._world(home, c).GetInverse() for c in codes]
            animation = cls._animation(prim)
            # The parts step aside first: one may stand under the skeleton, or where a joint is about to.
            aside = home.GetPath().AppendChild(cls._free(layer, home.GetPath(), "unfolding"))
            Sdf.CreatePrimInLayer(layer, aside)
            waiting = {part: aside.AppendChild(f"part{n}") for n, part in enumerate(held)}
            for part, to in waiting.items():
                Sdf.CopySpec(layer, Sdf.Path(part), layer, to)
                stage.RemovePrim(Sdf.Path(part))
            stage.RemovePrim(prim.GetPath())
            if animation is not None and stage.GetPrimAtPath(animation) and not cls._animates(stage, animation):
                stage.RemovePrim(animation)
            made: Dict[str, Any] = {}
            for joint, place in places.items():  # parents first, as a skeleton lists them
                above, _, name = joint.rpartition("/")
                base = made.get(above, home.GetPath())
                target = base.AppendChild(cls._free(layer, base, name))
                node = UsdGeom.Xform.Define(stage, target).GetPrim()
                cls._set_ops(node, place)
                made[joint] = target
                joints[f"{path}/{joint}"] = str(target)
            for part, to in waiting.items():
                target = made[rides[part]]
                joint = stage.GetPrimAtPath(target)
                local = {
                    c: m * (cls._world(joint, c) * cls._world(home, c).GetInverse()).GetInverse()
                    for c, m in zip(codes, at[part])
                }
                if all(cls._same(m, local[codes[0]]) for m in local.values()):
                    local = {codes[0]: local[codes[0]]}
                new = target.AppendChild(cls._free(layer, target, Sdf.Path(part).name))
                Sdf.CopySpec(layer, to, layer, new)
                cls._set_ops(stage.GetPrimAtPath(new), local)
                moved[Sdf.Path(part)] = new
            stage.RemovePrim(aside)
            cls._plain_roots(stage, home)
            edited = True
        if moved:
            _UsdLayersInternal._repoint(layer, moved)
        if edited:
            layer.Save()
        return {**joints, **{str(old): str(new) for old, new in moved.items()}}

    @classmethod
    def blend_shapes_alone(cls, usd_path: str, dst: Optional[str] = None, plain_roots: bool = False) -> Optional[str]:
        """A layer that reads as the stage at *usd_path* (a package too) with each skeleton that does nothing but
        carry blend shapes no object, for a host's import; its meshes keep their shapes and the weights it animates.

        USD states a mesh's blend shapes and their weights through UsdSkel alone, so a writer puts a mesh that has
        them in a ``SkelRoot`` with a ``Skeleton`` of one joint or none, at rest, whose animation holds the weights,
        the mesh bound rigidly to it; both hosts' importers make a joint of it, and of the root a group (measured).
        Here such a skeleton is a ``class``: no importer that walks the stage makes anything of it, and the binding
        still reads the weights through it (measured, both hosts). What binds a mesh to its joint is blocked, so no
        skin is made. Written over the file as :meth:`UsdObjects.joined` is, so it holds those opinions alone, and,
        like that one, made for the read and never delivered.

        Parameters:
            usd_path: The stage's root layer; it is read, never changed.
            dst: The layer to write; default a :class:`TempArtifacts` file, kept for the session, since a host may go
                on reading what it imported from.
            plain_roots: Make each ``SkelRoot`` above such a skeleton that then holds no other skeleton and no skin a
                plain ``Xform``, for a reader that reads blend shapes without one: an object written as a
                ``SkelRoot`` over its mesh then reads as one object through :meth:`UsdObjects.joined`. UsdSkel
                applies blend shapes under a ``SkelRoot`` alone, and a reader may hold to that (one host's
                does: measured), so by default each stays.

        Returns:
            The layer's path, or None when the stage has no such skeleton (import the file as it is).
        """
        from pxr import Sdf, Usd

        source = Usd.Stage.Open(str(usd_path))
        carriers = cls._shape_carriers(source)
        if not carriers:
            return None
        dst = dst or TempArtifacts("usd_shapes", policy="session").path(extension=".usdc")
        layer = _UsdLayersInternal._over(source, usd_path, dst)
        stage = Usd.Stage.Open(layer)
        for skeleton, bound in carriers.items():
            Sdf.CreatePrimInLayer(layer, skeleton).specifier = Sdf.SpecifierClass
            for path in bound:
                for attr in map(stage.GetPrimAtPath(path).GetAttribute, cls._INFLUENCES):
                    if attr and attr.HasAuthoredValue():
                        attr.Block()
        if plain_roots:
            for skeleton in carriers:
                cls._plain_roots(stage, stage.GetPrimAtPath(skeleton).GetParent())
        layer.Save()
        return str(dst)

    @staticmethod
    def _free(layer: Any, parent: Any, name: str) -> str:
        """*name*, numbered where *parent* holds a child of that name."""
        free, n = name, 0
        while layer.GetPrimAtPath(parent.AppendChild(free)):
            n += 1
            free = f"{name}_{n}"
        return free

    @staticmethod
    def _animation(skeleton: Any) -> Optional[Any]:
        """The prim the ``SkelAnimation`` bound to *skeleton* is, or None."""
        from pxr import UsdSkel

        source = UsdSkel.BindingAPI(skeleton).GetInheritedAnimationSource()
        return source.GetPath() if source else None

    @staticmethod
    def _animates(stage: Any, animation: Any) -> bool:
        """Whether a skeleton of *stage* still plays *animation*."""
        from pxr import UsdSkel

        for prim in stage.TraverseAll():
            if prim.GetTypeName() == "Skeleton":
                source = UsdSkel.BindingAPI(prim).GetInheritedAnimationSource()
                if source and source.GetPath() == animation:
                    return True
        return False

    @staticmethod
    def _plain_roots(stage: Any, prim: Any) -> None:
        """Make each ``SkelRoot`` at or above *prim* that holds no skeleton and no skin an ``Xform``."""
        from pxr import Usd, UsdSkel

        while prim and not prim.IsPseudoRoot():
            if prim.GetTypeName() == "SkelRoot" and not any(
                p.GetTypeName() == "Skeleton" or UsdSkel.BindingAPI(p).GetJointIndicesAttr().HasAuthoredValue()
                for p in Usd.PrimRange(prim)
            ):
                prim.SetTypeName("Xform")
            prim = prim.GetParent()

    @classmethod
    def _joint_places(cls, skeleton: Any) -> Dict[str, Dict[Any, Any]]:
        """``{joint: {time code: matrix}}`` of *skeleton*'s joints, each under its parent joint (a
        root joint: under the skeleton's parent), parents first; a joint that holds still has the
        default time's alone."""
        from pxr import Usd, UsdGeom, UsdSkel

        cache = UsdSkel.Cache()
        query = cache.GetSkelQuery(UsdSkel.Skeleton(skeleton))
        if not query:
            return {}
        joints = list(query.GetJointOrder())
        motion = query.GetAnimQuery()
        times = set(motion.GetJointTransformTimeSamples()) if motion else set()
        own = UsdGeom.Xformable(skeleton)
        times |= set(own.GetTimeSamples())
        codes = [Usd.TimeCode.Default()] + [Usd.TimeCode(t) for t in sorted(times)]
        out: Dict[str, Dict[Any, Any]] = {str(j): {} for j in joints}
        for code in codes:
            places = query.ComputeJointLocalTransforms(code)
            under = own.GetLocalTransformation(code)
            for i, joint in enumerate(joints):
                matrix = places[i] if query.GetTopology().GetParent(i) >= 0 else places[i] * under
                out[str(joint)][code] = matrix
        return {
            joint: {codes[0]: at[codes[0]]} if all(cls._same(m, at[codes[0]]) for m in at.values()) else at
            for joint, at in out.items()
        }
