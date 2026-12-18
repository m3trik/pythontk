# !/usr/bin/python
# coding=utf-8
"""One object and its data, in a written USD layer (needs ``pxr``: see :mod:`.layers`).

An application's object with a mesh (a light, a camera) is one node there, in its FBX and
in a GLB. In USD it is one prim only while nothing hangs under it: USD keeps geometry at
the leaves, so an object with children is written as an ``Xform`` that holds its data as a
prim of its own beside them, and an importer, which takes each prim for an object, makes
two of it: an empty one and its mesh. An object whose data is several curves (a rig's
control drawn by more than one) is one prim per curve beside its children, so it arrives
as one object per curve. These keep it one object.
"""

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.file_utils.usd.layers import UsdLayers, _UsdLayersInternal


class _UsdObjectsInternal:
    """What makes a prim an object's data, and where the two may be one."""

    @staticmethod
    def _is_data(prim: Any) -> bool:
        """Whether *prim* is what an object holds: geometry, a camera, a light."""
        from pxr import UsdGeom, UsdLux

        return prim.IsA(UsdGeom.Gprim) or prim.IsA(UsdGeom.Camera) or prim.HasAPI(UsdLux.LightAPI)

    @staticmethod
    def _placed(prim: Any) -> bool:
        """Whether *prim* stands anywhere but at its parent's own place."""
        from pxr import UsdGeom

        xformable = UsdGeom.Xformable(prim)
        return bool(xformable and (xformable.GetOrderedXformOps() or xformable.GetResetXformStack()))

    @staticmethod
    def _hides(prim: Any) -> bool:
        """Whether *prim* itself says it is hidden, at any time."""
        from pxr import UsdGeom

        attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
        return bool(attr) and UsdGeom.Tokens.invisible in [attr.Get(), *map(attr.Get, attr.GetTimeSamples())]

    @classmethod
    def _pairs(cls, stage: Any, hidden: bool, kind: str = "Xform") -> List[Tuple[Any, List[Any]]]:
        """``(object, [data, ...])`` of each object *stage* states apart from its data (:meth:`UsdObjects.mark`), the
        object a *kind*, that may be read as one prim: the data stands where its object does and (but for *hidden*)
        hides only with it; several are curves one prim states whole (:meth:`_curves_as_one`), none hiding."""
        found = {}
        for prim in stage.Traverse():
            if prim.GetCustomDataByKey(UsdObjects.DATA_KEY):
                found.setdefault(prim.GetParent(), []).append(prim)
        pairs = []
        for parent, data in found.items():
            if parent.GetTypeName() != kind or any(cls._placed(d) for d in data):
                continue
            if len(data) == 1:
                if cls._is_data(data[0]) and (hidden or not cls._hides(data[0])):
                    pairs.append((parent, data))
            elif not any(cls._hides(d) for d in data) and cls._curves_as_one(data) is not None:
                pairs.append((parent, data))
        return pairs

    @staticmethod
    def _curves_as_one(curves: List[Any]) -> Optional[Dict[str, Any]]:
        """The values one prim of *curves*' type states them all with, by name: each array end to end, their extents
        one box. USD's curves hold any number in one prim, every array per curve or per point but a constant
        primvar's, so this is the one prim a writer that writes one per shape would have written. None where one prim
        cannot: they differ in type, in what they state or in what they bind (a material), hold anything, change over time, index a primvar, or
        differ in a value stated once for all (a basis, a constant width)."""
        from pxr import UsdGeom

        def stated(curve):
            """What *curve* states besides its values: its type, schemas and attributes, and what it binds."""
            return (
                curve.GetTypeName(),
                sorted(curve.GetPrimTypeInfo().GetAppliedAPISchemas()),
                sorted(a.GetName() for a in curve.GetAuthoredAttributes()),
                sorted((r.GetName(), [str(t) for t in r.GetTargets()]) for r in curve.GetAuthoredRelationships()),
            )

        first = curves[0]
        names = sorted(a.GetName() for a in first.GetAuthoredAttributes())
        if not all(c.IsA(UsdGeom.Curves) and not c.GetAllChildren() and stated(c) == stated(first) for c in curves):
            return None
        values = {}
        for name in names:
            attrs = [c.GetAttribute(name) for c in curves]
            if name.endswith(":indices") or any(a.GetNumTimeSamples() for a in attrs):
                return None
            got = [a.Get() for a in attrs]
            if name == UsdGeom.Tokens.extent:
                if all(e is not None and len(e) == 2 for e in got):
                    low = [min(e[0][k] for e in got) for k in range(3)]
                    high = [max(e[1][k] for e in got) for k in range(3)]
                    values[name] = type(got[0])([type(got[0][0])(*low), type(got[0][1])(*high)])
                continue
            each = hasattr(got[0], "__len__") and not isinstance(got[0], str)
            if each and attrs[0].GetMetadata("interpolation") != UsdGeom.Tokens.constant:
                values[name] = type(got[0])([v for value in got for v in value])
            elif any(list(v) != list(got[0]) if each else v != got[0] for v in got[1:]):
                return None
        return values

    @classmethod
    def _data_at(cls, stage: Any, path: str) -> Optional[Any]:
        """The data of the object *stage* has at *path*: that prim, or the one in it marked as its own."""
        prim = stage.GetPrimAtPath(path)
        if not prim or cls._is_data(prim):
            return prim or None
        return next((child for child in prim.GetChildren() if child.GetCustomDataByKey(UsdObjects.DATA_KEY)), None)

    @classmethod
    def _state(cls, source: Any, target: Any) -> None:
        """State on *target* what *source* is, holds and states, but a property *target* states itself. What *source*
        holds (a mesh's subsets) goes by another name where *target* holds one of its own."""
        target.SetTypeName(source.GetTypeName())
        for schema in source.GetPrimTypeInfo().GetAppliedAPISchemas():
            target.AddAppliedSchema(schema)
        own = {prop.GetName() for prop in target.GetAuthoredProperties()}
        for prop in source.GetAuthoredProperties():
            if prop.GetName() not in own and prop.GetName() != "visibility":  # an object's hides what it holds
                prop.FlattenTo(target)  # a file it names stays the one its own layer found
        taken = {child.GetName() for child in target.GetAllChildren()}
        for child in source.GetChildren():
            name, n = child.GetName(), 0
            while name in taken:
                n += 1
                name = f"{child.GetName()}_{n}"
            taken.add(name)
            cls._state(child, target.GetStage().DefinePrim(target.GetPath().AppendChild(name)))


class UsdObjects(HelpMixin, _UsdObjectsInternal):
    """An application's object and its data, kept one object through a USD layer.

    A writer folds each pair that can be one prim (:meth:`fold`) and says of the rest, whose objects have children,
    that the data is its parent's (:meth:`mark`); a host's import reads the file through :meth:`joined`. A reader that
    knows none of it reads plain USD: an ``Xform`` and the prim in it.
    """

    #: The ``customData`` key a data prim states it is its parent's under (true).
    DATA_KEY = "dataOfParent"

    @classmethod
    def fold(cls, usd_path: str, data_paths: Optional[Iterable[str]] = None) -> int:
        """Make one prim of each ``Xform`` that holds its data (geometry, a camera, a light) and nothing else, in place
        in the layer at *usd_path*; return how many.

        The data takes the ``Xform``'s path and all that states: its transform, keys too, its visibility and its
        custom properties, which win over the data's own of the same name. What named the data, or a prim in it (a
        relationship, a connection), names it where it is now. Left as two: data with a transform of its own, and a
        pair that each hide at times of their own.

        Parameters:
            usd_path: The layer.
            data_paths: The prims that are their parents' data, for a writer that leaves out a transform that does
                nothing: a group and the object in it look the same there. Default: every one that stands at its
                parent's place.
        """
        layer = _UsdLayersInternal._editable(usd_path)
        from pxr import Sdf, Usd

        named = None if data_paths is None else set(map(str, data_paths))
        stage = Usd.Stage.Open(layer)
        pairs = []
        for prim in stage.Traverse():
            if prim.GetTypeName() != "Xform":
                continue
            held = prim.GetAllChildren()
            if named is not None and not (held and str(held[0].GetPath()) in named):
                continue
            if len(held) == 1 and cls._is_data(held[0]) and not cls._placed(held[0]):
                hides = cls._hides(held[0])
                if not (hides and cls._hides(prim)):
                    pairs.append((prim.GetPath(), held[0].GetPath(), hides))
        del stage
        for path, data, hides in pairs:
            spec, inner = layer.GetPrimAtPath(path), layer.GetPrimAtPath(data)
            for prop in list(spec.properties):
                if not (hides and prop.name == "visibility"):
                    Sdf.CopySpec(layer, prop.path, layer, data.AppendProperty(prop.name))
            schemas = [*spec.GetInfo("apiSchemas").GetAddedOrExplicitItems(), *inner.GetInfo("apiSchemas").GetAddedOrExplicitItems()]
            if schemas:
                inner.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=list(dict.fromkeys(schemas))))
            for key in spec.ListInfoKeys():
                if key not in ("specifier", "typeName", "apiSchemas") and not inner.HasInfo(key):
                    inner.SetInfo(key, spec.GetInfo(key))
            # By a name of its own: data named like its object is about to replace what it is in.
            above, passing = path.GetParentPath(), path.name + "__fold"
            edit = Sdf.BatchNamespaceEdit()
            edit.Add(Sdf.NamespaceEdit.Rename(data, passing))
            edit.Add(Sdf.NamespaceEdit.Reparent(path.AppendChild(passing), above, -1))
            edit.Add(Sdf.NamespaceEdit.Remove(path))
            edit.Add(Sdf.NamespaceEdit.Rename(above.AppendChild(passing), path.name))
            if not layer.Apply(edit):
                raise RuntimeError(f"{usd_path}: {path} and the data in it could not be made one prim.")
        if pairs:
            _UsdLayersInternal._repoint(layer, {data: path for path, data, _hides in pairs})
            layer.Save()
        return len(pairs)

    @classmethod
    def mark(cls, usd_path: str, data_paths: Iterable[str]) -> List[str]:
        """State of each prim at *data_paths* in the layer at *usd_path*, in place, that it is its parent's data, no
        object of its own; return those the layer holds."""
        layer = _UsdLayersInternal._editable(usd_path)
        marked = []
        for path in data_paths:
            spec = layer.GetPrimAtPath(path)
            if spec is not None:
                spec.customData[cls.DATA_KEY] = True
                marked.append(str(path))
        if marked:
            layer.Save()
        return marked

    @classmethod
    def set_orthographic(cls, usd_path: str, apertures: Mapping[str, float]) -> int:
        """Make the camera of each object of the layer at *usd_path* that *apertures* names orthographic, in place, for
        a writer that knows perspective ones alone; return how many. *apertures* is ``{object's prim: the width and
        height it sees, as an aperture}``, and replaces what the writer sampled: a sample outranks a default."""
        layer = _UsdLayersInternal._editable(usd_path)
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(layer)
        count = 0
        for path, aperture in apertures.items():
            data = cls._data_at(stage, path)
            if data is None or not data.IsA(UsdGeom.Camera):
                continue
            camera = UsdGeom.Camera(data)
            for attr, value in (
                (camera.CreateProjectionAttr(), UsdGeom.Tokens.orthographic),
                (camera.CreateHorizontalApertureAttr(), float(aperture)),
                (camera.CreateVerticalApertureAttr(), float(aperture)),
            ):
                attr.Clear()
                attr.Set(value)
            count += 1
        if count:
            layer.Save()
        return count

    @classmethod
    def set_skinning_methods(cls, usd_path: str, methods: Mapping[str, str]) -> int:
        """State the skinning method of each object of the layer at *usd_path* that *methods* names on its mesh, in
        place, where ``UsdLayers.skinning_methods`` and every reader of USD's skins finds it, for a writer that states
        none; return how many. *methods* is ``{object's prim: "dualQuaternion" or "classicLinear"}``: say the second
        too, since a method left out is only a default."""
        layer = _UsdLayersInternal._editable(usd_path)
        from pxr import Usd, UsdSkel

        stage = Usd.Stage.Open(layer)
        count = 0
        for path, method in methods.items():
            data = cls._data_at(stage, path)
            if data is not None:
                UsdSkel.BindingAPI.Apply(data).CreateSkinningMethodAttr().Set(method)
                count += 1
        if count:
            layer.Save()
        return count

    @classmethod
    def pairs(cls, usd_path: str, hidden: bool = False) -> Dict[str, str]:
        """``{object's prim: its data's}`` of each object the stage at *usd_path* states in two prims (:meth:`mark`) and
        :meth:`joined`, asked as this is, makes one: what the file states at the second is at the first there. An
        object whose curves it joins is not named: no one prim of the file is its data."""
        UsdLayers.resolve()
        from pxr import Usd

        stage = Usd.Stage.Open(str(usd_path))
        return {str(a.GetPath()): str(b[0].GetPath()) for a, b in cls._pairs(stage, hidden) if len(b) == 1}

    @classmethod
    def skel_pairs(cls, usd_path: str) -> Dict[str, str]:
        """``{object's prim: its data's}`` of each object the stage at *usd_path* states as a ``SkelRoot`` over its
        data (:meth:`mark`): a writer's object with blend shapes or a skin. :meth:`joined` leaves these two, since
        UsdSkel applies a mesh's blend shapes and skin under a ``SkelRoot`` alone and a reader may hold to that; a host
        makes each one after its import, the data's shapes under its object, as the data stands at its object's
        place. One whose data hides alone stays two."""
        UsdLayers.resolve()
        from pxr import Usd

        stage = Usd.Stage.Open(str(usd_path))
        return {str(a.GetPath()): str(b[0].GetPath()) for a, b in cls._pairs(stage, False, "SkelRoot") if len(b) == 1}

    @classmethod
    def joined(cls, usd_path: str, dst: Optional[str] = None, hidden: bool = False) -> Optional[str]:
        """A layer that reads as the stage at *usd_path* (a package too) with each object it states apart from its data
        as the one it is, for a host's import: the data at its object's path, with the object's children under it. Such
        a prim is no valid asset, and both hosts' importers read it as their own object with children (measured: a mesh,
        a light and a camera, their keys too), so this is made for the read and never delivered.

        An object whose data is several curves of one kind is read as one prim holding them all, as USD's curves may
        (:meth:`_curves_as_one`): measured on both hosts' importers, each lands such a prim as the one object its own
        writer wrote, its curves held by one curves object or by one transform over a shape per curve. Several that one
        prim cannot state stay apart.

        Written over the file with USD's own composition (a root layer that names the file as its sublayer), so it
        holds the joined prims' data alone and every other value, and each texture's path, is the file's own.

        Adopted: USD's ``FlattenTo``, which copies a property as it composes, its samples and targets too. Weighed
        against it: a reference to the data prim, which USD refuses from a prim above it; joining the two objects in
        each host after its import, which moves keys, constraints and children in two applications' own terms.

        Parameters:
            usd_path: The stage's root layer; it is read, never changed.
            dst: The layer to write; default a :class:`TempArtifacts` file, kept for the session, since a host may go
                on reading what it imported from.
            hidden: Join an object whose data alone is hidden too (its children are shown), the data shown there: for
                an application that hides the two apart, whose reader then hides it as the file says
                (:meth:`pairs` names the prim that does). Else such an object stays two.

        Returns:
            The layer's path, or None when the stage states no such object (import the file as it is).
        """
        UsdLayers.resolve()
        from pxr import Usd

        source = Usd.Stage.Open(str(usd_path))
        pairs = [(a.GetPath(), [d.GetPath() for d in b]) for a, b in cls._pairs(source, hidden)]
        if not pairs:
            return None
        dst = dst or TempArtifacts("usd_joined", policy="session").path(extension=".usdc")
        layer = _UsdLayersInternal._over(source, usd_path, dst)
        stage = Usd.Stage.Open(layer)
        for path, data_paths in pairs:
            data = [source.GetPrimAtPath(p) for p in data_paths]
            prim = stage.OverridePrim(path)
            cls._state(data[0], prim)
            for name, value in (cls._curves_as_one(data) if len(data) > 1 else {}).items():
                prim.GetAttribute(name).Set(value)
            for data_path in data_paths:
                stage.GetPrimAtPath(data_path).SetActive(False)
        layer.Save()
        return str(dst)
