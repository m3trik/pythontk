# !/usr/bin/python
# coding=utf-8
"""Light statements written into a USD layer a host's exporter wrote: one pass for every host.

A host's USD export writes each light's prim as it always has (its transform
included); :class:`UsdLightPass`, run on the written file, makes each prim the
light its statement (:class:`~pythontk.LightStatement`) states, so a USD states
a light once, in UsdLux's terms, whichever host wrote it. Nothing of the
exporter's light values is kept: the prim takes the statement's type, every
input the statement states, and no other authored light input, so a key the
statement leaves out means UsdLux's fallback (the same in the USD the hosts
bundle, 23.11 and 25.08). Whether it casts shadows is written all the same: a
reader that reads no fallback takes a light that says nothing for one that
casts none. Each entry is a :class:`~pythontk.LightTransfer`
entry: ``path``, the prim's names under the stage root as the exporter wrote
them, and ``light``, its statement; ``samples`` (``{key: [[time, value], ...]}``,
in the statement's units) are written as time samples.

Units. The statement is in meters; a stage states its own
(``metersPerUnit``, USD's fallback 0.01). Each size (radius, width, height,
length) is written divided by ``metersPerUnit``, the light standing at world
scale 1, so the world size is the statement's whether a reader applies a
light's scale or not (the reference reader draws a disk's and a sphere's radius
unscaled, a rect's scaled): the light's object -- the light, or the ``Xform``
whose data it is -- takes a scale op last that cancels its world scale, and
each other prim under it one first that gives it back, so nothing else moves.
A DistantLight's angle and a cone's are degrees as stated. UsdLux says nothing of ``metersPerUnit``
and intensity, so the pass follows what the reference renderer's USD reader
draws (:attr:`UsdLightPass.STAGE_UNITS`; the readers measured, by name, in
``light_readers.json`` beside this module): a light whose emission the reader
scales with the stage's length unit -- a normalized one, and a SphereLight
drawn as a point -- is written at its intensity divided by ``metersPerUnit``
squared (:meth:`UsdLightPass.intensity_scale`). The same convention read
back is :meth:`UsdLightPass.statement_of`: a prim's statement, for every
reader of a USD's lights.

Color. A light's color is linear Rec.709, unclamped, written with the
attribute's ``colorSpace`` metadata saying so (:attr:`UsdLightPass.COLOR_SPACE`,
USD's own name for it): the API both bundled USDs have (``UsdAttribute.
SetColorSpace``); from 25.05 ``UsdColorSpaceAPI`` reads the same metadata, so a
reader in another rendering space converts it.

Reported by name, never raised: a statement whose prim is missing, one whose
prim is neither a light nor a transform, an entry that is no statement, an
input the exporter animated that the entry carries no samples for (written
still), and a light prim no statement names (a dome, a mesh light), which is
left as the exporter wrote it. A host states an input it animates as samples
(:meth:`UsdLightPass.samples_of`, from its read at each frame); an animated
scale is canceled at each of its transforms' samples. What
only a host states (``attrs``) has no place in USD and is not written. Every ``pxr`` import sits in the path that uses it.
"""

from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from pythontk.core_utils.engines.lighting.light_statement import LightStatement
from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer
from pythontk.core_utils.help_mixin import HelpMixin


class _UsdLightPassInternal:
    """Per-prim work behind :class:`UsdLightPass`."""

    #: Each size key's local axes, per type: what a reader that applies the
    #: prim's world scale scales it by (:meth:`UsdLightPass.statement_of`).
    _AXES: Dict[str, Dict[str, Tuple[int, ...]]] = {
        "SphereLight": {"radius": (0, 1, 2)},
        "DiskLight": {"radius": (0, 1)},
        "RectLight": {"width": (0,), "height": (1,)},
        "CylinderLight": {"radius": (1, 2), "length": (0,)},
        "DistantLight": {},
    }
    #: Prim types the pass may make a light: a transform an exporter wrote in
    #: a light's place (a light it has no UsdLux type for), or none.
    _HOLDERS = ("Xform", "Scope", "")
    #: Two scales this close are one.
    _EVEN = 1e-6
    #: The scale op a light's object takes last, canceling its world scale,
    #: and the one each other prim under it takes first, giving it back.
    _UNSCALED, _RESCALED = "lightUnscaled", "lightRescaled"

    @staticmethod
    def _scales(prim, time) -> Tuple[float, float, float]:
        """The prim's world scale along each of its local axes at *time*."""
        from pxr import Gf, UsdGeom

        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
        return tuple(Gf.Vec3d(m[i][0], m[i][1], m[i][2]).GetLength() for i in range(3))

    @staticmethod
    def _object_of(prim):
        """The prim that places the light *prim*: the ``Xform`` above it where
        it stands at that one's place with no transform of its own (an object's
        data, as a writer that keeps the two apart writes it: ``UsdObjects``),
        else the light itself."""
        from pythontk.file_utils.usd.objects import UsdObjects

        parent = prim.GetParent()
        if parent and parent.GetTypeName() == "Xform" and not UsdObjects._placed(prim):
            return parent
        return prim

    @staticmethod
    def _scale_op(xformable, suffix: str, first: bool):
        """A new double scale op on *xformable* under a free name from
        *suffix*, last in its order, or *first*."""
        from pxr import UsdGeom

        prim, name, n = xformable.GetPrim(), suffix, 1
        while prim.HasAttribute(f"xformOp:scale:{name}"):
            n += 1
            name = f"{suffix}{n}"
        op = xformable.AddScaleOp(UsdGeom.XformOp.PrecisionDouble, name)
        if first:
            ops = xformable.GetOrderedXformOps()
            xformable.SetXformOpOrder([ops[-1]] + ops[:-1], xformable.GetResetXformStack())
        return op

    @classmethod
    def _unscale(cls, light, spelled: str) -> List[str]:
        """Stand the light *light* at world scale 1: its object
        (:meth:`_object_of`) takes a scale op last that cancels its world
        scale, and each other prim under it one first that gives it back, at
        each of the transforms' samples (the object's and its parents'), so
        nothing else moves. Return what it reports."""
        from pxr import Gf, Usd, UsdGeom

        obj = cls._object_of(light)
        moving = cls._xform_times(obj)
        times = [Usd.TimeCode(t) for t in moving] if len(moving) > 1 else [Usd.TimeCode.EarliestTime()]
        scales = [cls._scales(obj, t) for t in times]
        if all(abs(s - 1.0) <= cls._EVEN for at in scales for s in at):
            return []
        if any(s <= 0.0 for at in scales for s in at):
            return [f"The light {spelled} is scaled to nothing; its scale was left, and its size written as stated."]

        def write(op, values) -> None:
            for time, value in zip(times, values):
                op.Set(Gf.Vec3d(*value), Usd.TimeCode.Default() if len(times) == 1 else time)

        write(cls._scale_op(UsdGeom.Xformable(obj), cls._UNSCALED, False), [[1.0 / s for s in at] for at in scales])
        under = [p for p in obj.GetAllChildren() if p != light] + (list(light.GetAllChildren()) if obj != light else [])
        while under:
            prim = under.pop()
            xformable = UsdGeom.Xformable(prim)
            if not xformable:  # no transform of its own: what is under it has
                under.extend(prim.GetAllChildren())
            elif not xformable.GetResetXformStack():  # else it stands apart from its parents
                write(cls._scale_op(xformable, cls._RESCALED, True), scales)
        return []

    @staticmethod
    def _plain(value: Any) -> Any:
        """*value* as USD takes it: a color as a ``Gf.Vec3f``."""
        from pxr import Gf

        if isinstance(value, (list, tuple)):
            return Gf.Vec3f(*(float(v) for v in value))
        return value

    @staticmethod
    def _sample_ok(key: str, pair: Any) -> bool:
        """Whether *pair* is ``[time, value]`` for *key*."""
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            return False
        time, value = pair
        if isinstance(time, bool) or not isinstance(time, (int, float)):
            return False
        if key == "color":
            return isinstance(value, (list, tuple)) and len(value) == 3 and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
            )
        if isinstance(LightStatement.FALLBACKS.get(key), bool):
            return isinstance(value, bool)
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    @staticmethod
    def _xform_times(prim) -> List[float]:
        """The time samples of *prim*'s transform and its parents', in order."""
        from pxr import UsdGeom

        times = set()
        while prim and not prim.IsPseudoRoot():
            xformable = UsdGeom.Xformable(prim)
            if xformable:
                times.update(xformable.GetTimeSamples())
            prim = prim.GetParent()
        return sorted(times)

    @staticmethod
    def _animated(attr) -> bool:
        """Whether *attr*'s time samples hold more than one value."""
        times = attr.GetTimeSamples()
        if len(times) < 2:
            return False
        first = attr.Get(times[0])
        return any(attr.Get(time) != first for time in times[1:])

    @classmethod
    def _write(cls, prim, entry: Mapping[str, Any], mpu: float) -> List[str]:
        """Make *prim* the light *entry* states; return what it reports."""
        from pxr import Usd, UsdGeom, UsdLux

        light = dict(entry[LightTransfer.LIGHT])
        light_type = light["type"]
        spelled = LightTransfer.spelled(entry[LightTransfer.PATH])
        notices: List[str] = []
        axes = cls._AXES[light_type]
        readable = LightStatement.keys_of(light_type)
        stated = [k for k in light if k not in ("type", "attrs")]
        factor = UsdLightPass.intensity_scale(light, mpu)
        # A size, and an intensity the stage's unit scales, mean a length:
        # written whatever the statement leaves out, its fallback converted.
        # And whether it casts shadows: a reader that reads no fallback takes
        # a light that says nothing for one that casts none (light_readers.json).
        always = list(axes) + (["intensity"] if factor != 1.0 else []) + ["shadow:enable"]
        written = list(dict.fromkeys(stated + always))
        samples: Dict[str, List[Any]] = {}
        for key, pairs in dict(entry.get(LightTransfer.SAMPLES) or {}).items():
            if key not in readable or not isinstance(pairs, (list, tuple)) or not all(
                cls._sample_ok(key, pair) for pair in pairs
            ):
                notices.append(
                    f"The light {spelled}'s {key} samples are no [time, value] pairs of a "
                    f"{light_type}'s {key}; they were not written."
                )
                continue
            samples[key] = list(pairs)
        if prim.GetTypeName() != light_type:
            prim.SetTypeName(light_type)
        for api, wanted in (
            (UsdLux.ShapingAPI, any(k in written or k in samples for k in LightStatement.SHAPING)),
            (UsdLux.ShadowAPI, "shadow:enable" in written or "shadow:enable" in samples),
        ):
            if wanted and not prim.HasAPI(api):
                api.Apply(prim)
            elif not wanted and prim.HasAPI(api):
                prim.RemoveAPI(api)
        stilled = []
        for attr in prim.GetAuthoredAttributes():  # nothing of the exporter's light values stays
            name = attr.GetName()
            if name.startswith("inputs:") or name in LightStatement.ATTRIBUTES:
                key = name[len("inputs:"):] if name.startswith("inputs:") else name
                if key not in samples and cls._animated(attr):
                    stilled.append(key)
                prim.RemoveProperty(name)  # its samples and connections too
        if stilled:
            notices.append(
                f"The light {spelled}'s {', '.join(sorted(stilled))} "
                + ("was" if len(stilled) == 1 else "were")
                + " animated in the exported layer, but its statement carries no samples; "
                "written still, at the statement's value."
            )

        resolved = LightStatement.resolved(light)
        if axes:  # a size is the world size: the light stands unscaled
            notices += cls._unscale(prim, spelled)

        def value_at(key: str, value: Any) -> Any:
            if key in axes:
                return float(value) / mpu
            if key == "intensity":
                return float(value) * factor
            return value

        for key in written:
            attr = prim.GetAttribute(LightStatement.usd_attribute(key))
            attr.Set(cls._plain(value_at(key, resolved[key])))
            if key == "color":
                attr.SetColorSpace(UsdLightPass.COLOR_SPACE)
        times = set()
        for key, pairs in samples.items():
            attr = prim.GetAttribute(LightStatement.usd_attribute(key))
            for time, value in pairs:
                attr.Set(cls._plain(value_at(key, value)), Usd.TimeCode(time))
                if key in axes:
                    times.add(float(time))
            if key == "color":
                attr.SetColorSpace(UsdLightPass.COLOR_SPACE)
        boundable = UsdGeom.Boundable(prim)
        if not boundable:  # a DistantLight: no bounds, whatever the exporter wrote
            prim.RemoveProperty(UsdGeom.Tokens.extent)
            return notices
        extent = boundable.GetExtentAttr()
        extent.Clear()
        for time in [Usd.TimeCode.Default()] + [Usd.TimeCode(t) for t in sorted(times)]:
            bounds = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, time)
            if bounds:
                extent.Set(bounds, time)
        return notices


class UsdLightPass(HelpMixin, _UsdLightPassInternal):
    """Each light a USD layer holds made the light its statement states
    (module docstring): :meth:`apply` on a file, :meth:`author` on a stage.

    Weighed and not adopted (CODE_STANDARD section 15):

    * Each host exporter's own extension point (an export chaser, an export
      hook run as the exporter writes): one per host, so two writers of one
      statement to keep alike; one pass over the written file is one writer
      for every host, on the USD library the host's own export runs on.
    * Switching the exporter's light writer off and writing each light whole
      here: the export then drops the light's transform too (measured), so
      the exporter keeps writing the node and the pass writes its light.
    * Keeping the exporter's scale on a light and dividing each size by it,
      as UsdLux reads a scaled light: the reference reader draws a disk's and
      a sphere's radius unscaled, its own scale or a parent's (measured:
      ``light_readers.json``), so a disk a host sizes by its scale drew 6
      percent bright. A light that stands unscaled reads alike either way.
    """

    #: USD's name for linear Rec.709 (``GfColorSpaceNames->LinearRec709``
    #: from USD 25.05), the color space a light's color is stated in.
    COLOR_SPACE = "lin_rec709_scene"
    #: The stage-unit convention the pass follows, in one statement (the
    #: deliverable format reference renders it).
    STAGE_UNITS = (
        "UsdLux leaves a stage's `metersPerUnit` out of a light's intensity, "
        "so `UsdLightPass` follows the reference renderer's USD reader, which "
        "takes a stage unit for a meter: on a centimeter stage it draws a "
        "normalized light (a DistantLight aside) and a SphereLight drawn as a "
        "point (`treatAsPoint`, or radius 0) at `metersPerUnit` squared of "
        "their brightness in meters (measured: 1e-4, within 1e-6), and every "
        "other light alike. The pass writes those lights' intensity divided "
        "by `metersPerUnit` squared, each size divided by `metersPerUnit` with "
        "the light standing at world scale 1 (the reader draws a disk's and a "
        "sphere's radius unscaled by their transform), angles in degrees as "
        "stated, and the color "
        "in linear Rec.709 (`colorSpace` `lin_rec709_scene`). A reader that "
        "converts lengths but not intensity draws those lights 1 / "
        "`metersPerUnit` squared too bright on such a stage. The readers "
        "measured, and the reference reader's departures from UsdLux (a "
        "normalized SphereLight at four times its radiant intensity): "
        "`file_utils/usd/light_readers.json`."
    )

    @classmethod
    def intensity_scale(cls, statement: Mapping[str, Any], meters_per_unit: float) -> float:
        """What a stage of *meters_per_unit* takes *statement*'s intensity times:
        ``1 / meters_per_unit**2`` for a light whose emission the reference
        reader scales with the stage's length unit -- a normalized light other
        than a DistantLight (its luminance divided by an area in stage units),
        and a SphereLight drawn as a point (``treatAsPoint``, or radius 0) --
        else 1 (a light of a given radiance, or a DistantLight's illuminance,
        has no length in it).

        Parameters:
            statement: A light statement (its keys left out read as UsdLux's fallbacks).
            meters_per_unit: The stage's ``metersPerUnit``.

        Example:
            >>> UsdLightPass.intensity_scale({"type": "RectLight", "normalize": True}, 0.01)
            10000.0
        """
        resolved = LightStatement.resolved(statement)
        scaled = LightStatement.is_point(resolved) or (
            resolved["normalize"] and resolved["type"] != "DistantLight"
        )
        return 1.0 / float(meters_per_unit) ** 2 if scaled else 1.0

    @staticmethod
    def samples_of(statements: Mapping[float, Mapping[str, Any]]) -> Dict[str, List[List[Any]]]:
        """An entry's ``samples`` from one light's statement at each time: each
        key whose value changes, ``[[time, value], ...]`` in time order, a key
        left out read as UsdLux's fallback. How a host states a light it
        animates: its read adapter at each frame, converted as every value is.

        Parameters:
            statements: ``{time: statement}``, every statement of one type.

        Example:
            >>> UsdLightPass.samples_of({1: {"type": "RectLight", "intensity": 1.0},
            ...                          2: {"type": "RectLight", "intensity": 2.0}})
            {'intensity': [[1.0, 1.0], [2.0, 2.0]]}
        """
        times = sorted(statements)
        resolved = [LightStatement.resolved(dict(statements[t])) for t in times]
        out: Dict[str, List[List[Any]]] = {}
        for key in resolved[0] if resolved else ():
            values = [r[key] for r in resolved]
            if key != "type" and any(v != values[0] for v in values[1:]):
                out[key] = [[float(t), v] for t, v in zip(times, values)]
        return out

    @classmethod
    def statement_of(
        cls,
        prim,
        meters_per_unit: float,
        read: Optional[Callable[[Any], Any]] = None,
        time: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """The statement the light *prim* holds, read back by the convention
        :meth:`author` writes it by: each key it authors; each size in meters
        at the prim's world scale, UsdLux's fallback where it authors none;
        and an intensity the stage's unit scales (:meth:`intensity_scale`)
        divided back. The reader of every USD's lights, whoever wrote them.

        Parameters:
            prim: A ``Usd.Prim``.
            meters_per_unit: Its stage's ``metersPerUnit``.
            read: How an authored attribute's value is read (``attr -> value``,
                None for none); by default its value at *time*.
            time: The ``Usd.TimeCode`` the prim's world scale, and by default
                each value, is read at; by default the earliest, the time a
                size is written for.

        Returns:
            dict: The statement; None for a prim of no type a statement has (a dome).
        """
        from pxr import Usd

        light_type = prim.GetTypeName()
        if light_type not in LightStatement.TYPES:
            return None
        when = Usd.TimeCode.EarliestTime() if time is None else time
        get = read or (lambda attr: attr.Get(when))
        statement: Dict[str, Any] = {"type": light_type}
        for key in LightStatement.keys_of(light_type):
            attr = prim.GetAttribute(LightStatement.usd_attribute(key))
            value = get(attr) if attr and attr.HasAuthoredValue() else None
            if value is None:
                continue
            if key == "color":
                statement[key] = [float(c) for c in value]
            elif isinstance(LightStatement.fallback(light_type, key), bool):
                statement[key] = bool(value)
            else:
                statement[key] = float(value)
        axes = cls._AXES[light_type]
        scales = cls._scales(prim, when) if axes else ()
        for key, along in axes.items():
            size = float(statement.get(key, LightStatement.fallback(light_type, key)))
            statement[key] = (
                size
                * float(meters_per_unit)
                * sum(scales[a] for a in along)
                / len(along)
            )
        factor = cls.intensity_scale(statement, meters_per_unit)
        if factor != 1.0:
            stored = float(
                statement.get(
                    "intensity", LightStatement.fallback(light_type, "intensity")
                )
            )
            statement["intensity"] = stored / factor
        return statement

    @classmethod
    def statements(cls, usd_path: str) -> Dict[str, Dict[str, Any]]:
        """``{prim path: statement}`` of every light the USD at *usd_path*
        holds, whoever wrote it (:meth:`statement_of`). A host's importer reads
        a light by its own convention; with this, a host lands the light the
        file states. A light of no type a statement has (a dome, a mesh light)
        is left out.

        Raises:
            RuntimeError: ``pxr`` does not import, or cannot read the file.
        """
        from pythontk.file_utils.usd.layers import UsdLayers

        UsdLayers.resolve()
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(usd_path))
        mpu = UsdGeom.GetStageMetersPerUnit(stage)
        read = ((str(p.GetPath()), cls.statement_of(p, mpu)) for p in stage.Traverse())
        return {path: statement for path, statement in read if statement}

    @classmethod
    def apply(cls, usd_path: str, entries: Iterable[Mapping[str, Any]]) -> List[str]:
        """Make each light of the USD layer at *usd_path* the light its entry
        states, in place (saved), and return what it reports.

        A layer this session already holds is read again from disk first (the
        exporter just wrote it).

        Parameters:
            usd_path: The layer a host's USD export wrote.
            entries: :class:`~pythontk.LightTransfer` entries; ``path`` is the
                prim's names under the stage root, as the exporter wrote them.

        Returns:
            list: One sentence per light it could not write, or found without a statement.

        Raises:
            FileNotFoundError: No USD layer at *usd_path*.
            ValueError: A layer it cannot write in place (a package).
            RuntimeError: ``pxr`` does not import (how to install it said).
        """
        from pythontk.file_utils.usd.layers import UsdLayers

        try:
            layer = UsdLayers._layer(usd_path)
        except ValueError:
            raise FileNotFoundError(f"no USD layer at {usd_path}") from None
        UsdLayers._writable(layer, usd_path)
        from pxr import Usd

        notices = cls.author(Usd.Stage.Open(layer), entries)
        if layer.dirty:
            layer.Save()
        return notices

    @classmethod
    def author(cls, stage, entries: Iterable[Mapping[str, Any]]) -> List[str]:
        """:meth:`apply` on the edit target of *stage*, a ``Usd.Stage`` the
        caller holds and saves (*entries* and the return as :meth:`apply`)."""
        from pxr import Sdf, Tf, UsdGeom, UsdLux

        mpu = UsdGeom.GetStageMetersPerUnit(stage)
        valid, notices = LightTransfer.read(list(entries))
        valid, twice = LightTransfer.distinct(valid)
        notices += twice
        named = set()
        for entry in valid:
            names = [str(name) for name in entry[LightTransfer.PATH]]
            spelled = LightTransfer.spelled(names)
            if not all(Tf.IsValidIdentifier(name) for name in names):
                notices.append(f"The light {spelled} names no prim a USD can hold; its statement was not written.")
                continue
            path = Sdf.Path("/" + "/".join(names))
            prim = stage.GetPrimAtPath(path)
            if not prim:
                notices.append(f"The light {spelled} has no prim at {path}; its statement was not written.")
                continue
            named.add(path)
            is_light = prim.IsA(UsdLux.BoundableLightBase) or prim.IsA(UsdLux.NonboundableLightBase)
            if not is_light and prim.GetTypeName() not in cls._HOLDERS:
                notices.append(
                    f"The light {spelled} names {path}, a {prim.GetTypeName()}, which is no "
                    "light or transform; it was left as written."
                )
                continue
            try:
                notices += cls._write(prim, entry, mpu)
            except Exception as error:  # one light never stops the rest
                notices.append(f"The light {spelled} could not be written ({error}); its prim may be partly written.")
        for prim in stage.Traverse():
            if prim.GetPath() not in named and prim.HasAPI(UsdLux.LightAPI):
                notices.append(f"The light {prim.GetPath()} has no statement; it was left as the exporter wrote it.")
        return notices
