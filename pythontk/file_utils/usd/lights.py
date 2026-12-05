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
bundle, 23.11 and 25.08). Each entry is a :class:`~pythontk.LightTransfer`
entry: ``path``, the prim's names under the stage root as the exporter wrote
them, and ``light``, its statement; ``samples`` (``{key: [[time, value], ...]}``,
in the statement's units) are written as time samples.

Units. The statement is in meters; a stage states its own
(``metersPerUnit``, USD's fallback 0.01). Each size (radius, width, height,
length) is written divided by ``metersPerUnit`` and the prim's world scale
along its axes, so the world size is the statement's; a DistantLight's angle
and a cone's are degrees as stated. UsdLux says nothing of ``metersPerUnit``
and intensity, so the pass follows what the reference renderer's USD reader
draws (:attr:`UsdLightPass.STAGE_UNITS`; the readers measured, by name, in
``light_readers.json`` beside this module): a light whose emission the reader
scales with the stage's length unit -- a normalized one, and a SphereLight
drawn as a point -- is written at its intensity divided by ``metersPerUnit``
squared (:meth:`UsdLightPass.intensity_scale`).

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
(:meth:`UsdLightPass.samples_of`, from its read at each frame); a size
under an animated scale is written at each of its transforms' samples. What
only a host states (``attrs``) has no place in USD and is not written. Every ``pxr`` import sits in the path that uses it.
"""

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.lighting.light_statement import LightStatement
from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer
from pythontk.core_utils.help_mixin import HelpMixin


class _UsdLightPassInternal:
    """Per-prim work behind :class:`UsdLightPass`."""

    #: Each size key's local axes, per type: the world scale along them divides it.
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

    @staticmethod
    def _scales(prim, time) -> Tuple[float, float, float]:
        """The prim's world scale along each of its local axes at *time*."""
        from pxr import Gf, UsdGeom

        m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
        return tuple(Gf.Vec3d(m[i][0], m[i][1], m[i][2]).GetLength() for i in range(3))

    @classmethod
    def _size(
        cls, value: float, axes: Tuple[int, ...], scales: Sequence[float], mpu: float
    ) -> Tuple[Optional[float], Optional[str]]:
        """A size in meters as the prim's local value: ``(value, note)``,
        ``value`` None where the prim's scale along *axes* is zero."""
        along = [scales[a] for a in axes]
        mean = sum(along) / len(along)
        if mean <= 0.0:
            return None, "its scale is zero"
        note = None
        if max(along) - min(along) > cls._EVEN * mean:
            note = "is scaled unevenly across it, so it was set by their mean"
        return float(value) / mpu / mean, note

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
        written = list(dict.fromkeys(stated + list(axes) + (["intensity"] if factor != 1.0 else [])))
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

        def value_at(key: str, value: Any, time) -> Any:
            if key in axes:
                size, note = cls._size(value, axes[key], cls._scales(prim, time), mpu)
                if note:
                    notices.append(f"The light {spelled} {note} ({key}).")
                return size
            if key == "intensity":
                return float(value) * factor
            return value

        for key in written:
            attr = prim.GetAttribute(LightStatement.usd_attribute(key))
            value = value_at(key, resolved[key], Usd.TimeCode.EarliestTime())
            if value is None:
                continue
            attr.Set(cls._plain(value))
            if key == "color":
                attr.SetColorSpace(UsdLightPass.COLOR_SPACE)
        times = set()
        # A size under an animated scale: written at each of the transforms'
        # samples (the prim's and its parents'), so its world size holds.
        moving = cls._xform_times(prim)
        for key in axes:
            if key in samples or key not in written or len(moving) < 2:
                continue
            values = [value_at(key, resolved[key], Usd.TimeCode(t)) for t in moving]
            if None in values or max(values) - min(values) <= cls._EVEN * max(values):
                continue
            attr = prim.GetAttribute(LightStatement.usd_attribute(key))
            for t, value in zip(moving, values):
                attr.Set(float(value), Usd.TimeCode(t))
            times.update(moving)
        for key, pairs in samples.items():
            attr = prim.GetAttribute(LightStatement.usd_attribute(key))
            for time, value in pairs:
                value = value_at(key, value, Usd.TimeCode(time))
                if value is not None:
                    attr.Set(cls._plain(value), Usd.TimeCode(time))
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
        return list(dict.fromkeys(notices))  # a size written at each time says it once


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
        "by `metersPerUnit` squared, each size divided by `metersPerUnit` and "
        "the prim's world scale, angles in degrees as stated, and the color "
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
        light_type = resolved["type"]
        point = light_type == "SphereLight" and (resolved["treatAsPoint"] or resolved["radius"] == 0.0)
        scaled = point or (resolved["normalize"] and light_type != "DistantLight")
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
            RuntimeError: ``pxr`` does not import (how to install it said).
        """
        from pythontk.file_utils.usd.layers import UsdLayers

        UsdLayers.resolve()
        from pxr import Sdf, Usd

        layer = Sdf.Layer.Find(str(usd_path))
        if layer is not None:
            layer.Reload(True)  # forced: an unforced reload trusts the file's time stamp
        else:
            layer = Sdf.Layer.FindOrOpen(str(usd_path))
        if layer is None:
            raise FileNotFoundError(f"no USD layer at {usd_path}")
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
