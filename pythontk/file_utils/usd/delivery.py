# !/usr/bin/python
# coding=utf-8
"""A USD delivery as one ``.usdz`` package.

A delivered USD is the layer its host's exporter wrote, the scene's records
and every file either names, in one file::

    <stem>.usdz
        <stem>.usda    the root layer, text: the stage's own metadata, the
                       host's layer as its one sublayer, and the prim
                       ``data_export`` under the default prim, each scene
                       record a ``custom string userProperties:<key>`` holding
                       the JSON text an FBX holds as that node's user property;
                       and on each prim a record names, the id its entry points
                       by (``RecordIds``)
        <stem>.usdc    the host's layer, written anew with what it states (a
                       file it names outside its folder, named where that
                       file rides; a face that turns inward, the triangles it
                       is: USD's renderers draw a face as a fan; an opacity
                       read off a picture's alpha, a gray map of its own:
                       an importer may keep no picture's alpha)
        textures/      the files the layer names, at the paths it names them
                       by (a tile set's ``<UDIM>`` path, each of its files),
                       and each file only a record names
        audio/         the sounds the ``audio`` record's cues play

The records are written here, over the host's layer, and not by the host: each
host's exporter writes a node's own values by a mechanism of its own, where
this is one pass for every host, and the layer a host writes stays the bare
layer it is everywhere else. USD reads a stage's metadata (default prim, up
axis, units, time codes) from its root layer alone, so the root layer restates
the host layer's.

Media ride inside (the delivered file's rule): a file of a type a ``.usdz``
does not take stops the write before anything is staged, named with the types
it does take (``UsdzPackager.check_types``); nothing is converted or renamed
silently. A file outside the layer's folder is brought in under ``textures/``
(a sound under ``audio/``), numbered where a file of the layer's folder holds
that path, and the packaged copy of the layer names it there; the host's own
file is never edited.

USD's own packager is not the writer (``UsdUtils.CreateNewUsdzPackage``,
measured on USD 26.05): it takes a layer and no further file, where a record
names files the layer does not (a lightmap, a cue's sound); it packs a file of
a type the container does not list; and it names a file outside the layer's
folder by a numbered folder of its own (``0/wood.png``). The archive is
written by the one writer every ``.usdz`` here has, ``UsdzPackager.package``.

Over the interpreter's own ``pxr`` (:class:`UsdLayers`): the calls keep to the
API USD 23.11 and 26 share.
"""

import json
import logging
import os
import posixpath
import re
import zipfile
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from pythontk.audio_utils._audio_utils import AudioUtils
from pythontk.core_utils.engines.rig_graph.rig_machinery import RigMachinery
from pythontk.core_utils.engines.scene_export._effect_keys import EffectKeys
from pythontk.core_utils.engines.scene_export.handoff_record import HandoffRecord
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds, Stated
from pythontk.core_utils.engines.scene_export.scene_records import NodeNames, RecordSpec, SceneRecords, Scope
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.file_utils.usd._usd import USD_EXTENSIONS, UsdzPackager
from pythontk.file_utils.usd.layers import UsdLayers


class _UsdDeliveryInternal:
    """The package's parts, each gathered apart from the write."""

    @staticmethod
    def _carrier_path(host: Any) -> str:
        """Where the scene's own carrier stands in a stage over *host*: a
        child of the default prim, the one root a delivery's prims stand
        under and all a referencing stage receives; a root prim where the
        layer names none."""
        name = SceneStoreBase.name(Scope.DELIVERABLE)
        default = str(host.defaultPrim or "").strip("/")
        return f"/{default}/{name}" if default else f"/{name}"

    @classmethod
    def _place_files(cls, host: Any, folder: str, entries: Dict[str, str]):
        """Give each file *host* names its place in the package, in *entries*
        (``{path inside: source}``): a file in the layer's folder at the path
        the layer names it by, any other under ``textures/`` or ``audio/``.

        A path that names a tile set (``<UDIM>``) places each of its files.

        Returns ``(layer, unresolved)``: a copy of the layer naming each file
        where it now rides, and each path that is no file on disk, left as
        written. An asset array's empty entries keep
        their places (:meth:`_keep_empty_entries`).

        Raises:
            ValueError: The layer composes another layer file, whose own files
                this pass would not follow.
        """
        from pxr import Sdf, UsdUtils

        copy = Sdf.Layer.CreateAnonymous()
        copy.TransferContent(host)  # the host's layer is read, never edited
        seen: Dict[str, Tuple[str, Dict[str, str], str]] = {}
        brought: Dict[str, str] = {}
        composed: List[str] = []
        unresolved: List[str] = []

        def survey(authored: str) -> str:
            """Every file in the layer's folder takes its own path first, so
            one brought in is numbered around them whichever the layer names
            first; the layer is left as it is."""
            if not authored or authored in seen:
                return authored
            source = os.path.normpath(
                authored if os.path.isabs(authored) else os.path.join(folder, authored)
            )
            files = cls._tiles(source)
            try:
                inside = os.path.relpath(source, folder).replace("\\", "/")
            except ValueError:  # another drive
                inside = "../"
            inside = "" if inside.startswith("../") else inside
            if not files:
                unresolved.append(authored)
            elif os.path.splitext(source)[1].lower() in USD_EXTENSIONS:
                composed.append(authored)
                files = {}
            seen[authored] = source, files, inside
            if inside:
                for tile, file in files.items():
                    entries.setdefault(inside.replace(cls._UDIM, tile), file)
            return authored

        def place(authored: str) -> str:
            source, files, inside = seen.get(authored) or ("", {}, "")
            if not files:
                return authored
            if not inside:
                if source not in brought:
                    brought[source] = cls._arcname(os.path.basename(source), entries, files)
                    for tile, file in files.items():
                        entries[brought[source].replace(cls._UDIM, tile)] = file
                inside = brought[source]
            elif not os.path.isabs(authored):
                return authored
            return "./" + inside

        arrays = cls._empty_entries(copy)

        def visit(each: Callable[[str], str]) -> None:
            try:
                UsdUtils.ModifyAssetPaths(copy, each, keepEmptyPathsInArrays=True)
            except TypeError:  # USD 23.11 binds no such flag
                UsdUtils.ModifyAssetPaths(copy, each)
            cls._keep_empty_entries(copy, arrays)

        visit(survey)
        if composed:
            raise ValueError(
                f"{host.realPath} composes {', '.join(sorted(set(composed)))}: a delivery "
                "packages one layer and the files it names. Flatten the stage first."
            )
        if any(files and (not inside or os.path.isabs(authored)) for authored, (_, files, inside) in seen.items()):
            visit(place)
        return copy, unresolved

    @staticmethod
    def _drop_stamps(layer: Any) -> None:
        """Take each stamp a record states whole
        (``HandoffRecord.restated_properties``) off every prim of *layer*: no
        reader of the format reads one, so it stays out of a delivery, as of an
        FBX (``MeshConvert.finish_fbx_deliverable``)."""
        from pxr import Sdf

        names = {f"{UsdLayers.RECORD_NAMESPACE}:{stamp}" for stamp in HandoffRecord.restated_properties()}
        held: List[Any] = []
        layer.Traverse(
            Sdf.Path.absoluteRootPath, lambda path: held.append(path) if path.name in names else None
        )
        for path in held:
            del layer.GetPrimAtPath(path.GetPrimOrPrimVariantSelectionPath()).properties[path.name]

    @staticmethod
    def _prims(layer: Any) -> Iterator[Any]:
        """Each prim spec of *layer*, those a variant holds too, in document order."""
        held = [layer.pseudoRoot]
        while held:
            spec = held.pop()
            if spec.path.IsPrimPath():
                yield spec
            sets = spec.variantSets.values()
            variants = [each.primSpec for chosen in sets for each in chosen.variants.values()]
            held += [*spec.nameChildren, *variants][::-1]

    @classmethod
    def _point(
        cls, layer: Any, payloads: Mapping[str, Any], places: Mapping[str, str]
    ) -> Tuple[Stated, Dict[str, List[str]], Dict[Tuple[Any, str], str]]:
        """Point *payloads*, the records a delivery of *layer* holds, at its prims by
        the ids each carries (:class:`RecordIds`): a string ``userProperties:`` on
        the prim, whatever id it held before gone. A joint is no prim, so its
        ``Skeleton`` holds each id of its joints with the joint's path, in one
        table (:attr:`RecordIds.JOINTS`). Which object of the scene a prim or a joint
        is, its exporter says (*places*: :meth:`package`); its own path says it too,
        to an entry made of the layer (``MeshConvert.usd_highlight_probes``). Beside
        the pointed records: each id with the paths of its prims (a joint's has none),
        and each such property's text by its prim's path and its name, for the
        package's root layer, which every reader of the records reads."""
        own_names = (RecordIds.KEY, RecordIds.JOINTS)
        key, table = (f"{UsdLayers.RECORD_NAMESPACE}:{name}" for name in own_names)
        rows: List[Tuple[Optional[str], Tuple[Optional[str], str]]] = []
        holders: List[Tuple[List[Any], str]] = []  # each object's specs, and the path of a joint
        at: Dict[Any, int] = {}
        for spec in cls._prims(layer):
            path = spec.path.StripAllVariantSelections()
            stated = spec.properties
            held = {name: stated[name].default for name in (key, table) if name in stated}
            for name in held:
                del stated[name]
            if path in at:  # as another variant states it
                holders[at[path]][0].append(spec)
                continue
            at[path] = len(rows)
            chain = spec.attributes.get("joints") if spec.typeName == "Skeleton" else None
            carried = RecordIds.joints(held.get(table))
            for joint in ("", *map(str, (chain.default if chain is not None else None) or ())):
                stands = f"{path}/{joint}" if joint else str(path)
                own = (places.get(stands), RecordSpec.place([stands]))
                rows.append((carried.get(joint) if joint else held.get(key), own))
                holders.append(([spec], joint))
        pointed = RecordIds(rows).state(payloads)
        texts: Dict[Tuple[Any, str], Any] = {}
        prims: Dict[str, List[str]] = {}
        for index, id in pointed.ids.items():
            specs, joint = holders[index]
            own = prims.setdefault(id, [])
            if joint:
                texts.setdefault((specs[0].path, table), {})[id] = joint
            else:
                own.append(str(specs[0].path.StripAllVariantSelections()))
                texts.update(((spec.path, key), id) for spec in specs)
        return pointed, prims, {at: text if isinstance(text, str) else json.dumps(text) for at, text in texts.items()}

    @staticmethod
    def _concave_faces(layer: Any) -> Dict[Any, Dict[int, List[Tuple[int, int, int]]]]:
        """``{mesh path: its faces that turn inward}`` (``Polyline.concave_faces``)
        of each mesh of *layer* a reader draws as it is: one it subdivides, or
        whose faces change over time, is left."""
        from pxr import Sdf

        from pythontk.geo_utils.polyline import Polyline

        found: Dict[Any, Dict[int, List[Tuple[int, int, int]]]] = {}

        def visit(path: Any) -> None:
            spec = layer.GetPrimAtPath(path) if path.IsPrimPath() or path.IsPrimVariantSelectionPath() else None
            if spec is None or spec.typeName != "Mesh":
                return
            held = {name: spec.attributes.get(name) for name in ("points", "faceVertexCounts", "faceVertexIndices")}
            scheme = spec.attributes.get("subdivisionScheme")
            if scheme is None or scheme.default != "none" or any(attr is None for attr in held.values()):
                return
            counts, indices = held["faceVertexCounts"], held["faceVertexIndices"]
            if any(layer.GetNumTimeSamplesForPath(attr.path) or attr.default is None for attr in (counts, indices)):
                return
            times = layer.ListTimeSamplesForPath(held["points"].path)
            points = held["points"].default
            if points is None and times:
                points = layer.QueryTimeSample(held["points"].path, times[0])
            if points:
                concave = Polyline.concave_faces(points, counts.default, indices.default)
                if concave:
                    found[path] = concave

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        return found

    @classmethod
    def _split_faces(cls, layer: Any, found: Mapping[Any, Mapping[int, List[Tuple[int, int, int]]]]) -> None:
        """Write each face *found* names (:meth:`_concave_faces`) as its
        triangles, in place of it, with all its corners hold: each value per
        corner follows its corner, each per face its face, and each list of
        faces (a subset's, the holes') names the triangles."""
        import numpy as np

        def rewrite(attr: Any, pick: Callable[[Any], Any]) -> None:
            """*attr*'s every value as *pick* makes it, its default's and each time's."""
            if attr.default is not None:
                attr.default = pick(attr.default)
            for time in layer.ListTimeSamplesForPath(attr.path):
                layer.SetTimeSample(attr.path, time, pick(layer.QueryTimeSample(attr.path, time)))

        def taken(attr: Any, rows: Any, width: int = 1) -> None:
            """Keep of *attr* its *rows* alone, each *width* values."""
            entries = (rows[:, None] * width + np.arange(width)).reshape(-1)

            def pick(value: Any) -> Any:
                if len(value) <= entries.max():
                    return value  # too few for its faces: as unreadable as it was
                if hasattr(type(value), "FromNumpy"):
                    return type(value).FromNumpy(np.asarray(value)[entries])
                return type(value)([value[at] for at in entries.tolist()])  # tokens, strings

            rewrite(attr, pick)

        for path, concave in found.items():
            mesh = layer.GetPrimAtPath(path)
            counts = np.asarray(mesh.attributes["faceVertexCounts"].default, np.int64)
            starts = np.cumsum(counts) - counts
            parts = np.ones_like(counts)
            parts[list(concave)] = [len(triangles) for triangles in concave.values()]
            faces = np.repeat(np.arange(len(counts)), parts)  # the face each new one was
            sizes = np.where(parts[faces] > 1, 3, counts[faces])
            first = np.cumsum(sizes) - sizes
            corners = np.arange(sizes.sum()) + np.repeat(starts[faces] - first, sizes)  # the corner each was
            for face, triangles in concave.items():
                at = first[np.searchsorted(faces, face)]
                corners[at : at + 3 * len(triangles)] = starts[face] + np.ravel(triangles)
            mesh.attributes["faceVertexCounts"].default = type(mesh.attributes["faceVertexCounts"].default)(sizes.tolist())
            taken(mesh.attributes["faceVertexIndices"], corners)
            for name, attr in mesh.attributes.items():
                rows = {"faceVarying": corners, "uniform": faces}.get(attr.GetInfo("interpolation"))
                if rows is None or not (name == "normals" or name.startswith("primvars:")):
                    continue
                indexed = mesh.attributes.get(f"{name}:indices")
                if indexed is not None:
                    taken(indexed, rows)
                else:
                    taken(attr, rows, attr.GetInfo("elementSize") or 1)

            listed = [mesh.attributes.get("holeIndices")]
            for child in mesh.nameChildren:
                kind = child.attributes.get("elementType")
                if child.typeName == "GeomSubset" and (kind is None or kind.default in (None, "face")):
                    listed.append(child.attributes.get("indices"))
            for attr in filter(None, listed):  # the faces they are now
                rewrite(attr, lambda value, now=faces: type(value)(np.flatnonzero(np.isin(now, np.asarray(value))).tolist()))

    @classmethod
    def _own_opacity(cls, layer: Any, entries: Dict[str, str], folder: str) -> None:
        """Give each surface of *layer* that reads its opacity off a picture's
        alpha a gray map of its own, the alpha written into *folder* and placed
        in *entries*: every reader reads a gray map, where an importer may keep
        no picture's alpha (one drew a soft shadow as an even gray sheet,
        measured 2026-12-07). The picture stays, the color reading it; named in
        the gray map's custom data (``UsdMaterials.ALPHA_OF``), the two read
        back as the one image they are."""
        from pxr import Sdf, Usd, UsdShade

        from pythontk.file_utils.usd.materials import UsdMaterials

        made: Dict[str, Optional[str]] = {}
        readers: Dict[Any, Any] = {}
        stage = Usd.Stage.Open(layer)
        for prim in list(stage.Traverse()):
            surface = UsdShade.Shader(prim) if prim.IsA(UsdShade.Shader) else None
            opacity = surface.GetInput("opacity") if surface and surface.GetIdAttr().Get() == "UsdPreviewSurface" else None
            source = opacity.GetConnectedSource() if opacity and opacity.HasConnectedSource() else None
            texture = UsdShade.Shader(source[0].GetPrim()) if source and str(source[1]) == "a" else None
            if not texture or texture.GetIdAttr().Get() != "UsdUVTexture":
                continue
            at = texture.GetPath()
            if at not in readers:
                held = texture.GetInput("file").GetValueProducingAttributes() if texture.GetInput("file") else ()
                authored = held[0].Get().path if held and held[0].Get() else ""
                if authored not in made:
                    made[authored] = cls._alpha_map(authored, entries, folder)
                if not made[authored] or layer.GetPrimAtPath(at) is None:
                    continue
                name, number = f"{at.name}_opacity", 1
                while stage.GetPrimAtPath(at.ReplaceName(name)):
                    name, number = f"{at.name}_opacity{number}", number + 1
                Sdf.CopySpec(layer, at, layer, at.ReplaceName(name))  # its wrap modes, and the UVs it reads
                reader = UsdShade.Shader(stage.GetPrimAtPath(at.ReplaceName(name)))
                for output in reader.GetOutputs():
                    reader.GetPrim().RemoveProperty(output.GetFullName())
                reader.CreateInput("file", Sdf.ValueTypeNames.Asset).ClearSources()
                reader.GetInput("file").Set(Sdf.AssetPath("./" + made[authored]))
                reader.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                for key in ("scale", "bias"):  # the alpha's, which the gray map's red now is
                    value = texture.GetInput(key).Get() if texture.GetInput(key) else None
                    if value is not None:
                        reader.GetInput(key).Set(type(value)(value[3], value[3], value[3], value[3]))
                reader.GetPrim().SetCustomDataByKey("gltf", {UsdMaterials.ALPHA_OF: authored})
                readers[at] = reader.CreateOutput("r", Sdf.ValueTypeNames.Float)
            opacity.ConnectToSource(readers[at])

    @classmethod
    def _alpha_map(cls, authored: str, entries: Dict[str, str], folder: str) -> Optional[str]:
        """Where the alpha of the picture a layer names *authored* rides as a
        gray map, written into *folder* and placed in *entries* (a tile set's,
        each tile's); None where it holds none, or is no picture read here."""
        try:
            from PIL import Image
        except ImportError:  # its alpha stays where it is
            return None
        from pythontk.img_utils._img_utils import ImgUtils

        name = posixpath.normpath(authored.replace("\\", "/"))
        tile = re.compile(re.escape(name).replace(re.escape(cls._UDIM), r"(?P<tile>\d{4})"))
        alphas: Dict[str, Any] = {}
        for inside, source in entries.items():
            found = tile.fullmatch(inside)
            if not found:
                continue
            try:
                with ImgUtils.allow_large_images(), Image.open(source) as picture:
                    if "A" not in picture.getbands() and "transparency" not in picture.info:
                        return None
                    alphas[found.groupdict().get("tile", "")] = picture.convert("RGBA").getchannel("A")
            except OSError:  # an EXR, whose alpha PIL does not read
                return None
        if not alphas:
            return None
        stem = posixpath.splitext(posixpath.basename(name))[0]
        stem = re.sub(rf"([._]?{re.escape(cls._UDIM)})?$", lambda m: "_opacity" + (m.group(1) or ""), stem, count=1)
        placed = cls._arcname(f"{stem}.png", entries, alphas)
        for number, alpha in alphas.items():
            inside = placed.replace(cls._UDIM, number)
            entries[inside] = os.path.join(folder, posixpath.basename(inside))
            alpha.save(entries[inside])
        return placed

    @staticmethod
    def _empty_entries(layer: Any) -> Dict[Tuple[str, Optional[float]], List[str]]:
        """Each asset array *layer* holds with an empty entry, by its
        attribute's path and time (``None``: its default), as its entries."""
        from pxr import Sdf

        found: Dict[Tuple[str, Optional[float]], List[str]] = {}

        def visit(path: Any) -> None:
            spec = layer.GetAttributeAtPath(path) if path.IsPropertyPath() else None
            if not spec or spec.typeName != Sdf.ValueTypeNames.AssetArray:
                return
            values = [(None, spec.default)] if spec.HasDefaultValue() else []
            values += [(t, layer.QueryTimeSample(path, t)) for t in layer.ListTimeSamplesForPath(path)]
            for time, value in values:
                if isinstance(value, Sdf.AssetPathArray):
                    entries = [each.path for each in value]
                    if "" in entries:
                        found[(str(path), time)] = entries

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        return found

    @staticmethod
    def _keep_empty_entries(
        layer: Any, arrays: Mapping[Tuple[str, Optional[float]], Sequence[str]]
    ) -> None:
        """Put back in its place each empty entry of *arrays* (:meth:`_empty_entries`)
        that ``UsdUtils.ModifyAssetPaths`` dropped from *layer*: an entry's
        place is its meaning. USD 23.11's drops them, and so does 26.11's
        with its flag to keep them set, where 26.05's keeps them."""
        from pxr import Sdf

        for (path, time), entries in arrays.items():
            spec = layer.GetAttributeAtPath(path)
            value = spec.default if time is None else layer.QueryTimeSample(path, time)
            kept = [each.path for each in value] if isinstance(value, Sdf.AssetPathArray) else None
            if kept is None or len(kept) != sum(1 for entry in entries if entry):
                continue  # whole, or no longer the array it was
            rest = iter(kept)
            whole = Sdf.AssetPathArray(["" if not entry else next(rest) for entry in entries])
            if time is None:
                spec.default = whole
            else:
                layer.SetTimeSample(path, time, whole)

    #: What stands for a tile's number in the one path a tile set is named by.
    _UDIM = "<UDIM>"

    @classmethod
    def _tiles(cls, source: str) -> Dict[str, str]:
        """The file(s) the path *source* names, each by what stands for
        ``<UDIM>`` in it: the one file under ``""``, a tile set's by their
        four digits; ``{}`` where none is on disk."""
        folder, name = os.path.split(source)
        if cls._UDIM not in name:
            return {"": source} if os.path.isfile(source) else {}
        tile = re.compile(re.escape(name).replace(re.escape(cls._UDIM), r"(\d{4})"), re.IGNORECASE)
        try:
            names = sorted(os.listdir(folder))
        except OSError:
            return {}
        return {
            found.group(1): os.path.join(folder, each)
            for each in names
            for found in [tile.fullmatch(each)]
            if found
        }

    @classmethod
    def _arcname(cls, name: str, entries: Mapping[str, Any], tiles: Iterable[str] = ("",)) -> str:
        """*name*'s path inside the package, by its type: a sound under
        ``audio/``, any other file under ``textures/``; numbered where another
        file holds that path, or any of a tile set's (*tiles*: what stands
        for ``<UDIM>`` in each of its files)."""
        folder = (
            UsdDelivery.AUDIO
            if os.path.splitext(name)[1].lower() in AudioUtils.SOURCE_EXTENSIONS
            else UsdDelivery.TEXTURES
        )
        stem, ext = os.path.splitext(name)
        tiles = list(tiles)
        arc, number = f"{folder}/{name}", 1
        while any(arc.replace(cls._UDIM, tile) in entries for tile in tiles):
            arc, number = f"{folder}/{stem}_{number}{ext}", number + 1
        return arc

    @staticmethod
    def _respelled(host: Any, records: Mapping[str, str], payloads: Dict[str, Any]) -> Dict[str, str]:
        """*records* with each node and material named as *host* spells its
        prim (``RecordSpec.names``: "as the file spells it"), *payloads* with
        them: a prim's name cannot hold ``ns:lid.001``, which a host writes as
        ``ns_lid_001``, or ``lid_001`` with its namespace stripped. A name the
        layer holds in no spelling stays."""
        spell = UsdLayers._speller(host)
        texts = dict(records)
        for spec in SceneRecords.deliverable():
            if spec.names and spec.key in payloads:
                stated = spec.renamed(payloads[spec.key], spell)
                if stated is not payloads[spec.key]:
                    payloads[spec.key], texts[spec.key] = stated, json.dumps(stated)
        return texts

    @staticmethod
    def _payloads(records: Mapping[str, str]) -> Dict[str, Any]:
        """Each of *records* that is JSON text, decoded."""
        payloads: Dict[str, Any] = {}
        for key, text in records.items():
            try:
                payloads[key] = json.loads(text)
            except (TypeError, ValueError):
                continue
        return payloads

    @staticmethod
    def _named(item: Any) -> Tuple[str, str]:
        """``(file name, path)`` of one of ``files``: a pair, or a path that
        rides under its own file name."""
        if isinstance(item, (tuple, list)):
            return str(item[0]), str(item[1])
        return os.path.basename(str(item)), str(item)

    @staticmethod
    def _targets(prim: Any) -> List[str]:
        """The paths of the prims the relationships and connections of *prim* name."""
        found = [target for rel in prim.GetRelationships() for target in rel.GetTargets()]
        found += [source for attr in prim.GetAttributes() if attr.HasAuthoredConnections() for source in attr.GetConnections()]
        return [str(path.GetPrimPath()) for path in found]

    #: Where a step lands before its jump, in time codes: USD interpolates a
    #: color linearly between samples, so a held value is sampled again
    #: just before the next.
    _JUMP = 1e-3

    @classmethod
    def _author_timed(
        cls,
        root: Any,
        host: Any,
        payloads: Mapping[str, Any],
        entries: Mapping[str, str],
        log: Any,
        held_by: Mapping[str, Sequence[str]],
    ) -> Dict[str, int]:
        """State the records that count from a take's start on *root*'s one
        timeline, over the prims of *host* (the host's layer): each take at
        the range the ``animation`` record states for it, ``""`` (a file with
        no shots) at the layer's own start. Each ``audio`` cue becomes a
        ``SpatialAudio`` prim under ``<default prim>/Audio``; the
        ``render_effects`` curves become time samples on each node's
        ``visibility`` (its presence: visibility on and opacity above 0, as a
        GLB's gate) and on each material entry's surface
        ``inputs:emissiveColor`` (its color times strength, weight and
        tint), a take that states no curve of a target holding its rest.
        ``opacity`` and ``highlight`` blends, which no USD reader plays
        without a material of its own per node, are the record's alone. An
        effect's node is each prim of *held_by*, ``{id: the paths of its prims}``.

        Returns:
            ``{"cues", "nodes", "materials", "unplaced"}``: what was stated,
            and the takes with no range to place them at.
        """
        from pxr import Gf, Sdf, Usd, UsdShade

        rate = float(root.timeCodesPerSecond or root.framesPerSecond or 24.0)
        # Each shot's take by its clip, matched ignoring case: (name, start, end).
        starts: Dict[str, Tuple[str, float, float]] = {}
        animation = payloads.get(SceneRecords.SHOTS.key)
        for shot in (animation or {}).get("shots") or () if isinstance(animation, Mapping) else ():
            if isinstance(shot, Mapping) and shot.get("clip") and all(
                isinstance(shot.get(k), (int, float)) and not isinstance(shot.get(k), bool) for k in ("start", "end")
            ):
                clip = str(shot["clip"])
                starts[clip.lower()] = (clip, float(shot["start"]), float(shot["end"]))
        first = float(root.startTimeCode) / rate if root.HasStartTimeCode() else 0.0
        last = float(root.endTimeCode) / rate if root.HasEndTimeCode() else first
        unplaced: set = set()

        def window(clip: str) -> Optional[Tuple[float, float]]:
            if not clip:
                return (first, last)
            found = starts.get(clip.lower())
            if found is None:
                unplaced.add(clip)
                return None
            return found[1:]

        stage = Usd.Stage.Open(host)
        default = str(host.defaultPrim or "").strip("/")
        stated = {"cues": 0, "nodes": 0, "materials": 0}

        # The cues: one SpatialAudio prim each, its sound the package's copy.
        audio, refusal = SceneRecords.accepted(SceneRecords.AUDIO, payloads.get(SceneRecords.AUDIO.key))
        if refusal:
            log.warning("USD delivery: %s", refusal)
        cues = (audio or {}).get("cues") or ()
        sounds = {os.path.basename(arc).lower(): arc for arc in entries if arc.startswith(UsdDelivery.AUDIO + "/")}
        if cues:
            scope = Sdf.Path(f"/{default}/Audio" if default else "/Audio")
            spec = Sdf.CreatePrimInLayer(root, scope)
            spec.specifier, spec.typeName = Sdf.SpecifierDef, "Scope"
        for index, cue in enumerate(cues):
            if not isinstance(cue, Mapping):
                continue
            span = window(str(cue.get("clip") or ""))
            arc = sounds.get(str(cue.get("sound") or "").lower())
            if span is None or arc is None:
                continue
            stem = re.sub(r"\W", "_", os.path.splitext(str(cue["sound"]))[0]) or "sound"
            prim = Sdf.CreatePrimInLayer(root, scope.AppendChild(f"cue{index}_{stem}"))
            prim.specifier, prim.typeName = Sdf.SpecifierDef, "SpatialAudio"
            for name, kind, value in (
                ("filePath", Sdf.ValueTypeNames.Asset, Sdf.AssetPath("./" + arc)),
                ("auralMode", Sdf.ValueTypeNames.Token, "nonSpatial"),
                ("playbackMode", Sdf.ValueTypeNames.Token, "onceFromStartToEnd"),
                ("startTime", Sdf.ValueTypeNames.TimeCode, Sdf.TimeCode(round((span[0] + float(cue["time"])) * rate, 6))),
                ("endTime", Sdf.ValueTypeNames.TimeCode, Sdf.TimeCode(round((span[0] + float(cue["stop"])) * rate, 6))),
                ("mediaOffset", Sdf.ValueTypeNames.Double, float(cue.get("offset") or 0.0)),
            ):
                Sdf.AttributeSpec(prim, name, kind, Sdf.VariabilityUniform).default = value
            stated["cues"] += 1

        # The effects, take by take.
        effects = payloads.get(SceneRecords.VISIBILITY.key)
        if isinstance(effects, Mapping):
            effects, refusal = SceneRecords.accepted(SceneRecords.VISIBILITY, effects, shape=False)
            if refusal:
                log.warning("USD delivery: %s", refusal)
        curves = (effects or {}).get("curves") or () if isinstance(effects, Mapping) else ()
        if curves:
            transport = SceneRecords.TRANSPORT
            by_target: Dict[Tuple[str, str], Dict[str, List[Any]]] = {}
            for curve in curves:
                if isinstance(curve, Mapping) and curve.get("target"):
                    keys = [tuple(k) for k in curve.get("keys") or () if isinstance(k, (list, tuple)) and len(k) >= 3]
                    by_target.setdefault((EffectKeys.target(curve), str(curve.get("channel"))), {})[
                        str(curve.get("clip") or "")
                    ] = keys
            # Every take of a target's curves, and every shot's -- in which a
            # target no curve states holds its rest -- each once.
            named = {c.lower(): c for per in by_target.values() for c in per}
            clips = [*named.values(), *(n for k, (n, _s, _e) in starts.items() if k not in named)]
            spans = {c: s for c in clips if (s := window(c)) is not None}
            for per in by_target.values():  # each take as the spans name it
                for clip in [c for c in per if c not in spans and c.lower() in named]:
                    per[named[clip.lower()]] = per.pop(clip)

            def held(keys, at):
                return EffectKeys.at(keys, at)[0] if keys else None

            # Presence: a node's visibility, on while its visibility is on and
            # its opacity above 0; a take that states neither holds it visible.
            # Several prims of one id are each of them (one under another
            # inherits it), as a GLB's gate and an FBX's visibility take it. An id
            # nothing carries is said by the records' own pointing (:meth:`_point`).
            for target in sorted({t for (t, ch) in by_target if ch in ("visibility", "opacity")}):
                named_paths = [Sdf.Path(path) for path in held_by.get(target, ())]
                if not named_paths:
                    if target in held_by:
                        name = next(c["target"] for c in curves if EffectKeys.target(c) == target)
                        log.warning("USD delivery: %s is a joint, which no USD hides: its presence is not stated.", name)
                    continue
                shown: Dict[float, str] = {}
                for clip, (start, _end) in spans.items():
                    vis = by_target.get((target, "visibility"), {}).get(clip)
                    opa = by_target.get((target, "opacity"), {}).get(clip)
                    for at, on in EffectKeys.presence(vis, opa) or [(0.0, 1)]:
                        shown[round((start + max(0.0, at)) * rate, 6)] = "inherited" if on else "invisible"
                for path in named_paths:
                    if any(path != other and path.HasPrefix(other) for other in named_paths):
                        continue
                    attr = Sdf.AttributeSpec(Sdf.CreatePrimInLayer(root, path), "visibility", Sdf.ValueTypeNames.Token)
                    attr.default = "inherited"
                    for code, token in shown.items():
                        root.SetTimeSample(attr.path, code, token)
                    stated["nodes"] += 1

            # Emission: a material's surface color, its weight times tint
            # times color times strength; a take that states none holds its
            # rest (weight 1, the entry's tint).
            stated_materials = [m for m in effects.get("materials") or () if isinstance(m, Mapping)]
            entry_names = [str(m.get("material")) for m in stated_materials]
            material_prims = [p for p in stage.Traverse() if p.IsA(UsdShade.Material)]
            material_names = [str(p.GetName()) for p in material_prims]
            for target in sorted({t for (t, ch) in by_target if ch in transport.material_channels}):
                found, status, _tied = NodeNames.resolve(target, material_names)
                surface = None
                if len(found) == 1:
                    source = UsdShade.Material(material_prims[found[0]]).ComputeSurfaceSource()
                    surface = source[0] if source and source[0] else None
                emissive = surface.GetInput("emissiveColor") if surface else None
                if surface is None or (emissive and emissive.HasConnectedSource()):
                    log.warning(
                        "USD delivery: %s's emission plays on no surface whose emissiveColor is a value (%s).",
                        target,
                        status if surface is None else "a map drives it",
                    )
                    continue
                entry = next((stated_materials[index] for index in NodeNames.resolve(target, entry_names)[0]), {})
                color = [float(c) for c in (entry.get("emission_color") or (1.0, 1.0, 1.0))[:3]]
                strength = float(entry.get("emission_strength", 1.0))
                rest_tint = [float(c) for c in (entry.get("tint") or (1.0, 1.0, 1.0))[:3]]
                attr = Sdf.AttributeSpec(
                    Sdf.CreatePrimInLayer(root, surface.GetPath()), "inputs:emissiveColor", Sdf.ValueTypeNames.Color3f
                )
                for clip, (start, _end) in spans.items():
                    own = {ch: by_target.get((target, ch), {}).get(clip) for ch in transport.material_channels}
                    times = sorted({float(k[0]) for keys in own.values() if keys for k in keys} | {0.0})
                    jumps = [at - cls._JUMP / rate for keys in own.values() if keys for at, _v in EffectKeys.jumps(keys)]
                    for at in sorted(set(times) | set(jumps)):
                        weight = held(own["emission"], at)
                        weight = 1.0 if weight is None else weight
                        tint = [
                            rest if (v := held(own[ch], at)) is None else v
                            for ch, rest in zip(transport.tint_channels, rest_tint)
                        ]
                        value = [c * strength * weight * t for c, t in zip(color, tint)]
                        root.SetTimeSample(attr.path, round((start + at) * rate, 6), Gf.Vec3f(*value))
                stated["materials"] += 1
        if unplaced:
            log.warning(
                "USD delivery: %d take(s) the records name have no range in the animation record (%s): "
                "what they cue and animate is the records' alone here.",
                len(unplaced),
                ", ".join(sorted(map(repr, unplaced))),
            )
        return {**stated, "unplaced": len(unplaced)}


class UsdDelivery(HelpMixin, _UsdDeliveryInternal):
    """A USD delivery: written as one ``.usdz`` package (:meth:`package`) and
    its scene records and files read back (:meth:`records`, :meth:`extract`);
    the module docstring draws the package. :meth:`drop_apparatus` takes the rig
    helpers out of a layer before it is packaged."""

    #: Where a file the layer does not place itself rides inside the package.
    TEXTURES, AUDIO = "textures", "audio"

    #: The prim types that draw nothing a render shows and hold no content of
    #: their own: what :meth:`drop_apparatus` may remove, as
    #: ``FbxMedia.INERT_MODEL_CLASSES`` for an FBX.
    INERT_PRIM_TYPES = ("", "Scope", "Xform", "BasisCurves", "NurbsCurves", "SkelRoot", "SkelAnimation")

    @classmethod
    def drop_apparatus(
        cls,
        usd_path: str,
        *,
        section: Mapping[str, str],
        separator: str = "|",
        records: Iterable[Mapping[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Remove the rig apparatus *section* names from the layer at
        *usd_path*, in place: ``FbxMedia.drop_apparatus`` for a USD, by the one
        rule (:meth:`RigMachinery.select`), so an export's USD holds the nodes
        its FBX does.

        A named prim goes with its whole subtree, and is refused, by name,
        where this layer says something needs it: a prim of any type but
        :attr:`INERT_PRIM_TYPES` below it (a mesh, a light), a scene record on
        it or naming it, or a relationship or connection of a prim that stays. A joint
        chain is one prim, its ``Skeleton``: it goes where *section* names
        every joint of it, else it stays whole.

        Parameters:
            usd_path: A layer (no package).
            section: ``{producer path: kind}``: the apparatus, as
                ``RigMachinery.classify`` / ``unambiguous`` returned it, each
                name as the scene spells it.
            separator: The hierarchy separator of *section*'s paths.
            records: What the delivery will state, ``{record key: payload}`` a
                carrier, each name as the scene spells it: a host's layer
                holds no record until :meth:`package` states them, and what
                they name stays as what the layer's own do.

        Returns:
            ``{"models", "kinds", "refused"}``: how many prims were removed,
            ``{kind: count}`` over them, the named prims kept (sorted). Where
            nothing qualifies the layer is not written.

        Raises:
            ValueError: *usd_path* is no layer pxr opens, or one it cannot write in place (a package).
        """
        report: Dict[str, Any] = {"models": 0, "kinds": {}, "refused": []}
        if not section:
            return report
        layer = UsdLayers._editable(usd_path)
        from pxr import Sdf, Usd

        spell = UsdLayers._speller(layer)
        wanted = {spell(str(path).rsplit(separator, 1)[-1]): str(kind) for path, kind in section.items()}
        stage = Usd.Stage.Open(layer)
        prims = {str(prim.GetPath()): prim for prim in stage.TraverseAll()}
        roots: Dict[str, List[Any]] = {}
        for prim in prims.values():
            if prim.GetName() in wanted:
                roots.setdefault(prim.GetName(), []).append(prim)
        # Each named prim's subtree by path, so a prim that only shares a name
        # with one of its children is nothing of it.
        families = {
            name: {str(p.GetPath()) for root in held for p in Usd.PrimRange.AllPrims(root)}
            for name, held in roots.items()
        }
        stated = [UsdLayers.record_property(spec.key) for spec in SceneRecords.all()]
        leaves = [str(path).rsplit(separator, 1)[-1] for path in section]
        joints = {UsdLayers.spelled(each) for leaf in leaves for each in (leaf, leaf.rsplit(":", 1)[-1])}

        def inert(prim: Any) -> bool:
            if prim.GetTypeName() == "Skeleton":  # its joints' paths, '/' between
                chain = prim.GetAttribute("joints").Get() or ()
                return bool(chain) and all(str(joint).rsplit("/", 1)[-1] in joints for joint in chain)
            return prim.GetTypeName() in cls.INERT_PRIM_TYPES

        bound = SceneRecords.bound_names(cls.records(usd_path)).union(
            *(SceneRecords.bound_names(carried, spell) for carried in records)
        )
        protected = {
            path
            for path, prim in prims.items()
            if not inert(prim) or prim.GetName() in bound or any(name and prim.HasAttribute(name) for name in stated)
        }
        doomed, refused = RigMachinery.select(
            wanted, {name: [name, *family] for name, family in families.items()}, protected=protected, separator=separator
        )
        pointed = {path: cls._targets(prim) for path, prim in prims.items()}
        going = {name for name in roots if name in doomed}
        kept = set(refused)
        while True:  # what stays may point at what would go, and then that stays too
            gone = set().union(*(families[name] for name in going))
            needed = {target for path, targets in pointed.items() if path not in gone for target in targets} & gone
            named = {name for name in going if families[name] & needed}
            if not named:
                break
            going -= named
            kept |= named
        report["refused"] = sorted(kept)
        if not gone:
            return report
        kinds = {}
        for path in gone:  # its own kind where the section names it, else its nearest named parent's
            own = Sdf.Path(path)
            while own.name not in wanted:
                own = own.GetParentPath()
            kinds[path] = wanted[own.name]
        report["models"], report["kinds"] = len(gone), RigMachinery.tally(kinds)
        paths = [root.GetPath() for name in going for root in roots[name]]
        prims.clear(), roots.clear()
        del stage
        with Sdf.ChangeBlock():
            for path in paths:
                spec = layer.GetPrimAtPath(path)
                if spec is not None:  # gone already with a named parent
                    del spec.nameParent.nameChildren[spec.name]
        layer.Save()
        return report

    @classmethod
    def package(
        cls,
        layer_path: str,
        output_path: str,
        records: Optional[Mapping[str, str]] = None,
        *,
        search_dirs: Sequence[str] = (),
        walk_root: str = "",
        files: Iterable[Any] = (),
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
        take_window: Optional[Tuple[float, float]] = None,
        highlights: Optional[Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]] = None,
        places: Optional[Mapping[str, str]] = None,
        plain: bool = False,
        logger: Any = None,
    ) -> Dict[str, Any]:
        """Package the layer at *layer_path* as the delivery at *output_path*:
        a root layer holding *records* over the layer, every file the layer or
        a record names inside (the module docstring draws it). Written whole
        or not at all; a package already there is replaced.

        A record's files are named by FILE NAME and resolved as an FBX
        delivery resolves them (``FbxMedia.embed_dependencies``): a file the
        package already holds under that name, else a pack the write made or
        the first of *search_dirs* holding it, then the layer's own folder and
        its ``textures``, then the one file of that name under *walk_root*.
        The ``audio`` record's ``media`` is then stated from the sounds that
        went in, as the FBX's is.

        Parameters:
            layer_path: The layer the host's exporter wrote (``.usd``,
                ``.usda`` or ``.usdc``), with the files it names. Read only.
            output_path: The ``.usdz`` to write (``.usdz`` appended if missing).
            records: ``{record key: JSON text}``, each as a reader of the
                scene's FBX applies it: what that file holds as the user
                properties of ``data_export``, each node and material then
                named as the layer spells its prim. ``None`` or empty writes
                no such prim.
            search_dirs: Folders to resolve a record's file names against, in
                priority order.
            walk_root: The folder a name those miss is searched for under,
                recursively; ``""`` for none.
            files: Further files to carry: a path (under its own file name) or
                a ``(name, path)`` pair.
            track_files: The host's resolver of the ``audio`` record's sounds
                (track ids in, ``(track id + extension, path)`` out, a track
                with no file left out); ``None`` carries no sound.
            take_window: The ``(first, last)`` frames the records of a file
                with no shots count from and to (the hosts'
                ``FbxUtils._take_window``): the stage's own range then, which
                a host that samples only the frames that move states
                narrower. Unused where a shot has a range, and where nothing
                is timed.
            highlights: What draws the run's lights into the bake's probe,
                as an FBX's finishing pass does: handed the ``lightmaps``
                record as the package states it, it returns the record and the
                files drawn (``MeshConvert.usd_highlight_probes``), or
                ``None``. Without one the probe rides as captured.
            places: Which object of the scene each prim is, as the exporter that
                wrote the layer knows it (the hosts' ``UsdUtils.export``): ``{prim
                path: where the object stands}`` (``RecordSpec.place``), a joint by
                its ``Skeleton``'s path and its own. What the records' entries are
                found by; an entry of an object it lacks has no id.
            plain: Leave the records out: what *records* state on the stage's
                timeline is there, the node is not, nor a file only a record
                names, and the note says so (``HandoffRecord.plain``).
            logger: Where the outcome goes; this module's logger otherwise.

        The records that count from a take's start are stated on the stage's
        one timeline too, in the root layer, each take at the range the
        ``animation`` record states for it (a file with no shots: the layer's
        own range): each ``audio`` cue a ``SpatialAudio`` prim, and the
        ``render_effects`` curves as time samples on each node's
        ``visibility`` and each material's surface ``inputs:emissiveColor``
        (:meth:`_author_timed`).

        Returns:
            ``{"path", "records", "named", "packaged", "missing",
            "unresolved", "timed"}``: the package written, the record keys on
            its node, the file names the records give, each path inside the
            package in order, the named files and sounds found nowhere, the
            paths the layer names that are no file on disk, and what the
            timeline states (``{"cues", "nodes", "materials", "unplaced"}``).

        Raises:
            ValueError: *layer_path* is no layer pxr opens, or composes another
                layer file; or a file is of a type a ``.usdz`` does not take.
            FileNotFoundError: A file of *files* is missing.
        """
        UsdLayers.resolve()
        from pxr import Sdf, UsdUtils

        log = logger or logging.getLogger(__name__)
        layer_path = os.path.abspath(str(layer_path))
        output_path = os.path.abspath(str(output_path))
        if not output_path.lower().endswith(".usdz"):
            output_path += ".usdz"
        stem = os.path.splitext(os.path.basename(output_path))[0]
        folder = os.path.dirname(layer_path)
        records = {key: text for key, text in (records or {}).items() if text and key != RecordIds.KEY}
        unnamed = [key for key in records if not UsdLayers.record_property(key)]
        if unnamed:
            for key in unnamed:
                del records[key]
            log.warning(
                "USD delivery: %d value(s) of %s are left out, their names being no USD property name: %s.",
                len(unnamed),
                SceneStoreBase.name(Scope.DELIVERABLE),
                ", ".join(map(repr, unnamed)),
            )
        host = UsdLayers._layer(layer_path)

        entries: Dict[str, str] = {}
        placed, unresolved = cls._place_files(host, folder, entries)
        cls._split_faces(placed, cls._concave_faces(placed))
        cls._drop_stamps(placed)

        # The files only a record names, and the sounds its cues play.
        payloads = cls._payloads(records)
        records = cls._respelled(host, records, payloads)
        drawn: Dict[str, bytes] = {}
        lightmaps = SceneRecords.LIGHTMAPS.key
        if highlights is not None and not plain and isinstance(payloads.get(lightmaps), dict):
            at: Dict[str, List[str]] = {}
            for prim, place in (places or {}).items():
                at.setdefault(place, []).append(RecordSpec.place([prim]))
            for entry in payloads[lightmaps].get("objects") or ():
                if isinstance(entry, dict):  # its prims too, which the drawn geometry knows alone
                    stands = entry.get("name" + RecordSpec.PATH) or []
                    entry["name" + RecordSpec.PATH] = [*stands, *(prim for place in stands for prim in at.get(place, ()))]
            lit = highlights(payloads[lightmaps])
            if lit:
                drawn = dict(lit["files"])
                payloads[lightmaps], records[lightmaps] = lit["record"], json.dumps(lit["record"])
        named = [] if plain else SceneRecords.named_files(payloads)
        inside = {os.path.basename(arc).lower() for arc in entries} | {name.lower() for name in drawn}
        walk_root = walk_root if walk_root and os.path.isdir(walk_root) else ""
        dirs = [d for d in search_dirs if d] + [folder, os.path.join(folder, cls.TEXTURES)]
        located, missing, twins = MaterialFamilies.locate(
            [name for name in named if name.lower() not in inside], dirs, walk_root
        )
        carried = list(located.items())
        audio = payloads.get(SceneRecords.AUDIO.key)
        if isinstance(audio, Mapping):
            audio, refusal = SceneRecords.accepted(SceneRecords.AUDIO, audio, shape=False)
            if refusal:
                log.warning("USD delivery: %s", refusal)
        if isinstance(audio, Mapping) and track_files is not None:
            found, silent = AudioUtils.sound_files(AudioUtils.cue_sounds(audio.get("cues")), track_files)
            carried += found
            missing += silent
        carried += [cls._named(item) for item in files]
        for name, source in carried:
            if name.lower() not in inside:
                inside.add(name.lower())
                entries[cls._arcname(name, entries)] = source
        if isinstance(audio, Mapping):
            sounds = {}
            for arc, source in entries.items():
                if os.path.splitext(arc)[1].lower() in AudioUtils.SOURCE_EXTENSIONS:
                    with open(source, "rb") as fh:
                        sounds[os.path.basename(arc)] = fh.read()
            stated = AudioUtils.with_media(audio, sounds)
            if stated != audio:
                records[SceneRecords.AUDIO.key] = json.dumps(stated)
        stated, prims, ids = cls._point(placed, payloads, places or {})
        stated.say(log, output_path)
        stamp = stated.stamp
        pointed = {**payloads, **stated.records}
        records.update((key, json.dumps(payload)) for key, payload in stated.records.items())
        # Last, from what the package then holds: the scene's carrier holds the
        # FBX's note, and the package's states the package -- its records by
        # size, its source and what was left out kept, with each value the
        # prim cannot name -- at the head of its root layer, the one note it
        # holds.
        stated = payloads.get(HandoffRecord.KEY)
        records.pop(HandoffRecord.KEY, None)
        note = None
        if isinstance(stated, Mapping):
            extras = stated.get("extras")
            note = HandoffRecord.block(
                "usd",
                records,
                extras.get("source") if isinstance(extras, Mapping) else None,
                [
                    *(stated.get("left_out") or ()),
                    *(f"{key}: {cls.UNNAMED}" for key in unnamed),
                ],
            )

            if plain:
                note = HandoffRecord.plain("usd", note, records)
        if plain:
            records = {}

        root_arc = f"{stem}.usda"
        layer_arc = os.path.basename(layer_path)
        if layer_arc.casefold() == root_arc.casefold():
            layer_arc = f"{stem}_layer{os.path.splitext(layer_arc)[1]}"
        UsdzPackager.check_types(entries)  # refused before anything is staged
        with TempArtifacts("ptk_usd_delivery", policy="scoped") as store:
            scratch = store.dir_path()
            for name, data in drawn.items():  # EXRs, a type a package takes
                source = os.path.join(scratch, name)
                with open(source, "wb") as fh:
                    fh.write(data)
                entries[cls._arcname(name, entries)] = source
            root_path = os.path.join(scratch, root_arc)
            root = Sdf.Layer.CreateNew(root_path)
            # The stage's own facts, which USD reads from the root layer alone.
            UsdUtils.CopyLayerMetadata(host, root, True)
            if note is not None:
                root.customLayerData = dict(
                    root.customLayerData, **{HandoffRecord.KEY: json.dumps(note)}
                )
            cls._cover_takes(root, payloads, take_window)
            timed = cls._author_timed(root, host, pointed, entries, log, prims)
            for (path, name), text in () if plain else ids.items():
                attr = Sdf.AttributeSpec(Sdf.CreatePrimInLayer(root, path), name, Sdf.ValueTypeNames.String)
                attr.custom, attr.default = True, text
            root.subLayerPaths.append("./" + layer_arc)
            carrier = cls._carrier_path(host)
            if records and carrier.count("/") > 1:  # its parent, an over of the host's prim
                Sdf.CreatePrimInLayer(root, Sdf.Path(carrier).GetParentPath())
            root.Save()
            if records:
                stamped = {**records, RecordIds.KEY: stamp} if stamp else records
                UsdLayers.author_records(root_path, carrier, stamped)
            cls._own_opacity(placed, entries, scratch)
            # Written anew, not copied: a binary layer saved in place keeps
            # every value the passes over it replaced.
            layer_source = os.path.join(scratch, "layer" + os.path.splitext(layer_path)[1])
            placed.Export(layer_source)
            packed = [(root_path, root_arc), (layer_source, layer_arc)]
            packed += [(source, arc) for arc, source in entries.items()]
            UsdzPackager.package(packed, output_path, default_layer=root_arc)
            del root  # the scratch folder goes with its layer released

        report = {
            "path": output_path,
            "records": list(records),
            "named": named,
            "packaged": [arc for _source, arc in packed],
            "missing": missing,
            "unresolved": unresolved,
            "timed": timed,
        }
        log.info(
            "USD delivery: %s, %d record(s) on %s, %d file(s) inside.",
            output_path,
            len(records),
            carrier if records else "no node",
            len(entries),
        )
        if missing:
            where = f"{walk_root} or any of its subfolders" if walk_root else f"the {len(dirs)} folder(s) searched"
            log.warning(
                "USD delivery: not found in %s, so the package ships without: %s.",
                where,
                ", ".join(
                    f"{n} ({twins[n]} same-named files, none guessed)" if n in twins else n for n in missing
                ),
            )
        if unresolved:
            log.warning(
                "USD delivery: the layer names %d path(s) that are no file on disk, left as written: %s.",
                len(unresolved),
                ", ".join(unresolved),
            )
        return report

    #: Why a value of the carrier is not in the package, as its note's
    #: ``left_out`` says it: its name can name no USD property.
    UNNAMED = "its name can name no USD property"

    @classmethod
    def note(cls, usd_path: str) -> Optional[Dict[str, Any]]:
        """The note the stage at *usd_path* holds (``HandoffRecord``): its
        root layer's ``customLayerData`` entry of the note's name, JSON text,
        else -- a package written before the note moved to the head -- the
        scene's carrier's record of that name (:meth:`records`). ``None``
        where it holds neither.

        Raises:
            ValueError: *usd_path* is no stage pxr opens.
        """
        found = UsdLayers.document(usd_path, HandoffRecord.KEY)
        if isinstance(found, dict):
            return found
        held = cls.records(usd_path, keys=[HandoffRecord.KEY]).get(HandoffRecord.KEY)
        return held if isinstance(held, dict) else None

    @staticmethod
    def _cover_takes(
        root: Any, payloads: Mapping[str, Any], take_window: Optional[Tuple[float, float]] = None
    ) -> None:
        """State *root*'s time range over every shot's range the ``animation``
        record states (seconds: ``AnimationShot.start``), as an FBX's takes
        span their declared frames: a host samples only the frames that move,
        and an importer sets its timeline from this range. With no shot it is
        *take_window*, the frames the records of the file's one take count
        from, where the layer moves or a record is timed: a reader finds the
        take's start at the stage's."""
        animation = payloads.get(SceneRecords.SHOTS.key)
        animation = animation if isinstance(animation, Mapping) else {}

        def seconds(value: Any) -> bool:
            return isinstance(value, (int, float)) and not isinstance(value, bool)

        spans = [
            (shot["start"], shot["end"])
            for shot in animation.get("shots") or []
            if isinstance(shot, Mapping) and seconds(shot.get("start")) and seconds(shot.get("end"))
        ]
        rate = root.timeCodesPerSecond
        if not spans:
            timed = root.HasStartTimeCode() or any(
                (payloads.get(spec.key) or {}).get(field)
                for spec, field in ((SceneRecords.AUDIO, "cues"), (SceneRecords.VISIBILITY, "curves"))
                if isinstance(payloads.get(spec.key), Mapping)
            )
            if take_window and timed:
                frame = rate / (root.framesPerSecond or rate)
                root.startTimeCode, root.endTimeCode = (round(float(f) * frame, 6) for f in take_window)
            return
        start = round(min(span[0] for span in spans) * rate, 6)
        end = round(max(span[1] for span in spans) * rate, 6)
        if root.HasStartTimeCode():
            start = min(start, root.startTimeCode)
        if root.HasEndTimeCode():
            end = max(end, root.endTimeCode)
        root.startTimeCode, root.endTimeCode = start, end

    @classmethod
    def records(cls, usd_path: str, keys: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Every scene record the stage at *usd_path* carries, as a reader
        applies it: what ``FbxMedia.records`` returns for the same scene's FBX,
        the ``animation`` record adding each shot's range (a USD holds no
        takes: ``AnimationShot.start``).

        Read off the stage's ``data_export`` carriers
        (``SceneStoreBase.is_carrier``): the scene's own, a root prim or a
        child of the default prim (the one root a delivery's prims stand
        under), else the first other in the stage's order, by the one
        precedence (``SceneStoreBase.reader_values``). A value that is not
        JSON text is no record, and a prim that is no carrier is not read.

        Parameters:
            usd_path: A layer or a ``.usdz`` package.
            keys: The records to read; every declared deliverable record
                (``SceneRecords.deliverable()``) when ``None``.

        Returns:
            ``{key: payload}`` for each of *keys* a carrier holds.

        Raises:
            ValueError: *usd_path* is no stage pxr opens.
        """
        UsdLayers.resolve()
        from pxr import Tf, Usd

        if keys is None:
            keys = [spec.key for spec in SceneRecords.deliverable()]
        wanted = {UsdLayers.record_property(key): key for key in keys}
        try:
            stage = Usd.Stage.Open(str(usd_path))
        except Tf.ErrorException:
            stage = None
        if not stage:
            raise ValueError(f"{usd_path} is not a USD stage that can be opened.")
        default = stage.GetDefaultPrim()
        rows = []
        for prim in stage.Traverse():
            if not SceneStoreBase.is_carrier(prim.GetName()):
                continue
            parent = prim.GetParent()
            root_level = parent.IsPseudoRoot() or (bool(default) and parent == default)
            name = prim.GetName() if root_level else f"{parent.GetName()}|{prim.GetName()}"
            for attr in prim.GetAuthoredPropertiesInNamespace(UsdLayers.RECORD_NAMESPACE):
                key = wanted.get(attr.GetName())
                value = attr.Get() if key and hasattr(attr, "Get") else None
                if not isinstance(value, str) or not value.strip():
                    continue
                try:
                    payload = json.loads(value)
                except ValueError:
                    continue
                rows.append((name, root_level, key, payload))
        chosen = SceneStoreBase.reader_values(rows)
        return {key: payload for key, (payload, _own) in chosen.items()}

    @classmethod
    def extract(
        cls, usd_path: str, dst_dir: str, names: Optional[Iterable[str]] = None
    ) -> Dict[str, str]:
        """Write each of *names* the delivery at *usd_path* carries into
        *dst_dir*, byte for byte: ``FbxMedia.extract``'s twin. A package's
        files are its own, wherever inside they ride; a bare layer's are the
        ones beside it (its folder, ``textures`` and ``audio``). Each goes out
        under the spelling asked for, joined as a reader joins a record's name
        (``GlbMedia.fold``: the file name, lower-cased); one the delivery does
        not carry is left out.

        Parameters:
            usd_path: A ``.usdz`` package or a layer.
            dst_dir: An existing folder; same-named files there are replaced.
            names: The file names to write; ``None`` takes the records'
                (``SceneRecords.named_files``).

        Returns:
            ``{file name: path written}``, in *names*' order.

        Raises:
            ValueError: *usd_path* is no stage pxr opens (*names* ``None``),
                or a ``.usdz`` that is no package.
            OSError: A file could not be read or written.
        """
        source = os.path.abspath(str(usd_path))
        if names is None:
            names = SceneRecords.named_files(cls.records(source, [spec.key for spec in SceneRecords.with_files()]))
        wanted = [name for name in dict.fromkeys(map(str, names)) if name and os.path.basename(name) == name]
        written: Dict[str, str] = {}

        def put(name: str, data: bytes) -> None:
            path = os.path.join(dst_dir, name)
            with open(path, "wb") as out:
                out.write(data)
            written[name] = path

        if not wanted:
            return written
        fold = SceneRecords.GLB_MEDIA.fold
        if source.lower().endswith(".usdz"):
            try:
                package = zipfile.ZipFile(source)
            except zipfile.BadZipFile as error:
                raise ValueError(f"{usd_path} is not a .usdz package: {error}") from error
            with package:
                inside: Dict[str, str] = {}
                for arc in package.namelist():
                    inside.setdefault(fold(arc), arc)
                for name in wanted:
                    if fold(name) in inside:
                        put(name, package.read(inside[fold(name)]))
            return written
        folder = os.path.dirname(source)
        beside: Dict[str, str] = {}
        for each in (folder, os.path.join(folder, cls.TEXTURES), os.path.join(folder, cls.AUDIO)):
            for entry in os.scandir(each) if os.path.isdir(each) else ():
                if entry.is_file():
                    beside.setdefault(fold(entry.name), entry.path)
        for name in wanted:
            if fold(name) in beside:
                with open(beside[fold(name)], "rb") as fh:
                    put(name, fh.read())
        return written

    @classmethod
    def report(cls, usd_path: str) -> List[str]:
        """What a reader says of the stage at *usd_path*: its note
        (:meth:`note`) compared by name with the records it holds
        (:meth:`records` of ``HandoffRecord.sought``),
        ``HandoffRecord.report`` -- nothing where it holds every record its
        note names. ``FbxMedia.report``'s twin.

        Raises:
            ValueError: *usd_path* is no stage pxr opens.
        """
        note = cls.note(usd_path)
        return HandoffRecord.report(
            note, cls.records(usd_path, HandoffRecord.sought(note))
        )
