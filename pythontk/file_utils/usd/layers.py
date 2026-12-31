# !/usr/bin/python
# coding=utf-8
"""Work on written USD layers that needs ``pxr``; with ``asset`` and ``materials``, the
part of pythontk that calls it (each public entry point says how to install it).

``pxr`` is whichever USD the running interpreter has: a host application's own,
inside it, or ``usd-core`` on a bare interpreter (the optional ``pythontk[usd]``
extra, never installed into a host: the host's plug-ins are built against its
own USD). Every ``pxr`` import sits in the path that uses it, so
``import pythontk`` loads none of it, and the calls keep to the API that USD
23.11, 25.08 and 26 share, the oldest a host in the ecosystem ships.

Adopted, not built: Pixar's USD itself, the library every host reads and writes
USD with. Weighed against it (2026-12-02): extending the pure-Python writer in
``_usd`` (it would restate a specification, writes text only, and a test of what
a layer composes to needs ``pxr`` anyway); NVIDIA's OpenUSD Exchange SDK (its
wheels bundle a locked USD that must not share an interpreter with a host's or
with ``usd-core``); authoring inside a host (a headless CAD intake would then
need one installed).
"""

import functools
import hashlib
import itertools
import json
import logging
import math
import os
import re
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.str_utils._str_utils import StrUtils

logger = logging.getLogger(__name__)

#: The wheel that ships Pixar's USD as ``pxr`` on a bare interpreter.
USD_CORE_DISTRIBUTION = "usd-core"
USD_CORE_PYPI_URL = f"https://pypi.org/project/{USD_CORE_DISTRIBUTION}/"


class _UsdLayersInternal:
    """The spec-level work :meth:`UsdLayers.expand_lod_variants` does per layer,
    and the package's one prim-name rule (:meth:`_prim_name`)."""

    _LEVEL = re.compile(r"^LOD(\d+)$")

    @staticmethod
    def _prim_name(text: str) -> str:
        """*text* as a USD prim name, a function of *text* alone: itself when it
        is a valid identifier, else its sanitized form and eight hex digits of
        its SHA-1 -- so no two names meet (``Tf.MakeValidIdentifier`` alone turns
        ``91274A118`` and ``81274A118`` into one name), and a name never
        depends on what else is written or in what order. The asset's prims
        and the materials a writer defines are spelled by it; *text* itself is
        each one's ``displayName``."""
        from pxr import Tf

        text = str(text or "")
        if text and Tf.IsValidIdentifier(text):
            return text
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
        return f"{Tf.MakeValidIdentifier(text or '_')}_{digest}"

    @staticmethod
    def _layer(usd_path: str) -> Any:
        """The layer at *usd_path* as it is on disk: one this session already
        holds is read again first, since another writer may have replaced it.

        Raises:
            ValueError: It is no layer pxr opens.
        """
        UsdLayers.resolve()
        from pxr import Sdf, Tf

        try:
            layer = Sdf.Layer.Find(str(usd_path))
            if layer is not None:
                layer.Reload(True)  # forced: an unforced reload trusts the file's time stamp
            else:
                layer = Sdf.Layer.FindOrOpen(str(usd_path))
        except Tf.ErrorException:
            layer = None
        if layer is None:
            raise ValueError(f"{usd_path} is not a USD layer that can be opened.")
        return layer

    @staticmethod
    def _writable(layer: Any, usd_path: str) -> Any:
        """*layer*, the one at *usd_path*, for a pass that edits it in place.

        Raises:
            ValueError: pxr saves into it never: a package (``.usdz``), a layer inside one, a file it may not write.
        """
        if layer.GetFileFormat().IsPackage() or not layer.permissionToSave:
            raise ValueError(
                f"{usd_path} is a USD layer that cannot be written in place (a package's layer is edited before it is packaged)."
            )
        return layer

    @classmethod
    def _editable(cls, usd_path: str) -> Any:
        """:meth:`_layer`, for a pass that edits it in place (:meth:`_writable`)."""
        return cls._writable(cls._layer(usd_path), usd_path)

    @staticmethod
    def _over(source: Any, usd_path: str, dst: str) -> Any:
        """A new layer at *dst* that reads as the stage *source* at *usd_path*, for what is to be stated over it: the
        file is its sublayer, and it bears what USD reads from a root layer alone (the unit, the up axis, the time)."""
        from pxr import Sdf
        from pxr import UsdUtils as PxrUsdUtils

        layer = Sdf.Layer.CreateNew(str(dst))
        PxrUsdUtils.CopyLayerMetadata(source.GetRootLayer(), layer, skipSublayers=True)
        layer.subLayerPaths.append(os.path.abspath(str(usd_path)).replace("\\", "/"))
        return layer

    @staticmethod
    def _repoint(layer: Any, moved: Mapping[Any, Any]) -> None:
        """Point every relationship and connection of *layer* at a prim of *moved*
        (``{old path: new path}``), or under one, at where it is now."""
        from pxr import Sdf

        def now(path):
            for old in path.GetPrimPath().GetPrefixes():
                if old in moved:
                    return path.ReplacePrefix(old, moved[old])
            return path

        found: List[Any] = []
        layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: found.append(p) if p.IsPropertyPath() else None)
        with Sdf.ChangeBlock():
            for path in found:
                spec = layer.GetPropertyAtPath(path)
                if isinstance(spec, Sdf.RelationshipSpec):
                    spec.targetPathList.ModifyItemEdits(now)
                elif isinstance(spec, Sdf.AttributeSpec):
                    spec.connectionPathList.ModifyItemEdits(now)

    @staticmethod
    def _key(path: str) -> str:
        """*path* as one spelling per file, to match a layer's to a resolved asset path."""
        return os.path.normcase(os.path.normpath(os.path.abspath(path)))

    @classmethod
    def _levels_of(cls, spec) -> Optional[List[Tuple[int, Any]]]:
        """``[(n, variant spec)]`` of *spec*'s ``LOD`` set, LOD0 first, or None
        when it states none, or one whose variants are not all ``LOD<n>`` within
        :attr:`LodChain.MAX_LEVELS`."""
        set_name = LodChain.USD_VARIANT_SET
        if spec is None or set_name not in spec.variantSets:
            return None
        variants = spec.variantSets[set_name].variants
        indices = {name: cls._LEVEL.match(name) for name in variants.keys()}
        if not indices or not all(indices.values()):
            return None
        levels = sorted((int(m.group(1)), variants[name]) for name, m in indices.items())
        return levels if levels[-1][0] < LodChain.MAX_LEVELS else None

    @classmethod
    def _lod_sets(cls, layer) -> List[Any]:
        """The prim paths of *layer* whose spec states a ``LOD`` level set."""
        from pxr import Sdf

        found: List[Any] = []
        layer.Traverse(
            Sdf.Path.absoluteRootPath,
            lambda path: found.append(path)
            if path.IsPrimPath()
            and not path.ContainsPrimVariantSelection()
            and cls._levels_of(layer.GetPrimAtPath(path))
            else None,
        )
        return found

    @classmethod
    def _expand_lod_sets(cls, layer) -> int:
        """Expand every ``LOD`` level set *layer* states into plain children,
        in place, a group nested in another's level too; return how many."""
        expanded, found = 0, cls._lod_sets(layer)
        while found:  # an inner group sits inside its outer one's variant until that is expanded
            cls._expand_found(layer, found)
            expanded += len(found)
            found = cls._lod_sets(layer)
        return expanded

    @classmethod
    def _expand_found(cls, layer, found: List[Any]) -> None:
        """Expand the ``LOD`` level sets at the prim paths *found* of *layer*."""
        from pxr import Sdf

        set_name = LodChain.USD_VARIANT_SET
        for path in found:
            spec = layer.GetPrimAtPath(path)
            taken = set(spec.nameChildren.keys())
            for index, variant in cls._levels_of(spec):
                children = list(variant.primSpec.nameChildren.values())
                for child in children:
                    if len(children) == 1:
                        target = LodChain.level_name(path.name, index)
                    else:
                        target = child.name if child.name not in taken else f"{child.name}_LOD{index}"
                    if target in taken:
                        continue  # a direct child of that name stays as authored
                    taken.add(target)
                    Sdf.CopySpec(layer, child.path, layer, path.AppendChild(target))
            del spec.variantSets[set_name]
            if set_name in spec.variantSelections:
                del spec.variantSelections[set_name]
            names = spec.variantSetNameList
            for items in (names.explicitItems, names.prependedItems, names.appendedItems):
                if set_name in items:
                    items.remove(set_name)

    @staticmethod
    def _copy_name(real_path: str) -> str:
        """A file name for a copy of the layer at *real_path*: its own name,
        its format kept, but a package (``.usdz``) or a layer inside one
        (``pkg.usdz[inner.usdc]``) written as a crate file."""
        inner = real_path.rsplit("[", 1)[-1].rstrip("]")
        stem, ext = os.path.splitext(os.path.basename(inner))
        if "[" in real_path or ext.lower() == ".usdz":
            ext = ".usdc"
        return re.sub(r"[^\w.-]", "_", stem) + (ext or ".usda")

    @classmethod
    def _relocated(cls, source, asset: str, copies: Dict[str, str]) -> str:
        """*asset*, as the layer *source* names it, for a copy of *source*: the
        copy of a layer the stage depends on, else the source's file, absolute."""
        if not asset:
            return asset
        resolved = asset if os.path.isabs(asset) else source.ComputeAbsolutePath(asset)
        return copies.get(cls._key(resolved), resolved).replace("\\", "/")


class UsdLayers(HelpMixin, _UsdLayersInternal):
    """Operations on USD layers on disk, over the interpreter's own ``pxr``.

    LOD groups as variant sets (:meth:`author_lod_variants`, and back with
    :meth:`expand_lod_variants`), the skinning method a layer states
    (:meth:`skinning_methods`), a writer's needless time samples
    (:meth:`collapse_static_xforms`, :meth:`pin_primvar_indices`), records
    written on a prim (:meth:`author_records`) and a stage read with files
    from elsewhere (:meth:`redirected`); :meth:`available` says whether
    ``pxr`` imports.
    """

    #: The namespace USD exporters write a node's own custom values in: where a
    #: record rides a prim, as ``userProperties:<key>``.
    RECORD_NAMESPACE = "userProperties"

    #: The wheel USD comes in on a bare interpreter, and the package it
    #: imports as. A host application's own ``pxr`` serves inside it.
    DISTRIBUTION = USD_CORE_DISTRIBUTION
    MODULE = "pxr"

    # ------------------------------------------------------------ gating
    @classmethod
    def resolve(cls, required: bool = True):
        """Return the ``pxr`` package, or explain how to install it.

        Parameters:
            required: When True (default) a missing package raises RuntimeError
                with install instructions; when False, returns None instead.
        """
        try:
            import pxr
            from pxr import Sdf  # noqa: F401 -- the package without its libraries is no USD
        except ImportError:
            if required:
                raise RuntimeError(cls._install_note())
            return None
        return pxr

    @classmethod
    def available(cls) -> bool:
        """True when ``pxr`` imports."""
        return cls.resolve(required=False) is not None

    @classmethod
    def requirement(cls) -> str:
        """The pip requirement that installs USD on a bare interpreter: what a
        front end offering the install hands its installer (it imports as
        :attr:`MODULE`). Never for a host application's own interpreter, which
        has its own ``pxr``.

        Returns:
            The row pythontk's ``usd`` extra declares, read from the installed
            package's own metadata so the range is stated once; the wheel's
            bare name (:attr:`DISTRIBUTION`) from a checkout with no metadata.
        """
        from pythontk.core_utils.package_requirement import PackageRequirement

        declared = PackageRequirement.declared_by("pythontk", cls.DISTRIBUTION, extra="usd")
        return str(declared) if declared else cls.DISTRIBUTION

    @staticmethod
    def _install_note() -> str:
        """Actionable message for a missing ``pxr``, aimed at the current interpreter."""
        import sys

        return (
            "USD (the 'pxr' package) is not importable in this interpreter.\n"
            f'Install it with:  "{sys.executable}" -m pip install pythontk[usd]\n'
            "(Pixar's usd-core wheel, TOST-1.0 licensed: "
            f"{USD_CORE_PYPI_URL}). Inside a host application use the host's own "
            "USD instead: never install usd-core there."
        )

    # ------------------------------------------------------------ prim names
    @staticmethod
    @functools.lru_cache(maxsize=65536)  # asked again for each node above each node
    def spelled(name: str) -> str:
        """*name* as a host's exporter spells its prim: every character but an ASCII letter, a digit and ``_`` is
        written ``_``, and a leading digit gets one before it
        (``Tf.MakeValidIdentifier`` would replace it)."""
        name = re.sub(r"[^A-Za-z0-9_]", "_", name) or "_"
        return f"_{name}" if name[0].isdigit() else name

    @classmethod
    def told_apart(cls, names: Iterable[str]) -> Dict[str, str]:
        """``{name: its step of a path}`` of each of the siblings called *names* that is spelled as another
        of them is (:meth:`spelled`): numbered, but for the one of those called so, else the first by name.

        Example:
            >>> UsdLayers.told_apart(["one:hand", "one_hand", "one_foot"])
            {'one:hand': 'one_hand_1'}
        """
        alike: Dict[str, set] = {}
        for name in names:
            alike.setdefault(cls.spelled(name), set()).add(name)
        out: Dict[str, str] = {}
        for step, called in alike.items():
            if len(called) > 1:
                free = (f"{step}_{count}" for count in itertools.count(1) if f"{step}_{count}" not in alike)
                out.update(zip(sorted(called, key=lambda name: (name != step, name))[1:], free))
        return out

    @classmethod
    def _speller(cls, layer: Any) -> Callable[[str], str]:
        """``spell(name)``: a scene's node or material name as *layer*'s prim
        of it is named, with its namespace or stripped of it; the name itself
        where the layer holds it in no spelling."""
        held: set = set()
        layer.Traverse("/", lambda path: held.add(path.name) if path.IsPrimPath() else None)

        def spell(name: str) -> str:
            for each in (name, name.rsplit(":", 1)[-1]):
                for spelled in (each, re.sub(r"\W", "_", each), cls.spelled(each)):  # a newer USD's holds Unicode
                    if spelled in held:
                        return spelled
            return name

        return spell

    # ------------------------------------------------------------ the layer's own data
    @classmethod
    def document(cls, usd_path: str, key: str) -> Optional[Any]:
        """The JSON document the layer at *usd_path* (a package: its root layer) states under *key* of its
        ``customLayerData`` (:meth:`set_document`), parsed; ``None`` where it states none. The file is read: a copy of
        it this session holds is left alone, edits it has not saved with it.

        Raises:
            ValueError: *usd_path* is no layer pxr opens.
        """
        cls.resolve()
        from pxr import Sdf, Tf

        try:
            layer = Sdf.Layer.OpenAsAnonymous(str(usd_path), True)  # its metadata alone
        except Tf.ErrorException:
            layer = None
        if layer is None:
            raise ValueError(f"{usd_path} is not a USD layer that can be opened.")
        text = layer.customLayerData.get(key)
        if not isinstance(text, str):
            return None
        try:
            return json.loads(text)
        except ValueError:
            return None

    @classmethod
    def set_document(cls, usd_path: str, key: str, data: Any) -> None:
        """Write *data* as JSON text under *key* of the ``customLayerData`` of the layer at *usd_path*: what USD keeps
        a tool's own data in, which an importer reads past.

        Raises:
            TypeError: *data* is no JSON value; nothing was written.
            ValueError: *usd_path* is no layer pxr opens, or one it cannot write (a package).
        """
        text = json.dumps(data)
        layer = cls._editable(usd_path)
        from pxr import Tf

        layer.customLayerData = dict(layer.customLayerData, **{key: text})
        try:
            layer.Save()
        except Tf.ErrorException as error:
            layer.Reload(True)  # the layer this session holds is what is on disk
            raise ValueError(f"{usd_path} could not be written: {error}") from error

    # ------------------------------------------------------------ the stage's unit
    @classmethod
    def state_unit(cls, usd_path: str, meters: float) -> bool:
        """State *meters* as the ``metersPerUnit`` of the layer at *usd_path*, in place, for a writer that states the
        unit it was asked for and not the one its values are in; return whether it stated another. Taken to 7 digits: a
        unit a host keeps as a 32-bit float is 0.01 in truth where it reads 0.0099999998."""
        layer = cls._editable(usd_path)
        from pxr import Usd, UsdGeom

        meters = float(f"{meters:.7g}")
        stage = Usd.Stage.Open(layer, Usd.Stage.LoadNone)
        if stage.HasAuthoredMetadata(UsdGeom.Tokens.metersPerUnit) and UsdGeom.GetStageMetersPerUnit(stage) == meters:
            return False
        UsdGeom.SetStageMetersPerUnit(stage, meters)
        layer.Save()
        return True

    @classmethod
    def restate_property(cls, usd_path: str, name: str, restate: Callable[[Any], Any]) -> int:
        """Give the user property *name* of each prim of the layer at *usd_path* the value *restate* answers for the
        one it holds, in place; ``None`` leaves it. Returns how many changed. What a host's writer put there and a
        file should not hold (a folder of the machine it was written on) is so taken out of the file alone."""
        layer = cls._editable(usd_path)
        from pxr import Sdf

        name = f"{cls.RECORD_NAMESPACE}:{name}"
        held: List[Any] = []
        layer.Traverse(Sdf.Path.absoluteRootPath, lambda path: held.append(path) if path.name == name else None)
        changed = 0
        for path in held:
            attr = layer.GetAttributeAtPath(path)
            value = restate(attr.default) if attr is not None else None
            if value is not None:
                attr.default = value
                changed += 1
        if changed:
            layer.Save()
        return changed

    @classmethod
    def drop_user_properties(cls, usd_path: str, prim_paths: Iterable[str], keep: Sequence[str] = ()) -> int:
        """Take the user properties off each prim of *prim_paths* in the layer at *usd_path*, in place; a path that
        names no prim is passed over. Returns how many went. For a node whose children ship and whose own data should
        not leave its scene.

        Parameters:
            keep: What the names of those that stay start with: what a writer says of the prim itself.
        """
        layer = cls._editable(usd_path)
        dropped = 0
        for path in prim_paths:
            prim = layer.GetPrimAtPath(path)
            for prop in list(prim.properties) if prim is not None else ():
                space, _, name = prop.name.partition(":")
                if space == cls.RECORD_NAMESPACE and not name.startswith(tuple(keep)):
                    prim.RemoveProperty(prop)
                    dropped += 1
        if dropped:
            layer.Save()
        return dropped

    # ------------------------------------------------------------ UV sets
    #: The names a mesh's first UV set goes by: USD's own, then those applications give theirs.
    FIRST_UV_SETS = ("st", "st0", "map1", "UVMap")

    @classmethod
    def uv_set_order(cls, names: Iterable[str]) -> List[str]:
        """The UV primvars *names*, the first set first. USD keeps a mesh's primvars in no order, so it is told by
        name: the one a first set goes by (:attr:`FIRST_UV_SETS`), then the rest by name, a number in one counted
        (``st2`` before ``st10``)."""

        def place(name: str):
            first = cls.FIRST_UV_SETS.index(name) if name in cls.FIRST_UV_SETS else len(cls.FIRST_UV_SETS)
            return first, StrUtils.natural_sort_key(name)

        return sorted(names, key=place)

    @classmethod
    def number_uv_sets(cls, usd_path: str, orders: Iterable[Sequence[str]] = ()) -> int:
        """Name each mesh's UV sets in the layer at *usd_path* by their place, in place: ``st``, ``st1``, ``st2``, the
        names USD's readers know them by (USD fixes ``st`` alone; a reader that counts its sets reads these, and none
        of a second one named for its use). A material's UV reader (a ``varname``) follows the set it names, the name
        most meshes gave it. A mesh that holds another primvar under one of those names keeps its own.

        Parameters:
            usd_path: The layer (not a package).
            orders: Each order of UV sets the writer knows, the first set first, as the layer names them: a mesh
                holding just those sets takes it. One none of them fits is put in :meth:`uv_set_order`.

        Returns:
            How many meshes had a set named.
        """
        layer = cls._editable(usd_path)
        from pxr import Sdf

        known = {frozenset(order): list(order) for order in reversed([list(o) for o in orders])}  # the first wins
        meshes: List[Any] = []
        readers: Dict[Any, None] = {}

        def visit(path) -> None:
            if path.IsPrimPath() or path.IsPrimVariantSelectionPath():
                spec = layer.GetPrimAtPath(path)
                if spec is not None and spec.typeName == "Mesh":
                    meshes.append(path)
            elif path.IsPropertyPath() and path.name == "inputs:varname":
                held = layer.GetAttributeAtPath(path)
                while held is not None and held.default is None and held.connectionPathList.GetAddedOrExplicitItems():
                    path = held.connectionPathList.GetAddedOrExplicitItems()[0]  # a name its material holds for its readers
                    held = layer.GetAttributeAtPath(path)
                readers[path] = None

        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        named: Dict[str, Counter] = {}
        changed = 0
        with Sdf.ChangeBlock():
            for path in meshes:
                spec = layer.GetPrimAtPath(path)
                sets = [
                    name[len("primvars:") :]
                    for name, attr in spec.attributes.items()
                    if name.startswith("primvars:") and name.count(":") == 1 and attr.typeName.role == "TextureCoordinate"
                ]
                order = known.get(frozenset(sets)) or cls.uv_set_order(sets)
                numbers = {name: f"st{place or ''}" for place, name in enumerate(order)}
                taken = [n for n in numbers.values() if n not in sets and f"primvars:{n}" in spec.attributes]
                if taken:
                    logger.warning(f"{path}'s UV sets keep their names: {', '.join(taken)} is another primvar's there.")
                    continue
                for name, number in numbers.items():
                    named.setdefault(name, Counter())[number] += 1
                wanted = {name: number for name, number in numbers.items() if name != number}
                if not wanted:
                    continue
                changed += 1
                # By way of names of their own: two sets may trade theirs.
                steps = [(name, f"uv_set_{number}") for name, number in wanted.items()]
                for old, new in steps + [(held, number) for (_, held), number in zip(steps, wanted.values())]:
                    for suffix in ("", ":indices"):
                        attr = spec.attributes.get(f"primvars:{old}{suffix}")
                        if attr is not None:
                            attr.name = f"primvars:{new}{suffix}"
            for path in readers:
                attr = layer.GetAttributeAtPath(path)
                counted = named.get(str(attr.default)) if attr is not None else None
                if counted and counted.most_common(1)[0][0] != str(attr.default):
                    attr.default = counted.most_common(1)[0][0]
        if layer.dirty:
            layer.Save()
        return changed

    # ------------------------------------------------------------ LOD variant sets
    @staticmethod
    def author_lod_variants(usd_path: str, plan: List[Dict[str, Any]]) -> List[str]:
        """State each LOD group of *plan* as a variant set ``LOD`` in the layer
        at *usd_path*, in place: variants ``LOD0..n`` (the convention engines'
        USD importers read), each holding its one level, LOD0 selected -- what
        a reader without LOD support composes. *plan* is
        :meth:`LodChain.variant_plan <pythontk.LodChain.variant_plan>`.

        A group is found by name among the layer's prims, its levels among its
        children (each writer re-roots or sanitizes its paths its own way); a
        group found nowhere is left out of the return, for the caller to say. A
        layer this session already holds is read again from disk first (the
        writer just replaced it), and a group whose levels the layer cannot
        move is left as written.

        Returns:
            The groups stated, by prim path.

        Raises:
            ValueError: A layer it cannot write in place (a package).
        """
        UsdLayers.resolve()
        from pxr import Sdf

        try:
            layer = UsdLayers._layer(usd_path)
        except ValueError:
            return []
        UsdLayers._writable(layer, usd_path)
        prims: List[Any] = []
        layer.Traverse(
            Sdf.Path.absoluteRootPath,
            lambda path: prims.append(path)
            if path.IsPrimPath() and not path.ContainsPrimVariantSelection()
            else None,
        )

        def children(p):
            spec = layer.GetPrimAtPath(p)
            return set(spec.nameChildren.keys()) if spec is not None else set()

        # Every group found before any is edited, then the deepest first: an
        # outer group's edit moves the inner one's prims into its variant, so
        # read after it they were gone (2026-11-10 review: nested groups raised).
        found = []
        for entry in plan:
            levels = list(entry["levels"])
            path = next(
                (p for p in prims if p.name == entry["group"] and set(levels) <= children(p)),
                None,
            )
            if path is not None:
                prims.remove(path)  # another group may have its name
                found.append((path, entry, levels))
        found.sort(key=lambda item: -item[0].pathElementCount)
        stated = []
        for path, entry, levels in found:
            spec = layer.GetPrimAtPath(path)
            if spec is None or LodChain.USD_VARIANT_SET in spec.variantSets:
                continue
            edit = Sdf.BatchNamespaceEdit()
            for level in levels:
                edit.Add(path.AppendChild(level), Sdf.Path.emptyPath)
            if not layer.CanApply(edit):
                continue
            variant_set = Sdf.VariantSetSpec(spec, LodChain.USD_VARIANT_SET)
            for variant, level in zip(entry["variants"], levels):
                Sdf.VariantSpec(variant_set, variant)
                Sdf.CopySpec(
                    layer,
                    path.AppendChild(level),
                    layer,
                    path.AppendVariantSelection(LodChain.USD_VARIANT_SET, variant).AppendChild(level),
                )
            spec.variantSetNameList.Prepend(LodChain.USD_VARIANT_SET)
            layer.Apply(edit)
            spec.variantSelections[LodChain.USD_VARIANT_SET] = entry["variants"][0]
            stated.append(str(path))
        if stated:
            layer.Save()
        return stated

    @classmethod
    def expand_lod_variants(cls, usd_path: str, dst: Optional[str] = None) -> Optional[str]:
        """A copy of the stage at *usd_path* with every ``LOD`` variant set
        expanded into its levels as plain children, for a host import that
        would otherwise read the selected variant alone.

        Every layer the stage depends on is copied (its sublayers, payloads and
        references, however deep: a layered asset keeps its sets behind its
        interface), each set expanded in the copy of the layer that states it,
        and each copy's asset paths pointed at the other copies, or at the
        source's own files (textures, layers it does not depend on), absolute,
        so the copy reads from anywhere; the rest of the composition --
        instancing included -- is kept.

        A set is expanded only when every variant is named ``LOD<n>`` within
        :attr:`LodChain.MAX_LEVELS` (any other set called ``LOD`` is no level
        set, and stays). A variant holding one prim gives it the level's name,
        ``<group>_LOD<n>``; one holding several keeps their names, each name
        another variant already took getting ``_LOD<n>`` -- so no level
        overwrites another. Read off the layers' own specs. Every layer the stage
        depends on is copied once any of them states a set, so a large stack
        costs its size in IO; a layer inside a package (``.usdz``) is copied out
        as a crate file. A layer this session already holds (the root, or one
        it depends on) is read again from disk first (its file may have been
        rewritten since), unless it holds unsaved edits, which are never
        discarded.

        Parameters:
            usd_path: The stage's root layer.
            dst: The expanded root's path (default a :class:`TempArtifacts`
                file); the other copies are written beside it,
                ``<dst stem>_<n>_<name>``.

        Returns:
            The expanded root's path, or None when no layer states a LOD
            variant set (import the source as it is).
        """
        cls.resolve()
        from pxr import Sdf
        from pxr import UsdUtils as PxrUsdUtils

        held = {layer.identifier for layer in Sdf.Layer.GetLoadedLayers()}  # before this call opens any
        root = Sdf.Layer.FindOrOpen(str(usd_path))
        if root is None:
            return None
        while True:
            layers = [root] + [
                layer
                for layer in PxrUsdUtils.ComputeAllDependencies(str(usd_path))[0]
                if layer.realPath and cls._key(layer.realPath) != cls._key(root.realPath)
            ]
            # A person's unsaved edits are read as held, never discarded.
            stale = [layer for layer in layers if layer.identifier in held and not layer.dirty]
            if not stale:
                break
            for layer in stale:
                layer.Reload(True)  # forced: an unforced reload trusts the file's time stamp
                held.discard(layer.identifier)  # read once; what it names now is walked again
        if not any(cls._lod_sets(layer) for layer in layers):
            return None
        dst = os.path.abspath(dst or TempArtifacts("usd_lods").path(extension=".usda"))  # the copies name each other by it
        stem = os.path.splitext(dst)[0]
        copies = {cls._key(root.realPath): dst}
        for index, layer in enumerate(layers[1:], 1):
            copies[cls._key(layer.realPath)] = f"{stem}_{index}_{cls._copy_name(layer.realPath)}"
        for layer in layers:
            copy = Sdf.Layer.CreateAnonymous(".usda")  # a working copy: no package format may be one
            copy.TransferContent(layer)
            cls._expand_lod_sets(copy)
            PxrUsdUtils.ModifyAssetPaths(
                copy,
                lambda asset, layer=layer: cls._relocated(layer, asset, copies),
            )
            copy.Export(copies[cls._key(layer.realPath)])
        return dst

    @classmethod
    def redirected(
        cls, usd_path: str, redirect: Callable[[str], Optional[str]], dst: Optional[str] = None
    ) -> Optional[str]:
        """A layer that reads as the stage at *usd_path* (a package too) with each file it names (a texture) read
        from where *redirect* sends it, for an importer that opens every one: ``redirect(the file's resolved path)``
        gives the path to read it from, or None to leave it. Asked once a file, of each that resolves. Geometry,
        which names no file in USD's schemas and holds most of a stage's attributes, is not read; a file an
        instance's prototype names stays, as USD edits no instance.

        Written over the file with USD's own composition, as ``UsdObjects.joined`` is: a root layer that names the
        file as its sublayer and states the redirected values alone, so the file is read, never changed.

        Parameters:
            usd_path: The stage's root layer.
            redirect: The path to read a file from instead, given the one the stage resolves it to.
            dst: The layer to write; default a :class:`TempArtifacts` file, kept for the session.

        Returns:
            The layer's path, or None when *redirect* sends no file elsewhere (import the file as it is).
        """
        cls.resolve()
        from pxr import Sdf, Usd, UsdGeom

        source = Usd.Stage.Open(str(usd_path))
        sent: Dict[str, Optional[str]] = {}
        moves = []
        for prim in source.Traverse():
            if prim.IsA(UsdGeom.Gprim):
                continue
            for attr in prim.GetAttributes():
                if attr.GetTypeName() != Sdf.ValueTypeNames.Asset or not attr.HasAuthoredValue():
                    continue
                resolved = getattr(attr.Get(), "resolvedPath", "")
                if resolved and resolved not in sent:
                    sent[resolved] = redirect(resolved)
                if resolved and sent[resolved]:
                    moves.append((attr.GetPath(), os.path.abspath(sent[resolved]).replace("\\", "/")))
        if not moves:
            return None
        dst = dst or TempArtifacts("usd_redirected", policy="session").path(extension=".usda")
        layer = cls._over(source, usd_path, dst)
        stage = Usd.Stage.Open(layer)
        for path, there in moves:
            stage.GetAttributeAtPath(path).Set(Sdf.AssetPath(there))
        layer.Save()
        return str(dst)

    # ------------------------------------------------------------ time samples
    @classmethod
    def clock(cls, usd_path: str) -> Dict[str, float]:
        """The time setup the stage at *usd_path* states, by the keys a scene's settings have: the one reading of it,
        for every application that imports a stage.

        Returns:
            ``fps`` where it states a rate above zero: its ``timeCodesPerSecond``, else its ``framesPerSecond`` (USD's
            own rule, by which a stage with no time codes a second is read at its frames a second). ``anim_start`` and
            ``anim_end`` where it states a range, as the time codes they are (an application whose frames are whole
            rounds them). What it does not state is left out; ``{}`` for a stage that states none, cannot be opened,
            or where ``pxr`` is not here: a reading, never a failed import.
        """
        if not cls.available():
            return {}
        from pxr import Tf, Usd

        try:
            stage = Usd.Stage.Open(str(usd_path))
        except Tf.ErrorException:
            return {}
        if stage is None:
            return {}
        stated: Dict[str, float] = {}
        if any(map(stage.HasAuthoredMetadata, ("timeCodesPerSecond", "framesPerSecond"))):
            fps = float(stage.GetTimeCodesPerSecond())
            if fps > 0:
                stated["fps"] = fps
        if stage.HasAuthoredTimeCodeRange():
            stated["anim_start"] = float(stage.GetStartTimeCode())
            stated["anim_end"] = float(stage.GetEndTimeCode())
        return stated

    @classmethod
    def paced(cls, usd_path: str, fps: float, dst: Optional[str] = None) -> Optional[str]:
        """A layer that reads as the stage at *usd_path* told at *fps*, each time the same second, for an importer that
        takes a stage's time codes for its scene's frames.

        Adopted: USD's own rule, by which a layer reads its sublayers' times at its own ``timeCodesPerSecond``. So
        every sample is told, whatever it is of, and the file is read, never changed.

        Parameters:
            usd_path: The stage's root layer.
            fps: The frames a second to tell it at.
            dst: The layer to write; default a :class:`TempArtifacts` file, kept for the session.

        Returns:
            The layer's path, or None when the stage is at *fps* already (import the file as it is).
        """
        cls.resolve()
        from pxr import Usd

        source = Usd.Stage.Open(str(usd_path))
        own = source.GetTimeCodesPerSecond()
        if abs(own - fps) <= 1e-4:
            return None
        dst = dst or TempArtifacts("usd_paced", policy="session").path(extension=".usda")
        layer = cls._over(source, usd_path, dst)
        layer.timeCodesPerSecond = layer.framesPerSecond = fps
        if source.HasAuthoredTimeCodeRange():  # the whole frames that hold it
            layer.startTimeCode = math.floor(source.GetStartTimeCode() * fps / own + 1e-6)
            layer.endTimeCode = math.ceil(source.GetEndTimeCode() * fps / own - 1e-6)
        layer.Save()
        return str(dst)

    @classmethod
    def collapse_static_xforms(cls, usd_path: str, tolerance: float = 1e-4, distance: float = 1e-5) -> int:
        """Hold each prim of the layer at *usd_path* whose local transform never changes at one value, in place: its
        xform ops lose their time samples and keep the first as their default.

        A writer may sample the whole transform of any object that has keys, so one that is only shown and hidden ships
        a copy of a still transform per frame, and a reader that keys what it samples makes curves of the noise in them
        (measured on a round trip between two hosts: the set changed at each pass, so it never came to rest).

        Judged on the composed local matrix, never the ops' values: a turn that flips between -180 and 180 degrees is
        one orientation, and a pose at a gimbal's lock can trade values between channels. A lone sample is a transform
        that never changes, as a sparse writer states one.

        Parameters:
            usd_path: The layer.
            tolerance: The change of a matrix's rotation and scale read as none, unitless.
            distance: The distance read as none, in meters of the world: through the parent's scale and the stage's
                ``metersPerUnit``, since a child's numbers are in whatever unit its parent's scale makes them.

        Returns:
            How many prims were held.
        """
        layer = cls._editable(usd_path)
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(layer)
        meters = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
        count = 0
        for prim in stage.Traverse():
            xformable = UsdGeom.Xformable(prim)
            ops = xformable.GetOrderedXformOps() if xformable else []
            times = sorted({t for op in ops for t in op.GetAttr().GetTimeSamples()})
            if not times:
                continue
            first = xformable.GetLocalTransformation(times[0])
            parent = xformable.ComputeParentToWorldTransform(times[0])
            scale = max(parent.GetRow3(i).GetLength() for i in range(3)) or 1.0
            reach = distance / (meters * scale)  # *distance* in the prim's own numbers
            if any(
                abs(a - b) > (reach if row == 3 else tolerance)
                for t in times[1:]
                for row, (row_a, row_b) in enumerate(zip(xformable.GetLocalTransformation(t), first))
                for a, b in zip(row_a, row_b)
            ):
                continue
            for op in ops:
                value = op.Get(times[0])
                attr = op.GetAttr()
                attr.Clear()
                if value is not None:
                    attr.Set(value)
            count += 1
        if count:
            layer.Save()
        return count

    @classmethod
    def pin_primvar_indices(cls, usd_path: str) -> int:
        """Give each indexed primvar of the layer at *usd_path* whose index array is written at one time alone that
        array as its default, in place; return how many.

        A writer may state a skinned mesh's UVs at the default time and their indices as one sample, and a reader that
        asks at the default time then finds values with no mapping (measured: the mesh arrives with its UV coordinates
        and not one face assigned). Indices that vary are left as they are, and counted in a warning: one sample would
        be that frame's mapping given for every other.
        """
        layer = cls._editable(usd_path)
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(layer)
        count = varying = 0
        for prim in stage.Traverse():
            for primvar in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
                attr = primvar.GetIndicesAttr()
                if not attr or not attr.HasAuthoredValue() or attr.Get() is not None:
                    continue  # none, or read at the default already
                samples = attr.GetTimeSamples()
                if len(samples) != 1:
                    varying += bool(samples)
                    continue
                attr.Set(attr.Get(samples[0]))
                count += 1
        if varying:
            logger.warning(
                f"{usd_path}: {varying} primvar(s) index by time alone, left as written: "
                "a reader that asks at the default time finds no mapping."
            )
        if count:
            layer.Save()
        return count

    @classmethod
    def hold_lone_samples(cls, usd_path: str) -> int:
        """State each attribute of the layer at *usd_path* that holds one time sample at that value for all time, in
        place: the sample becomes its default; return how many.

        A sparse writer gives an attribute it samples whose value never changes over the range one sample, at the
        range's start, and no default, and a reader that asks at the default time finds none (measured: a host's import
        of such a mesh assigns it no UV set). A writer's own static-single-sample option does this as one pass writes;
        this is it for a layer written otherwise (in parts, then merged). An attribute that also authors a default
        stays as written: a reader at the default time already finds one.
        """
        layer = cls._editable(usd_path)
        from pxr import Sdf

        found: List[Any] = []
        layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: found.append(p) if p.IsPropertyPath() else None)
        count = 0
        with Sdf.ChangeBlock():
            for path in found:
                times = layer.ListTimeSamplesForPath(path)
                if len(times) != 1:
                    continue
                spec = layer.GetAttributeAtPath(path)
                if spec.HasInfo("default"):
                    continue
                spec.default = layer.QueryTimeSample(path, times[0])
                spec.ClearInfo("timeSamples")
                count += 1
        if count:
            layer.Save()
        return count

    # ------------------------------------------------------------ skinning
    @staticmethod
    def skinning_methods(usd_path: str) -> Dict[str, str]:
        """``{prim path: skinning method}`` for every prim of the stage that
        authors one -- ``"dualQuaternion"`` or ``"classicLinear"``
        (``UsdSkelBindingAPI``'s ``skinningMethod``, USD 23.11+). A host whose
        importer binds the skin but never reads the method deforms it linearly
        whatever the layer says; this is what a hand-off reads to close that.

        Returns:
            ``{}`` when the stage opens to nothing. A layer ``pxr`` cannot read
            raises its ``Tf.ErrorException`` (a ``RuntimeError``) -- measured on
            damaged, truncated and empty layers alike.
        """
        UsdLayers.resolve()
        from pxr import Usd, UsdSkel

        stage = Usd.Stage.Open(str(usd_path))
        out: Dict[str, str] = {}
        for prim in stage.Traverse():
            attr = UsdSkel.BindingAPI(prim).GetSkinningMethodAttr()
            if attr and attr.HasAuthoredValue():
                out[str(prim.GetPath())] = str(attr.Get())
        return out

    # ------------------------------------------------------------ records
    @classmethod
    def record_property(cls, key: str) -> str:
        """The property a prim holds the record *key* as
        (``userProperties:<key>``); ``""`` where *key* can name no USD
        property (a space, a dot, a dash, a leading digit)."""
        cls.resolve()
        from pxr import Sdf

        name = f"{cls.RECORD_NAMESPACE}:{key}"
        return name if Sdf.Path.IsValidNamespacedIdentifier(name) else ""

    @classmethod
    def author_records(
        cls, usd_path: str, prim_path: str, records: Mapping[str, str]
    ) -> List[str]:
        """Write each of *records* on the prim at *prim_path* of the layer at
        *usd_path*, in place: a string attribute ``userProperties:<key>``
        holding the record's JSON text, the text an FBX holds as the node's
        user property of that name. A record the prim already holds is
        replaced. A prim the layer lacks is made, an ``Xform`` under its
        parent.

        Parameters:
            usd_path: The layer to edit (not a ``.usdz``: pxr cannot save into
                a package).
            prim_path: The carrier's prim, ``/delivery/data_export``.
            records: ``{record key: JSON text}``.

        Returns:
            The keys written, in *records*' order.

        Raises:
            ValueError: *usd_path* is no layer pxr opens, the layer holds no
                prim above *prim_path* to make the carrier under, or a key can
                name no USD property (:meth:`record_property`); nothing is
                written.
        """
        cls.resolve()
        from pxr import Sdf

        unnamed = [key for key in records if not cls.record_property(key)]
        if unnamed:
            raise ValueError(
                f"{', '.join(map(repr, unnamed))} can name no USD property: a record's "
                "key is letters, digits and underscores, no digit first."
            )
        layer = cls._editable(usd_path)
        path = Sdf.Path(str(prim_path))
        spec = layer.GetPrimAtPath(path)
        if spec is None:
            parent = path.GetParentPath()
            if parent != Sdf.Path.absoluteRootPath and layer.GetPrimAtPath(parent) is None:
                raise ValueError(
                    f"{usd_path} holds no prim {parent} to write {path.name} under."
                )
            spec = Sdf.CreatePrimInLayer(layer, path)
            spec.specifier = Sdf.SpecifierDef
            spec.typeName = "Xform"
        written = []
        for key, text in records.items():
            name = cls.record_property(key)
            attr = spec.attributes.get(name)
            if attr is None or attr.typeName != Sdf.ValueTypeNames.String:
                if attr is not None:
                    spec.RemoveProperty(attr)
                attr = Sdf.AttributeSpec(spec, name, Sdf.ValueTypeNames.String)
                attr.custom = True
            attr.default = str(text)
            written.append(key)
        layer.Save()
        return written
