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

import hashlib
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Tuple

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.temp_artifacts import TempArtifacts

USD_CORE_PYPI_URL = "https://pypi.org/project/usd-core/"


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
    (:meth:`skinning_methods`) and records written on a prim
    (:meth:`author_records`); :meth:`available` says whether ``pxr`` imports.
    """

    #: The namespace USD exporters write a node's own custom values in: where a
    #: record rides a prim, as ``userProperties:<key>``.
    RECORD_NAMESPACE = "userProperties"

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
        """
        UsdLayers.resolve()
        from pxr import Sdf

        layer = Sdf.Layer.Find(str(usd_path))
        if layer is not None:
            layer.Reload(True)  # forced: an unforced reload trusts the file's time stamp
        else:
            layer = Sdf.Layer.FindOrOpen(str(usd_path))
        if layer is None:
            return []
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
        layer = Sdf.Layer.Find(str(usd_path))
        if layer is not None:
            layer.Reload(True)  # forced: an unforced reload trusts the file's time stamp
        else:
            layer = Sdf.Layer.FindOrOpen(str(usd_path))
        if layer is None:
            raise ValueError(f"{usd_path} is not a USD layer that can be opened.")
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
