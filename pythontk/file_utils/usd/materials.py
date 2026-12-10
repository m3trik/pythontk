# !/usr/bin/python
# coding=utf-8
"""glTF 2.0 materials as USD ``UsdPreviewSurface`` networks, and back.

The pipeline states every material once, as literal glTF (the ``materials``
record): a GLB's materials ARE those, and an FBX carries them by name. This
module makes USD a third container of the same statement: :meth:`UsdMaterials.write`
authors each glTF material as the network every USD reader takes, and
:meth:`UsdMaterials.read` reads such networks back into glTF, so a USD file
states its materials as the record does and hands them on as one.

The mapping, glTF on the left::

    baseColorFactor / -Texture      diffuseColor (rgb), opacity (a); the factor is
                                    the texture's ``scale`` (read: an opacity
                                    stated elsewhere put in the alpha,
                                    ``read_material``)
    metallicRoughnessTexture        ONE texture: ``g`` roughness, ``b`` metallic,
                                    the factors its ``scale`` (read: any other
                                    wiring packed into one, ``read_material``)
    normalTexture (+ scale)         normal: scale (2s, 2s, 2), bias (-s, -s, -1)
    occlusionTexture (+ strength)   occlusion (``r``): scale s, bias 1 - s
    emissiveFactor / -Texture       emissiveColor, the factor times
    + KHR_materials_emissive_strength  the strength (a texture's ``scale``)
    alphaMode MASK / BLEND          opacityThreshold = alphaCutoff / opacity; both
                                    are coverage, opacityMode ``presence``
    KHR_texture_transform           a ``UsdTransform2d`` before the texture, its
                                    values turned from glTF's top-left UV origin
                                    to USD's bottom-left one
    texCoord n                      the n-th of *uv_sets* (``st``, ``st1``, ...)
    sampler wrapS / wrapT           the texture's ``wrapS`` / ``wrapT``

What a preview surface cannot state rides as the Material prim's custom data
``gltf`` (``alphaMode`` when the network leaves it open, ``doubleSided``,
``unlit``), read back by :meth:`read` and ignored by every other reader; an
unlit material is also drawn unlit there (its color as emission, over black).

Adopted, not built, where something fit: ``UsdPreviewSurface`` is USD's own
interchange surface. Weighed 2026-12-02 and not adopted: carrying the record as
JSON inside the USD (lossless for our readers only, every other reader still
sees a host's lossy network), Adobe's glTF file-format plugin (C++, a build
per host), NVIDIA's usd-exchange material helpers (they bundle their own USD),
Google's gltf2usd (unmaintained).
"""

import logging
import math
import os
import posixpath
import urllib.parse
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from pythontk.core_utils.help_mixin import HelpMixin

logger = logging.getLogger(__name__)

_WRAP_TO_USD = {33071: "clamp", 33648: "mirror", 10497: "repeat"}
_WRAP_TO_GLTF = {v: k for k, v in _WRAP_TO_USD.items()}
_UNLIT = "KHR_materials_unlit"
_STRENGTH = "KHR_materials_emissive_strength"
_TRANSFORM = "KHR_texture_transform"
#: glTF's UV v points down from the top-left; USD's up from the bottom-left.
_FLIP_V = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 1.0]])


class _UsdMaterialsInternal:
    """UV-transform arithmetic and the network's pieces."""

    #: In a texture prim's custom data ``gltf``: the picture whose alpha its
    #: gray map is, a delivery's own (``UsdDelivery.package``).
    ALPHA_OF = "alphaOf"

    @staticmethod
    def _gltf_matrix(t: Mapping[str, Any]) -> np.ndarray:
        """``KHR_texture_transform`` as its 3 x 3 matrix (the extension's own:
        translation x rotation x scale, its rotation ``[[c, s], [-s, c]]``)."""
        ox, oy = t.get("offset", (0.0, 0.0))
        sx, sy = t.get("scale", (1.0, 1.0))
        r = t.get("rotation", 0.0)
        c, s = math.cos(r), math.sin(r)
        return (
            np.array([[1, 0, ox], [0, 1, oy], [0, 0, 1]], float)
            @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], float)
            @ np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], float)
        )

    @staticmethod
    def _decompose(m: np.ndarray, ccw: bool) -> Dict[str, Any]:
        """*m* as translation, rotation (radians, counter-clockwise when *ccw*,
        else glTF's sense) and scale; the scale's sign rides on y."""
        sx = float(np.hypot(m[0, 0], m[1, 0]))
        angle = math.atan2(m[1, 0], m[0, 0]) if ccw else math.atan2(-m[1, 0], m[0, 0])
        sy = float(np.linalg.det(m[:2, :2]) / sx) if sx else float(np.hypot(m[0, 1], m[1, 1]))
        return {"translation": [float(m[0, 2]), float(m[1, 2])], "rotation": angle, "scale": [sx, sy]}

    @classmethod
    def _to_usd_transform(cls, t: Mapping[str, Any]) -> Dict[str, Any]:
        """A glTF texture transform as ``UsdTransform2d``'s inputs (degrees)."""
        d = cls._decompose(_FLIP_V @ cls._gltf_matrix(t) @ _FLIP_V, ccw=True)
        return {"translation": d["translation"], "rotation": math.degrees(d["rotation"]), "scale": d["scale"]}

    @classmethod
    def _to_gltf_transform(cls, translation, rotation_deg, scale) -> Dict[str, Any]:
        """``UsdTransform2d``'s inputs as a glTF texture transform."""
        r = math.radians(rotation_deg)
        c, s = math.cos(r), math.sin(r)
        m = (
            np.array([[1, 0, translation[0]], [0, 1, translation[1]], [0, 0, 1]], float)
            @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)
            @ np.array([[scale[0], 0, 0], [0, scale[1], 0], [0, 0, 1]], float)
        )
        d = cls._decompose(_FLIP_V @ m @ _FLIP_V, ccw=False)
        return {"offset": d["translation"], "rotation": d["rotation"], "scale": d["scale"]}

    @staticmethod
    def _close(a: Sequence[float], b: Sequence[float], tol: float = 1e-6) -> bool:
        return all(abs(x - y) <= tol for x, y in zip(a, b))


class UsdMaterials(HelpMixin, _UsdMaterialsInternal):
    """glTF materials written as ``UsdPreviewSurface`` networks and read back
    (module docstring for the mapping)."""

    #: The texture slots, as the network names their shaders.
    SLOTS = ("baseColor", "metallicRoughness", "normal", "occlusion", "emissive")

    # ------------------------------------------------------------ write
    @classmethod
    def write(
        cls,
        usd_path: str,
        document: Mapping[str, Any],
        scope: Optional[str] = None,
        uv_sets: Sequence[str] = ("st",),
        only_existing: bool = False,
    ) -> Dict[str, str]:
        """Author every material of the glTF *document* (its ``materials``,
        ``textures``, ``images`` and ``samplers``) into the layer at
        *usd_path*, in place.

        A Material prim of the material's name the stage already holds is the
        one written -- its network replaced, so the bindings a host's exporter
        made keep working; else one is defined under *scope* (default
        ``/<default prim>/mtl``). A prim is found, or named, by the name's USD
        spelling (itself when it is an identifier, else a spelling no other
        name shares), else found by a host exporter's (``Material.001`` as
        ``Material_001``); the name itself is the prim's ``displayName``. Each
        image's ``uri`` names the asset path (decoded: a URI is
        percent-encoded), so a file name finds the file beside the layer; a
        map that names no file (an embedded image, one only an extension
        names) is left out, and said.

        Parameters:
            usd_path: The layer to author into (saved).
            document: The glTF document; the ``materials`` record's payload is one.
            scope: Where a new Material prim goes.
            uv_sets: The UV primvar each ``texCoord`` reads, by index; one
                past the list reads ``st<n>``.
            only_existing: Write only over Material prims the stage holds
                (a host's export, its meshes bound to them); define none.

        Returns:
            ``{material name: Material prim path}``.
        """
        from pythontk.file_utils.usd.layers import UsdLayers

        UsdLayers.resolve()
        from pxr import Sdf, Usd

        layer = Sdf.Layer.Find(str(usd_path))
        if layer is not None:
            layer.Reload(True)  # held by this session: the file on disk is newer (a re-export)
        else:
            layer = Sdf.Layer.FindOrOpen(str(usd_path))
        if layer is None:
            raise FileNotFoundError(f"no USD layer at {usd_path}")
        stage = Usd.Stage.Open(layer)
        written = cls.author(stage, document, scope, uv_sets, only_existing)
        layer.Save()
        return written

    @classmethod
    def author(
        cls,
        stage,
        document: Mapping[str, Any],
        scope: Optional[str] = None,
        uv_sets: Sequence[str] = ("st",),
        only_existing: bool = False,
    ) -> Dict[str, str]:
        """Write *document*'s materials on the edit target of *stage*, a
        ``Usd.Stage`` the caller holds and saves: :meth:`write` for a layer
        being built (the other parameters and the return as :meth:`write`
        takes and gives them)."""
        from pxr import Tf, UsdShade

        from pythontk.file_utils.usd.layers import UsdLayers

        existing: Dict[str, List[str]] = {}  # a host may write one material under each root that wears it
        for prim in stage.Traverse():
            if prim.IsA(UsdShade.Material):
                existing.setdefault(prim.GetName(), []).append(str(prim.GetPath()))
        if scope is None:
            root = stage.GetDefaultPrim()
            scope = f"{root.GetPath()}/mtl" if root else "/mtl"
        if not only_existing and not stage.GetPrimAtPath(scope):
            stage.DefinePrim(scope, "Scope")
        written: Dict[str, str] = {}
        first: Dict[str, str] = {}  # prim path -> the material written there first
        for material in document.get("materials") or []:
            name = material.get("name") or "material"
            own = UsdLayers._prim_name(name)
            found = existing.get(own) or existing.get(Tf.MakeValidIdentifier(name))  # ours, else a host's spelling
            if only_existing and not found:
                continue
            for path in found or [f"{scope}/{own}"]:
                if path in first:
                    logger.warning(
                        f"UsdMaterials: materials {first[path]!r} and {name!r} are both written to {path} "
                        "(the layer's one prim for both names), so the later replaces the earlier."
                    )
                first.setdefault(path, name)
                cls._material(stage, path, material, document, uv_sets)
                prim = stage.GetPrimAtPath(path)
                if prim.GetName() != name:
                    prim.SetDisplayName(name)  # a prim name only spells it
                written.setdefault(name, path)
        return written

    @classmethod
    def _material(cls, stage, path: str, material: Mapping[str, Any], document: Mapping[str, Any], uv_sets) -> None:
        from pxr import Gf, Sdf, UsdShade

        mat = UsdShade.Material.Define(stage, path)
        for prim_path in cls._preview_network(mat):  # the universal network gives way; others stay
            stage.RemovePrim(prim_path)
        surface = UsdShade.Shader.Define(stage, f"{path}/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
        ext = material.get("extensions") or {}
        pbr = material.get("pbrMetallicRoughness") or {}
        unlit = _UNLIT in ext
        base = list(pbr.get("baseColorFactor") or (1.0, 1.0, 1.0, 1.0))
        mode = material.get("alphaMode", "OPAQUE")
        readers: Dict[int, Any] = {}

        def mapped(key: str, info: Optional[Mapping[str, Any]]) -> Optional[str]:
            """The file *info*'s map names, as USD names a map: its image's
            ``uri``, decoded (a URI is percent-encoded). A map that names no
            file is left out and said, as :meth:`read` reads such a map as no
            map: an embedded image (a ``bufferView``, a ``data:`` URI), or an
            image only an extension names (``KHR_texture_basisu``'s KTX2,
            ``EXT_texture_webp``: no USD texture reader decodes them, and
            ``source`` is the fallback glTF has every reader take)."""
            if not info:
                return None
            gltf_tex = document["textures"][info["index"]]
            if "source" in gltf_tex:
                uri = document["images"][gltf_tex["source"]].get("uri") or ""
                if uri and not uri.startswith("data:"):
                    return urllib.parse.unquote(uri)
                why = "is an embedded image; USD names a map by its file"
                fix = "write the images to files first"
            else:
                why = f"names its image only through {', '.join(sorted(gltf_tex.get('extensions') or {})) or 'nothing'}"
                fix = "USD's texture reader decodes no such image: give the texture a PNG or JPEG source"
            logger.warning(f"UsdMaterials: {material.get('name')}'s {key} {why}, so it is left out ({fix}).")
            return None

        def texture(slot: str, info: Mapping[str, Any], file: str, color_space: str, scale, bias=None):
            tex = UsdShade.Shader.Define(stage, f"{path}/{slot}")
            tex.CreateIdAttr("UsdUVTexture")
            gltf_tex = document["textures"][info["index"]]
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(color_space)
            sampler = (document.get("samplers") or [{}])[gltf_tex["sampler"]] if "sampler" in gltf_tex else {}
            for key in ("wrapS", "wrapT"):
                tex.CreateInput(key, Sdf.ValueTypeNames.Token).Set(_WRAP_TO_USD.get(sampler.get(key, 10497), "repeat"))
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
            if bias is not None:
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
            transform = (info.get("extensions") or {}).get(_TRANSFORM)
            coord = (transform or {}).get("texCoord", info.get("texCoord", 0))
            if coord not in readers:
                reader = UsdShade.Shader.Define(stage, f"{path}/uv{coord}")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                varname = uv_sets[coord] if coord < len(uv_sets) else f"st{coord}"
                reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(varname)  # a string, as the reader declares it
                readers[coord] = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            st = readers[coord]
            if transform:
                values = cls._to_usd_transform(transform)
                node = UsdShade.Shader.Define(stage, f"{path}/{slot}_transform")
                node.CreateIdAttr("UsdTransform2d")
                node.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
                node.CreateInput("translation", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*values["translation"]))
                node.CreateInput("rotation", Sdf.ValueTypeNames.Float).Set(values["rotation"])
                node.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*values["scale"]))
                st = node.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st)
            return tex

        def connect(name: str, kind, tex, output: str, out_kind):
            surface.CreateInput(name, kind).ConnectToSource(tex.ConnectableAPI(), output)
            tex.CreateOutput(output, out_kind)

        color_input = "emissiveColor" if unlit else "diffuseColor"
        color_mapped = mapped("baseColorTexture", pbr.get("baseColorTexture"))
        if color_mapped:
            tex = texture("baseColor", pbr["baseColorTexture"], color_mapped, "sRGB", base)
            connect(color_input, Sdf.ValueTypeNames.Color3f, tex, "rgb", Sdf.ValueTypeNames.Float3)
            if mode != "OPAQUE":
                connect("opacity", Sdf.ValueTypeNames.Float, tex, "a", Sdf.ValueTypeNames.Float)
        else:
            surface.CreateInput(color_input, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base[:3]))
            if mode != "OPAQUE":
                surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(base[3]))
        if unlit:
            surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        if mode != "OPAQUE":  # how much of it is there; unstated, USD reads a glass, its highlights kept where it is clear
            surface.CreateInput("opacityMode", Sdf.ValueTypeNames.Token).Set("presence")
        if mode == "MASK":
            surface.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(float(material.get("alphaCutoff", 0.5)))

        metal = float(pbr.get("metallicFactor", 1.0))
        rough = float(pbr.get("roughnessFactor", 1.0))
        file = mapped("metallicRoughnessTexture", pbr.get("metallicRoughnessTexture"))
        if file:
            tex = texture("metallicRoughness", pbr["metallicRoughnessTexture"], file, "raw", (1.0, rough, metal, 1.0))
            connect("roughness", Sdf.ValueTypeNames.Float, tex, "g", Sdf.ValueTypeNames.Float)
            connect("metallic", Sdf.ValueTypeNames.Float, tex, "b", Sdf.ValueTypeNames.Float)
        else:
            surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
            surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)

        file = mapped("normalTexture", material.get("normalTexture"))
        if file:
            info = material["normalTexture"]
            s = float(info.get("scale", 1.0))
            tex = texture("normal", info, file, "raw", (2 * s, 2 * s, 2.0, 1.0), (-s, -s, -1.0, 0.0))
            connect("normal", Sdf.ValueTypeNames.Normal3f, tex, "rgb", Sdf.ValueTypeNames.Float3)
        file = mapped("occlusionTexture", material.get("occlusionTexture"))
        if file:
            info = material["occlusionTexture"]
            s = float(info.get("strength", 1.0))
            tex = texture("occlusion", info, file, "raw", (s, s, s, 1.0), (1 - s, 1 - s, 1 - s, 0.0))
            connect("occlusion", Sdf.ValueTypeNames.Float, tex, "r", Sdf.ValueTypeNames.Float)

        strength = float((ext.get(_STRENGTH) or {}).get("emissiveStrength", 1.0))
        emissive = [c * strength for c in (material.get("emissiveFactor") or (0.0, 0.0, 0.0))]
        file = None if unlit else mapped("emissiveTexture", material.get("emissiveTexture"))
        if unlit:
            pass  # glTF's unlit surface emits nothing of its own: its color is the emission
        elif file:
            tex = texture("emissive", material["emissiveTexture"], file, "sRGB", (*emissive, 1.0))
            connect("emissiveColor", Sdf.ValueTypeNames.Color3f, tex, "rgb", Sdf.ValueTypeNames.Float3)
        elif any(emissive):
            surface.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))

        extra: Dict[str, Any] = {}
        if mode == "BLEND" and not color_mapped and base[3] >= 1.0:
            extra["alphaMode"] = "BLEND"  # an opacity of 1 alone reads as opaque
        if material.get("doubleSided"):
            extra["doubleSided"] = True
        if unlit:
            extra["unlit"] = True
        if extra:
            mat.GetPrim().SetCustomDataByKey("gltf", extra)

    @staticmethod
    def _preview_network(material) -> List[Any]:
        """The prims under *material* its universal surface output reads,
        directly or through other shaders: the network a write replaces. A
        network another render context reads (MaterialX's ``mtlx:surface``)
        is not reached, and stays."""
        root = material.GetPath()
        found: List[Any] = []
        pending = []
        output = material.GetSurfaceOutput()
        if output and output.HasConnectedSource():
            pending.append(output.GetConnectedSource()[0].GetPrim())
        while pending:
            prim = pending.pop()
            path = prim.GetPath()
            if path == root or not path.HasPrefix(root) or path in found:
                continue
            found.append(path)
            from pxr import UsdShade

            for inp in UsdShade.ConnectableAPI(prim).GetInputs():
                if inp.HasConnectedSource():
                    pending.append(inp.GetConnectedSource()[0].GetPrim())
        return found

    # ------------------------------------------------------------ read
    @classmethod
    def read(cls, usd_path: str, uv_sets: Sequence[str] = ("st",), resolve: bool = False) -> Dict[str, Any]:
        """The glTF document the stage at *usd_path* states its materials as:
        every Material prim whose surface is a ``UsdPreviewSurface`` (each
        prim once, an instance's however often it is placed), named by its
        displayName, else its prim name, its maps by the asset paths they
        read -- as authored, or with *resolve* each one's resolved path (a
        reader that opens the files). The inverse of :meth:`write` (*uv_sets*
        as it took them). A layer that is not there reads as no materials; one
        ``pxr`` cannot read raises its ``Tf.ErrorException`` (a ``RuntimeError``).

        Returns:
            ``{"asset", "materials", "textures", "images", "samplers"}`` (glTF 2.0).
        """
        from pythontk.file_utils.usd.layers import UsdLayers

        UsdLayers.resolve()
        from pxr import Usd, UsdShade

        doc: Dict[str, Any] = {"asset": {"version": "2.0"}, "materials": [], "textures": [], "images": [], "samplers": []}
        stage = Usd.Stage.Open(str(usd_path)) if os.path.exists(str(usd_path)) else None
        seen = set()
        for prim in stage.Traverse(Usd.TraverseInstanceProxies()) if stage is not None else ():
            if not prim.IsA(UsdShade.Material):
                continue
            # By prim, not name: each asset of a composed stage may name its
            # own material alike.
            key = prim.GetPrimInPrototype().GetPath() if prim.IsInstanceProxy() else prim.GetPath()
            if key not in seen:
                seen.add(key)
                cls.read_material(prim, doc, uv_sets, resolve)
        for key in ("textures", "images", "samplers"):
            if not doc[key]:
                del doc[key]
        return doc

    @classmethod
    def read_material(
        cls,
        prim,
        document: Dict[str, Any],
        uv_sets: Sequence[str] = ("st",),
        resolve: bool = False,
        pack: Optional[Callable[..., Optional[str]]] = None,
        pack_alpha: Optional[Callable[..., Optional[str]]] = None,
    ) -> Optional[int]:
        """Read the Material *prim* into *document*, a glTF document, in place:
        its material, each map it reads (an image, texture or sampler the
        document holds is shared) and the extensions it uses. :meth:`read` is
        this over a stage's materials; a writer of only what its meshes wear
        calls it as each binds one.

        glTF reads roughness and metallic from one texture's ``g`` and ``b``:
        a surface that reads them otherwise (two maps, other channels, a map
        beside a constant) needs one image made of them, which *pack* makes.
        Opacity it reads from the color image's alpha: a surface that maps it
        otherwise needs a color image holding it, which *pack_alpha* makes.

        Parameters:
            prim: A ``UsdShade.Material`` prim (``Usd.Prim``).
            document: The glTF document read into; its lists are made as needed.
            uv_sets: The primvar each ``texCoord`` reads, as :meth:`read` takes them.
            resolve: Write each map's resolved path, not its authored one.
            pack: A packer as ``MaterialFamilies`` calls one: handed the
                ``(occlusion, roughness, metallic)`` maps' resolved paths
                (occlusion ``None``; ``None`` for a side packed white, its
                factor carrying its value) and ``reads`` (``{"roughness" /
                "metallic": {"output": channel}}``), it returns the packed
                image's path, or ``None``. Without one, or when it returns
                ``None``, the maps are left out, the factors stand alone, and
                that is said.
            pack_alpha: Handed the color map's resolved path (``None`` for a
                plain color, its factor carrying it), the opacity map's
                (``None`` for a plain opacity, which its factor carries), the
                channel of it read, and the ``scale`` and ``bias`` to bake in,
                it returns the path of the color with that alpha, or ``None``.
                Without one, or when it returns ``None``, the opacity map is
                left out, and that is said.

        Returns:
            Its index in ``document["materials"]``, or ``None`` when its surface
            is not a ``UsdPreviewSurface``.
        """
        from pxr import UsdShade

        source = UsdShade.Material(prim).ComputeSurfaceSource()[0] if prim.IsA(UsdShade.Material) else None
        if not source or source.GetIdAttr().Get() != "UsdPreviewSurface":
            return None
        for key in ("materials", "textures", "images", "samplers"):
            document.setdefault(key, [])
        material = cls._read_material(prim, source, document, uv_sets, resolve, pack, pack_alpha)
        document["materials"].append(material)
        used = cls._used(material)
        if used:
            document["extensionsUsed"] = sorted(set(document.get("extensionsUsed") or ()) | set(used))
        return len(document["materials"]) - 1

    @staticmethod
    def _used(material: Mapping[str, Any]) -> List[str]:
        found = list((material.get("extensions") or {}).keys())
        for value in list(material.values()) + list((material.get("pbrMetallicRoughness") or {}).values()):
            if isinstance(value, dict) and _TRANSFORM in (value.get("extensions") or {}):
                found.append(_TRANSFORM)
        return found

    @classmethod
    def _read_material(
        cls, prim, surface, doc: Dict[str, Any], uv_sets, resolve: bool = False, pack=None, pack_alpha=None
    ) -> Dict[str, Any]:
        from pxr import UsdShade

        extra = prim.GetCustomDataByKey("gltf") or {}
        unlit = bool(extra.get("unlit"))
        out: Dict[str, Any] = {"name": prim.GetDisplayName() or prim.GetName()}  # a prim name only spells it
        pbr: Dict[str, Any] = {}

        def produced(inp):
            """``(shader, output name)`` an input's value comes from, or ``(None,
            value)``: followed through a Material's interface inputs (the
            pattern Omniverse and USD's own examples author)."""
            attrs = inp.GetValueProducingAttributes() if inp else []
            if not attrs:
                return None, (inp.Get() if inp else None)
            attr = attrs[0]
            if attr.GetName().startswith("outputs:"):
                owner = attr.GetPrim()
                if not owner.IsA(UsdShade.Shader):
                    return None, None
                return UsdShade.Shader(owner), attr.GetName().split(":", 1)[1]
            return None, attr.Get()

        def value(shader, name: str, default=None):
            """The value *shader*'s input *name* holds, wherever it is authored."""
            found, held = produced(shader.GetInput(name)) if shader else (None, None)
            return default if found is not None or held is None else held

        def upstream(shader, name: str):
            """The shader *shader*'s input *name* reads, or None."""
            return produced(shader.GetInput(name))[0] if shader else None

        def source(name: str):
            """``(texture shader, output name)`` an input reads, or ``(None, value)``;
            a texture whose file resolves to nothing reads as no texture."""
            shader, held = produced(surface.GetInput(name))
            if shader is not None and not getattr(value(shader, "file"), "path", None):
                return None, None
            return shader, held

        def uri_of(tex) -> str:
            """The asset path of *tex*'s file: as authored, or resolved with *resolve*."""
            asset = value(tex, "file")
            return str((resolve and asset.resolvedPath) or asset.path)

        def info(tex, uri: Optional[str] = None) -> Dict[str, Any]:
            """The glTF texture info a texture shader states (index, texCoord,
            transform), of the image at *uri* in place of its own file."""
            sampler, coord, transform = mapping(tex)
            if sampler not in doc["samplers"]:
                doc["samplers"].append(sampler)
            uri = uri_of(tex) if uri is None else uri
            images = [i["uri"] for i in doc["images"]]
            if uri not in images:
                doc["images"].append({"uri": uri})
            texture = {"source": images.index(uri) if uri in images else len(doc["images"]) - 1, "sampler": doc["samplers"].index(sampler)}
            if texture not in doc["textures"]:
                doc["textures"].append(texture)
            entry: Dict[str, Any] = {"index": doc["textures"].index(texture)}
            if coord:
                entry["texCoord"] = coord
            if transform:
                entry["extensions"] = {_TRANSFORM: transform}
            return entry

        def mapping(tex):
            """``(sampler, texCoord, transform or None)`` *tex* reads its file through."""
            sampler = {k: _WRAP_TO_GLTF.get(str(value(tex, k, "repeat")), 10497) for k in ("wrapS", "wrapT")}
            node = upstream(tex, "st")
            transform = None
            if node and node.GetIdAttr().Get() == "UsdTransform2d":
                transform = cls._to_gltf_transform(
                    list(value(node, "translation", (0, 0))),
                    float(value(node, "rotation", 0.0)),
                    list(value(node, "scale", (1, 1))),
                )
                node = upstream(node, "in")
            coord = 0
            if node and value(node, "varname") is not None:
                varname = str(value(node, "varname"))
                if varname in uv_sets:
                    coord = list(uv_sets).index(varname)
                elif varname.startswith("st") and varname[2:].isdigit():
                    coord = int(varname[2:])
            if transform and cls._close(transform["offset"], (0, 0)) and abs(transform["rotation"]) < 1e-9 and cls._close(transform["scale"], (1, 1)):
                transform = None
            return sampler, coord, transform

        def scale_of(tex, default=(1.0, 1.0, 1.0, 1.0)) -> List[float]:
            held = value(tex, "scale")
            return list(held) if held is not None else list(default)

        color_tex, color = source("emissiveColor" if unlit else "diffuseColor")
        opacity_tex, opacity = source("opacity")
        threshold = source("opacityThreshold")[1]
        joined = None  # the color image with the surface's alpha, where its own file does not hold it
        if color_tex:
            pbr["baseColorFactor"] = scale_of(color_tex)
        else:
            rgb = list(color) if color is not None else [0.18, 0.18, 0.18]
            pbr["baseColorFactor"] = rgb[:3] + [1.0]
        if opacity_tex is None:
            if opacity is not None:
                pbr["baseColorFactor"][3] = float(opacity)
            if color_tex and pack_alpha is not None and (threshold or (opacity is not None and opacity < 1.0)):
                joined = pack_alpha(value(color_tex, "file").resolvedPath, None, "a", 1.0, 0.0)  # solid: its own is no part of it
        else:  # its texture and the channel of it; glTF reads the color image's alpha, times its factor
            channel = opacity if opacity in ("r", "g", "b", "a") else "r"
            held = value(opacity_tex, "bias")
            scale, bias = scale_of(opacity_tex)["rgba".index(channel)], held["rgba".index(channel)] if held is not None else 0.0
            alpha_of = (opacity_tex.GetPrim().GetCustomDataByKey("gltf") or {}).get(cls.ALPHA_OF)
            one_way = color_tex is None or repr(mapping(color_tex)) == repr(mapping(opacity_tex))
            bake = bool(bias) or not 0.0 <= scale <= 1.0  # a factor is neither
            if color_tex and one_way and not bake and (
                (channel == "a" and uri_of(color_tex) == uri_of(opacity_tex))
                or (alpha_of and posixpath.normpath(alpha_of) == posixpath.normpath(value(color_tex, "file").path))
            ):
                pbr["baseColorFactor"][3] = scale  # the color image holds it
            else:
                maps = [tex and value(tex, "file").resolvedPath for tex in (color_tex, opacity_tex)]
                baked = (scale, bias) if bake else (1.0, 0.0)
                if pack_alpha is not None and one_way and maps[1] and (maps[0] or color_tex is None):
                    joined = pack_alpha(*maps, channel, *baked)
                pbr["baseColorFactor"][3] = scale if joined and not bake else 1.0
                if not joined:
                    logger.warning(
                        f"UsdMaterials: {out['name']}'s opacity is not its color image's alpha, where glTF reads it, and no "
                        "image of both was made: its opacity map is left out."
                    )
        if color_tex or joined:
            pbr["baseColorTexture"] = info(color_tex or opacity_tex, joined)
        if threshold:
            out["alphaMode"], out["alphaCutoff"] = "MASK", float(threshold)
        elif opacity_tex or (opacity is not None and opacity < 1.0) or extra.get("alphaMode") == "BLEND":
            out["alphaMode"] = "BLEND"

        # glTF reads both from ONE texture: roughness = factor x G, metallic =
        # factor x B. A mapped side's factor is its texture's scale on the
        # channel it reads, a constant side's the constant; a side whose factor
        # is 0 needs no texel, any other constant a white channel.
        sides: Dict[str, Any] = {}  # glTF channel -> (texture, channel read), or None: white
        for want, key, (tex, held), default in (
            ("g", "roughnessFactor", source("roughness"), 0.5),
            ("b", "metallicFactor", source("metallic"), 0.0),
        ):
            if tex is not None:
                held = held if held in ("r", "g", "b", "a") else "r"
                pbr[key] = scale_of(tex)["rgba".index(held)]
            else:
                pbr[key] = float(held) if held is not None else default
            if pbr[key]:
                sides[want] = (tex, held) if tex is not None else None
        mapped = [side[0] for side in sides.values() if side]
        ways = {repr(mapping(tex)) for tex in mapped}
        if mapped and len(ways) == 1 and len({uri_of(tex) for tex in mapped}) == 1 and all(side and side[1] == want for want, side in sides.items()):
            pbr["metallicRoughnessTexture"] = info(mapped[0])  # one image, read where glTF reads it
        elif mapped:
            names = {"g": "roughness", "b": "metallic"}
            reads = {names[want]: {"output": side[1]} for want, side in sides.items() if side}
            maps = {names[want]: value(side[0], "file").resolvedPath for want, side in sides.items() if side}
            packed = None
            if pack is not None and len(ways) == 1 and all(maps.values()):  # one UV mapping, every map found
                packed = pack(None, maps.get("roughness"), maps.get("metallic"), reads=reads)
            if packed:
                pbr["metallicRoughnessTexture"] = info(mapped[0], packed)
            else:
                logger.warning(
                    f"UsdMaterials: {out['name']}'s roughness and metallic are not channels g and b of one "
                    "image, as glTF reads them, and no image of both was made: its maps are left out, "
                    "each factor standing alone."
                )

        normal_tex, _ = source("normal")
        if normal_tex:
            entry = info(normal_tex)
            s = scale_of(normal_tex)[0] / 2.0
            if abs(s - 1.0) > 1e-6:
                entry["scale"] = s
            out["normalTexture"] = entry
        occlusion_tex, _ = source("occlusion")
        if occlusion_tex:
            entry = info(occlusion_tex)
            s = scale_of(occlusion_tex)[0]
            if abs(s - 1.0) > 1e-6:
                entry["strength"] = s
            out["occlusionTexture"] = entry

        emissive_tex, emissive = (None, None) if unlit else source("emissiveColor")
        emitted = scale_of(emissive_tex)[:3] if emissive_tex else (list(emissive) if emissive is not None else [0.0, 0.0, 0.0])
        if emissive_tex:
            out["emissiveTexture"] = info(emissive_tex)
        peak = max(emitted) if emitted else 0.0
        extensions: Dict[str, Any] = {}
        if peak > 1.0:
            out["emissiveFactor"] = [c / peak for c in emitted]
            extensions[_STRENGTH] = {"emissiveStrength": peak}
        elif any(emitted):
            out["emissiveFactor"] = list(emitted)
        if unlit:
            extensions[_UNLIT] = {}
        if extensions:
            out["extensions"] = extensions
        if extra.get("doubleSided"):
            out["doubleSided"] = True
        out["pbrMetallicRoughness"] = pbr
        return out
