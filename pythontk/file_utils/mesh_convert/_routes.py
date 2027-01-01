# !/usr/bin/python
# coding=utf-8
"""The conversions MeshConvert makes, declared once: the formats it reads and
writes (:data:`FORMATS`), each conversion it makes in one call
(:data:`STEPS`), and any other as the shortest chain of those
(:meth:`MeshConvert.route`, run by :meth:`MeshConvert.convert`).

A front end lists what it offers from these tables, so a step added here is
offered everywhere at once; each format's extensions are its reader's own
table, never restated. The planner is :class:`~pythontk.FileConversions`, which
:meth:`MeshConvert.conversions` joins what installed packages add to.
"""

from typing import Dict, Tuple

# Eager: FORMATS states each format's extensions from its reader's own table, at import.
from pythontk.file_utils.cad_import._cad_import import CadImport
from pythontk.file_utils.file_conversions import ConversionStep, ConversionTable, FileConversions, FileFormat
from pythontk.file_utils.mesh_convert._gltf_scene import GLTF_EXTENSIONS
from pythontk.file_utils.usd._usd import USD_EXTENSIONS

#: Every format a step reads or writes, by name.
FORMATS: Dict[str, FileFormat] = {
    "fbx": FileFormat("FBX", (".fbx",)),
    "glb": FileFormat("GLB", tuple(GLTF_EXTENSIONS)),
    "usd": FileFormat("USD", tuple(USD_EXTENSIONS)),
    "cad": FileFormat("CAD", tuple(CadImport.EXTENSIONS)),
}

#: Each conversion made in one call, the :class:`MeshConvert` classmethod its
#: ``method`` names. FBX2glTF, which ``fbx_to_glb`` runs, is no ``requires``: it
#: is a program fetched on its own (:meth:`MeshConvert.resolve_binary`). Their
#: order is the order the formats are offered in (:meth:`MeshConvert.sources`,
#: :meth:`MeshConvert.targets`).
#: A glTF to ``.ma`` (:meth:`MeshConvert.gltf_to_ma`) is no route: it is a
#: transfer's own step, which no one picks from a list.
STEPS: Tuple[ConversionStep, ...] = (
    ConversionStep("fbx", "glb", "fbx_to_glb"),
    ConversionStep("cad", "glb", "cad_to_glb", folder=True, requires="CadImport"),
    ConversionStep("usd", "glb", "usd_to_glb", requires="UsdLayers"),
    ConversionStep("glb", "fbx", "gltf_to_fbx"),
)


class _Routes(FileConversions):
    """MeshConvert's own table planned and run, each step the method of the
    facade it is reached through.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    def __init__(self, mc: type) -> None:
        super().__init__(ConversionTable(FORMATS, STEPS), owner=mc)
