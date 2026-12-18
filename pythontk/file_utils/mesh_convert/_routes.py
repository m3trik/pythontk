# !/usr/bin/python
# coding=utf-8
"""The conversions MeshConvert makes, declared once: the formats it reads and
writes (:data:`FORMATS`), each conversion it makes in one call
(:data:`STEPS`), and any other as the shortest chain of those
(:meth:`MeshConvert.route`, run by :meth:`MeshConvert.convert`).

A front end lists what it offers from these tables, so a step added here is
offered everywhere at once; each format's extensions are its reader's own
table, never restated.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the steps through the facade it holds (``self._mc``).
"""

import os
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Tuple

# Eager: FORMATS states each format's extensions from its reader's own table, at import.
from pythontk.file_utils.cad_import._cad_import import CadImport
from pythontk.file_utils.mesh_convert._gltf_scene import GLTF_EXTENSIONS
from pythontk.file_utils.usd._usd import USD_EXTENSIONS


class MeshFormat(NamedTuple):
    """A format MeshConvert reads or writes: its name as shown, and the
    extensions it comes in, the first the one a step writes."""

    label: str
    extensions: Tuple[str, ...]


class ConversionStep(NamedTuple):
    """A conversion MeshConvert makes in one call.

    ``method`` is the :class:`MeshConvert` classmethod that makes it, called
    as ``method(src, dst=None, **options)`` and returning the path written.
    A ``folder`` step writes a folder of its own (its second parameter is
    that folder, and what it writes there is its product, kept), never one
    file at a ``dst``. ``requires`` names the pythontk class of the Python
    package the step imports (``available()``, ``MODULE``, ``requirement()``),
    or None: FBX2glTF, which ``fbx_to_glb`` runs, is a program it fetches
    itself (:meth:`MeshConvert.resolve_binary`).
    """

    source: str
    target: str
    method: str
    folder: bool = False
    requires: Optional[str] = None


#: Every format a step reads or writes, by name.
FORMATS: Dict[str, MeshFormat] = {
    "fbx": MeshFormat("FBX", (".fbx",)),
    "glb": MeshFormat("GLB", tuple(GLTF_EXTENSIONS)),
    "usd": MeshFormat("USD", tuple(USD_EXTENSIONS)),
    "cad": MeshFormat("CAD", tuple(CadImport.EXTENSIONS)),
}

#: Each conversion made in one call. Their order is the order the formats
#: are offered in (:meth:`MeshConvert.sources`, :meth:`MeshConvert.targets`).
#: A glTF to ``.ma`` (:meth:`MeshConvert.gltf_to_ma`) is no route: it is a
#: transfer's own step, which no one picks from a list.
STEPS: Tuple[ConversionStep, ...] = (
    ConversionStep("fbx", "glb", "fbx_to_glb"),
    ConversionStep("cad", "glb", "cad_to_glb", folder=True, requires="CadImport"),
    ConversionStep("usd", "glb", "usd_to_glb", requires="UsdLayers"),
    ConversionStep("glb", "fbx", "gltf_to_fbx"),
)


class _Routes:
    """The format and step tables read, a route planned and run.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every step is read through it

    @staticmethod
    def _known(name: str) -> MeshFormat:
        if name not in FORMATS:
            raise ValueError(f"No format {name!r}: MeshConvert knows {', '.join(FORMATS)}.")
        return FORMATS[name]

    def format_of(self, path: str) -> Optional[str]:
        extension = os.path.splitext(str(path))[1].lower()
        return next((name for name, fmt in FORMATS.items() if extension in fmt.extensions), None)

    def sources(self) -> Tuple[str, ...]:
        return tuple(dict.fromkeys(step.source for step in STEPS))

    def targets(self, source: Optional[str] = None) -> Tuple[str, ...]:
        written = tuple(dict.fromkeys(step.target for step in STEPS))
        if source is None:
            return written
        reached = self._reached(source)
        return tuple(name for name in written if name in reached and name != source)

    def _reached(self, source: str) -> Dict[str, Tuple[ConversionStep, ...]]:
        """``{format: the shortest chain of steps to it}`` from *source*."""
        self._known(source)
        chains: Dict[str, Tuple[ConversionStep, ...]] = {source: ()}
        frontier = [source]
        while frontier:
            following: List[str] = []
            for name in frontier:
                for step in STEPS:
                    if step.source == name and step.target not in chains:
                        chains[step.target] = chains[name] + (step,)
                        following.append(step.target)
            frontier = following
        return chains

    def route(self, source: str, target: str) -> Tuple[ConversionStep, ...]:
        self._known(target)
        chain = self._reached(source).get(target) if source != target else None
        if not chain:
            writes = [FORMATS[name].label for name in self.targets(source)]
            raise ValueError(
                f"MeshConvert converts no {FORMATS[source].label} to {FORMATS[target].label}: "
                f"from {FORMATS[source].label} it writes {', '.join(writes) or 'nothing'}."
            )
        return chain

    def convert(self, src: str, to: str, **options: Mapping[str, Any]) -> str:
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        unknown = sorted(set(options) - {step.method for step in STEPS})
        if unknown:
            steps = ", ".join(step.method for step in STEPS)
            raise TypeError(f"convert: no step {', '.join(unknown)}; the steps are {steps}.")
        source = self.format_of(src)
        if source is None:
            readable = ", ".join(ext for name in self.sources() for ext in FORMATS[name].extensions)
            raise ValueError(f"MeshConvert reads no format of {src} ({readable}).")
        chain = self.route(source, to)
        folder, stem = os.path.split(os.path.splitext(str(src))[0])
        path = str(src)
        # Whether *path* is scratch this route handed out: known, never read
        # off where it lies (a person's own file may sit under the temp root).
        scratched = False
        with TempArtifacts.scoped("mesh_convert") as scratch:
            work = None
            for number, step in enumerate(chain):
                call = dict(options.get(step.method) or {})
                last = number == len(chain) - 1
                placed = not step.folder and "dst" not in call
                if placed:
                    extension = FORMATS[step.target].extensions[0]
                    if not last:
                        # A file between two steps is scratch: written beside
                        # the source it could replace a file of the person's.
                        work = work or scratch.dir_path()
                        call["dst"] = os.path.join(work, stem + extension)
                    elif scratched:
                        call["dst"] = os.path.join(folder, stem + extension)
                    # Else the step's own default: beside its input, named
                    # after it (a CAD folder's FBX beside its GLB).
                path = getattr(self._mc, step.method)(path, **call)
                scratched = placed and not last
        return path
