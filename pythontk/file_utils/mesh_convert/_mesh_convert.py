# !/usr/bin/python
# coding=utf-8
"""FBX -> GLB through FBX2glTF, and the GLB repair and enrichment passes.

:class:`MeshConvert` is the facade. Each job lives in its own module beside
this one as a private part, a collaborator the facade builds on the class it
is read through and hands that job's calls to:

- ``_fbx2gltf``    -- the FBX2glTF CLI driver (:meth:`~MeshConvert.fbx_to_glb`)
  and the repairs of what the converter writes
- ``_delivery``    -- what a delivered file carries, stated on the GLB converted
  from it: the one sequence an FBX's GLB and a USD's both take
- ``_sidecar``     -- the GLB's handoff block, the ``data_export`` channels,
  ``verify_glb``
- ``_media``       -- what every record whose files ride a GLB shares: its
  entries resolved to the file's nodes, its files carried as bufferViews
- ``_lights``      -- an FBX's lights by one convention, and a GLB's converted
  from them
- ``_lightmaps``   -- a host DCC's committed bake, bound for the web viewer
- ``_highlights``  -- the bake's lights drawn into copies of its reflection
  probe, for the GLB and its FBX twin
- ``_shadow_rigs`` -- the ``shadows`` record and the files it names
- ``_articulation`` -- articulated rigs: the ``articulation`` record, carried
- ``_animation``   -- shot clips, the ``animation`` manifest, key compaction
- ``_visibility``  -- keyed visibility, authored fades/highlights, previews
- ``_materials``   -- material checks and the per-channel writers
- ``_fbx_materials`` -- the ``materials`` record an FBX carries (or its own
  materials, read into the record's families) applied to a GLB
- ``_textures``    -- the web-delivery texture pass and its policy
- ``_images``      -- image embedding, de-duplication and pruning
- ``_units``       -- a written GLB's length unit, changed at its roots
- ``_gltf_scene``  -- a glTF read whole, host-free: what the two writers below
  state (``GltfScene``)
- ``_gltf2fbx``    -- the reverse direction with no DCC: glTF -> FBX
  (:meth:`~MeshConvert.gltf_to_fbx`), on its builder ``_GltfToFbx``
- ``_gltf2ma``     -- glTF -> a Maya scene with no Maya
  (:meth:`~MeshConvert.gltf_to_ma`), on its builder ``GltfToMa``
- ``_usd2glb``     -- USD -> GLB with no DCC (:meth:`~MeshConvert.usd_to_glb`),
  its materials read back by ``UsdMaterials``

The facade holds the whole public surface -- each method's signature and
docstring, each part's constants under the names callers use -- and what
spans the parts: :meth:`~MeshConvert.finish_fbx_deliverable`,
the passes a written FBX deliverable takes. A part holds the facade
(``self._mc``) and reaches every name it exposes through it, which is what
keeps a subclass, a class-level override and ``mock.patch.object(MeshConvert,
...)`` reaching every call site; its own helpers it reaches through ``self``,
a sibling part's through the facade's accessor (``self._mc._lightmaps``). The
GLB container every pass edits is :class:`GlbEdit` (``glb/edit.py``), bound
here as ``MeshConvert.GlbEdit`` along with the private buffer helpers the
passes call it through.
"""

import logging
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

import numpy as np  # loaded with _highlights; its helpers' signatures name it

from pythontk.core_utils.class_property import ClassProperty
from pythontk.core_utils.engines.scene_export.scene_records import RecordSpec
from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.mesh_convert._animation import _Animation
from pythontk.file_utils.mesh_convert._articulation import _Articulation
from pythontk.file_utils.mesh_convert._delivery import _Delivery
from pythontk.file_utils.mesh_convert._fbx_materials import FbxSource, _FbxMaterials
from pythontk.file_utils.mesh_convert._fbx2gltf import (  # noqa: F401
    FBX2GLTF_PLATFORMS,  # published extapps <= 0.2.2 imports these from HERE;
    FBX2GLTF_VERSION,  # drop once its pythontk floor passes this release
    _Fbx2Gltf,
)
from pythontk.file_utils.mesh_convert._gltf2fbx import _GltfToFbx
from pythontk.file_utils.mesh_convert._gltf_scene import (
    GLTF_EXTENSIONS,
    GLTF_UNDECODABLE_EXTENSIONS,
)
from pythontk.file_utils.mesh_convert._highlights import _Highlights
from pythontk.file_utils.mesh_convert._images import _Images
from pythontk.file_utils.mesh_convert._lightmaps import _Lightmaps
from pythontk.file_utils.mesh_convert._lights import _Lights
from pythontk.file_utils.mesh_convert._materials import _Materials
from pythontk.file_utils.mesh_convert._media import _Media
from pythontk.file_utils.file_conversions import ConversionStep, ConversionTable, FileConversions
from pythontk.file_utils.mesh_convert._routes import FORMATS, STEPS, _Routes
from pythontk.file_utils.mesh_convert._shadow_rigs import _ShadowRigs
from pythontk.file_utils.mesh_convert._sidecar import _Sidecar
from pythontk.file_utils.mesh_convert._textures import _Textures
from pythontk.file_utils.mesh_convert._units import _Units
from pythontk.file_utils.mesh_convert._visibility import _Visibility
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, GlbTarget

if TYPE_CHECKING:
    from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

class MeshConvert(HelpMixin):
    """3D mesh format conversion via the godotengine/FBX2glTF CLI.

    Currently supports static-mesh FBX -> GLB (binary glTF 2.0), and the
    reverse -- glTF -> FBX -- in pure Python (:meth:`gltf_to_fbx`).
    The FBX2glTF binary is fetched on first use into the pythontk-managed
    tools directory under ``~/.pythontk/tools/`` (overridable via
    ``PYTHONTK_TOOLS_DIR``).

    Note: godotengine/FBX2glTF only ships an x86_64 build for macOS.
    Apple Silicon (arm64) Macs run it transparently via Rosetta 2,
    which must be installed (``softwareupdate --install-rosetta``).
    """

    #: The open-GLB handle every repair operates on (``glb/edit.py``).
    GlbEdit = GlbEdit

    # The container's layout tables and buffer bookkeeping, under the names the
    # passes (and their callers) have always used. Each is the SAME object as
    # on :class:`GlbEdit`, never a copy.
    TEXTURE_CONTAINER_EXTENSIONS = GlbEdit.TEXTURE_CONTAINER_EXTENSIONS
    ACCESSOR_COMPONENT_TYPES = GlbEdit.ACCESSOR_COMPONENT_TYPES
    ACCESSOR_TYPE_COUNT = GlbEdit.ACCESSOR_TYPE_COUNT
    _ACCESSOR_REFERRING_EXTENSIONS = GlbEdit._ACCESSOR_REFERRING_EXTENSIONS
    _read_glb = GlbEdit.read
    _write_glb = staticmethod(GlbEdit.write)
    _append_bin_views = staticmethod(GlbEdit.append_bin_views)
    _compact_bin = staticmethod(GlbEdit.compact_bin)
    _relocate_embedded_images = GlbEdit.relocate_embedded_images
    _bin_view = staticmethod(GlbEdit.bin_view)
    _accessor_elements = GlbEdit.accessor_elements
    _map_accessor_refs = GlbEdit.map_accessor_refs
    _referenced_accessors = GlbEdit.referenced_accessors
    _drop_orphaned_accessors = GlbEdit.drop_orphaned_accessors
    _release_animation_payload = GlbEdit.release_animation_payload

    # Each job's part, built on the class it is read through (this one or a
    # subclass) and handed that job's calls.
    _fbx2gltf = ClassProperty(_Fbx2Gltf)
    _delivery = ClassProperty(_Delivery)
    _sidecar = ClassProperty(_Sidecar)
    _media = ClassProperty(_Media)
    _lightmaps = ClassProperty(_Lightmaps)
    _lights = ClassProperty(_Lights)
    _highlights = ClassProperty(_Highlights)
    _shadow_rigs = ClassProperty(_ShadowRigs)
    _articulation = ClassProperty(_Articulation)
    _animation = ClassProperty(_Animation)
    _visibility = ClassProperty(_Visibility)
    _materials = ClassProperty(_Materials)
    _fbx_materials = ClassProperty(_FbxMaterials)
    _textures = ClassProperty(_Textures)
    _images = ClassProperty(_Images)
    _units = ClassProperty(_Units)
    _routes = ClassProperty(_Routes)

    @classmethod
    def open_glb(cls, glb: GlbTarget):
        """Yield an open :class:`GlbEdit` for *glb*, writing once on close.

        *glb* is a path, **or an already-open session** -- in which case it is
        yielded as-is and its owner keeps responsibility for the write. That
        second form is what lets these repairs compose: each one takes either,
        so running three against a path costs three read/write cycles, while
        wrapping the same three in one ``open_glb`` costs one::

            with MeshConvert.open_glb(path) as glb:
                MeshConvert.apply_glb_materials(glb, record, textures)
                MeshConvert.set_glb_normal_scale(glb, scale)

        Nothing is written when the body raises -- a half-applied edit must not
        reach disk -- nor when no editor set :attr:`GlbEdit.dirty`. The session
        is :meth:`GlbEdit.open`'s.
        """
        return GlbEdit.open(glb)

    @classmethod
    def finish_fbx_deliverable(
        cls,
        fbx: str,
        glb: Optional[str] = None,
        *,
        search_dirs: Optional[Sequence[str]] = (),
        walk_root: Optional[str] = "",
        files: Optional[Iterable[Any]] = (),
        logger: Optional[logging.Logger] = None,
        inputs: Optional[Callable[..., Tuple[List[str], str, Iterable[Any]]]] = None,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """The passes a written FBX deliverable takes, so it reads as its GLB twin does.

        The one sequence every host's FBX hand-off runs (the Scene Exporters,
        the engine bridges), on the written file and after the GLB built from
        it, whose copies it can share:

        1. :meth:`embed_fbx_highlight_probes` -- the export's *lights* drawn
           into the probe and its complete copies (the geometry *glb*'s, or a
           build's of *fbx* without its takes; the probe from *search_dirs*),
           from the file as written, the one a GLB export reads;
        2. :meth:`FbxMedia.split_pivot_instances` -- an instance whose pivots
           differ from its siblings' gets a mesh of its own, which an engine
           would otherwise move by another's;
        3. :meth:`FbxMedia.drop_host_lighting_media` -- the host's own
           environment maps leave the file;
        4. :meth:`FbxMedia.embed_dependencies` -- every file the records name
           (*search_dirs*, *walk_root*, *files*), the copies among them;
        5. :meth:`FbxMedia.state_materials` -- each ``materials`` record entry
           written onto its FBX material's legacy properties, so a stock
           reader sees the color the record states (an openPBR surface
           reaches the file as a gray placeholder);
        6. :meth:`FbxMedia.state_presence` -- each object's ``Visibility``, the
           one property every FBX reader plays, shows it while the
           ``render_effects`` record does;
        7. :meth:`FbxMedia.drop_redundant_properties` -- each stamp a
           record states whole (``_Sidecar.RESTATED_PROPERTIES``: a baked
           object's ``lightmapInfo``, its ``lightmaps`` entry; a rig's
           ``articulatedRigData``, its ``articulation`` record) and the
           carrier's empty channels: the file states each thing once;
        8. :meth:`_Sidecar._finish_fbx_handoff` -- the handoff stated again from the
           records as the passes left them (the copies change what the
           lightmaps row says);
        9. :meth:`FbxMedia.strip_machine_paths` -- the folders of the machine
           that wrote the file leave it (the header's document URLs, each
           embedded map's source path), after every pass that adds media.

        Each is guarded: a failure is warned and the next still runs, on the
        file as it stands. An ASCII FBX takes the last pass alone (the others
        read binary only); any other file that is not a binary FBX is left
        alone.

        Parameters:
            fbx: The FBX deliverable, rewritten in place.
            glb: The GLB this export built from *fbx*, if any.
            search_dirs: Where the scene keeps the files its records name.
            walk_root: Where a name those miss is searched for, recursively.
            files: Further files to embed (paths or ``(name, path)`` pairs).
            logger: Where the outcome is said; this module's otherwise.
            inputs: The host's answer to where the scene keeps the files its
                records name: ``inputs(fbx, search_dirs, walk_root, files,
                logger) -> (search_dirs, walk_root, files)``, each ``None``
                asked of the scene (each host's ``FbxUtils._dependency_inputs``).
                A failure is warned and the passes run on what was given.
            lights: The export's lights, in memory (:meth:`drawn_lights`
                takes them): the highlight pass draws them; ``None`` draws none.

        Returns:
            ``{"instances", "host_lighting", "highlights", "dependencies",
            "materials", "presence", "redundant", "handoff", "paths"}`` -- each pass's
            report (``highlights`` the copies' names, ``handoff`` whether it
            changed), ``None`` for a pass that failed; ``{"paths"}`` alone for
            an ASCII FBX, ``{}`` for a file that is no FBX.
        """
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        log = logger or logging.getLogger(__name__)

        def stripped() -> Dict[str, Any]:
            paths = FbxMedia.strip_machine_paths(fbx)
            if paths["kept"]:
                log.info(
                    "FBX: %d map(s) the file does not carry keep the paths a "
                    "reader finds them by, which name this machine's folders "
                    "(%s); embed them to deliver the file alone.",
                    len(paths["kept"]),
                    ", ".join(paths["kept"]),
                )
            if paths.get("audio"):
                log.info(
                    "FBX: its audio layers name %d sound(s) it does not carry by a "
                    "path beside the file, the absolute one removed (%s).",
                    len(paths["audio"]),
                    ", ".join(paths["audio"]),
                )
            return paths

        if not FbxFile.is_fbx(fbx):
            # An ASCII write (a Maya preset's) names the same folders and no
            # other pass reads it; anything else is no FBX, left alone.
            try:
                return {"paths": stripped()}
            except ValueError:
                return {}
            except Exception as error:  # noqa: BLE001 -- the deliverable already shipped
                log.warning(f"FBX deliverable: the paths pass failed: {error}")
                log.debug("FBX deliverable pass failed.", exc_info=True)
                return {"paths": None}
        if inputs is not None:
            try:
                search_dirs, walk_root, files = inputs(
                    fbx, search_dirs, walk_root, files, log
                )
            except Exception as error:  # noqa: BLE001 -- the deliverable already shipped
                log.warning(
                    f"FBX deliverable: the scene's files not resolved ({error}); "
                    "finishing with the folders and files given."
                )
                log.debug("Deliverable inputs failed.", exc_info=True)
        search_dirs, walk_root = list(search_dirs or ()), walk_root or ""
        files = files or ()
        passes = (
            (
                "highlights",
                lambda: cls.embed_fbx_highlight_probes(
                    fbx,
                    glb,
                    lights=lights,
                    search_dirs=search_dirs,
                    logger=log,
                ),
            ),
            ("instances", lambda: FbxMedia.split_pivot_instances(fbx)),
            ("host_lighting", lambda: FbxMedia.drop_host_lighting_media(fbx)),
            (
                "dependencies",
                lambda: FbxMedia.embed_dependencies(
                    fbx,
                    search_dirs=list(search_dirs),
                    walk_root=walk_root,
                    files=files,
                    logger=log,
                ),
            ),
            ("materials", lambda: FbxMedia.state_materials(fbx)),
            ("presence", lambda: FbxMedia.state_presence(fbx)),
            (
                "redundant",
                lambda: FbxMedia.drop_redundant_properties(
                    fbx, markers=sorted(_Sidecar.RESTATED_PROPERTIES)
                ),
            ),
            ("handoff", lambda: cls._sidecar._finish_fbx_handoff(fbx)),
            ("paths", stripped),
        )
        report: Dict[str, Any] = {}
        for name, run in passes:
            try:
                report[name] = run()
            except Exception as error:  # noqa: BLE001 -- the deliverable already shipped
                log.warning(f"FBX deliverable: the {name} pass failed: {error}")
                log.debug("FBX deliverable pass failed.", exc_info=True)
                report[name] = None
        split = report.get("instances") or {}
        if split.get("models"):
            log.info(
                "FBX instances: %s each got a mesh of their own (their pivots "
                "differ from their instances').",
                ", ".join(split["models"]),
            )
        if split.get("deformed"):
            log.warning(
                "FBX instances: %s stay shared though their instances' pivots "
                "differ (a deformer drives them); an engine places all but one "
                "of them off.",
                ", ".join(split["deformed"]),
            )
        dropped = report.get("host_lighting") or {}
        if dropped.get("textures"):
            log.info(
                "FBX: dropped %d host-lighting texture(s) no engine reads (%s).",
                dropped["textures"],
                ", ".join(sorted(set(dropped["media"]))) or "no media",
            )
        return report

    # ---------------- _fbx2gltf.py: the FBX2glTF driver and its output repairs

    TOOL_NAME = _Fbx2Gltf.TOOL_NAME
    FBX2GLTF_VERSION = _Fbx2Gltf.FBX2GLTF_VERSION
    DEFAULT_TIMEOUT = _Fbx2Gltf.DEFAULT_TIMEOUT
    TIMEOUT_SECONDS_PER_MB = _Fbx2Gltf.TIMEOUT_SECONDS_PER_MB
    TIMEOUT_SECONDS_PER_NODE_FRAME = _Fbx2Gltf.TIMEOUT_SECONDS_PER_NODE_FRAME
    CONVERSION_BAKE_FPS = _Fbx2Gltf.CONVERSION_BAKE_FPS
    AUTO_TIMEOUT = _Fbx2Gltf.AUTO_TIMEOUT

    @classmethod
    def conversion_timeout(cls, src: str, fbx: Optional["FbxFile"] = None) -> float:
        """Seconds to allow FBX2glTF for *src* -- :attr:`DEFAULT_TIMEOUT` or more.

        A flat budget cannot fit both a prop and a production assembly, and the
        cost of getting it wrong is asymmetric: too generous only delays the
        report of a genuinely hung process, while too tight discards a finished
        export's whole deliverable ("produced no file") on a scene that was
        converting normally. It also fails by wall-clock rather than by content,
        so it passes on a quiet machine and fails mid-workday -- which is how it
        reached production unnoticed.

        Two terms, and the larger wins: the input's size (per MB) and the
        bake it implies (per node-frame -- see
        :attr:`TIMEOUT_SECONDS_PER_NODE_FRAME`; the census comes from
        :class:`FbxFile`, seconds on a production assembly, so a caller that
        already holds the parse passes it). The
        second exists because the first is wrong on its own: a textureless
        export of an animated assembly is small and slow, and a budget that
        reads only its size discards its finished deliverable.

        An unreadable size, or a file the census cannot parse, falls back to
        what CAN be read -- and to the floor when nothing can: a budget must
        never be the reason a conversion is not attempted.

        Parameters:
            src: The FBX to be converted.
            fbx: *src* already parsed for its curves, as :meth:`bake_node_frames`
                takes it; parsed here when not given.
        """
        return cls._fbx2gltf.conversion_timeout(src, fbx)

    @classmethod
    def bake_node_frames(cls, src: str, fbx: Optional["FbxFile"] = None) -> int:
        """Node-frames FBX2glTF will evaluate for *src*: nodes x baked frames.

        ``Model`` records are the nodes. Each take contributes the span the
        converter bakes, at :attr:`CONVERSION_BAKE_FPS`: the key extent of its
        curves (``FbxFile.take_spans``), which is what FBX2glTF sizes a take
        by -- a take declaring 1-120 baked 3-200 (2026-10-04) -- else, for a
        take whose keys cannot be read, the ``LocalTime`` span the ``Takes``
        section declares. ``0`` for a file with no takes -- and for one that
        is not a readable binary FBX, so a budget derived from this degrades
        rather than raises.

        Parameters:
            src: The FBX to be converted.
            fbx: *src* already parsed for its curves (``FbxFile.load`` with
                ``span_arrays=("KeyTime",)``), by a caller that reads them too
                -- :meth:`fbx_to_glb` places every clip by the same parse.
                Parsed here when not given.
        """
        return cls._fbx2gltf.bake_node_frames(src, fbx)

    @classmethod
    def resolve_binary(
        cls,
        required: bool = True,
        auto_install: bool = False,
        prompt: Union[bool, Callable[[str], bool]] = True,
    ) -> Optional[str]:
        """Resolve the FBX2glTF executable from PATH or managed installs.

        Parameters:
            required:      Raise FileNotFoundError when missing.
            auto_install:  Download FBX2glTF if not found.
            prompt:        Consent policy for the download -- ``True`` asks on
                           the console (no console = refuse), ``False`` needs
                           none, a callable ``(question) -> bool`` is asked
                           instead (a GUI's dialog). See
                           :meth:`AppInstaller.consent`.

        Returns:
            Absolute path to FBX2glTF executable, or None.
        """
        return cls._fbx2gltf.resolve_binary(required, auto_install, prompt)

    @classmethod
    def fbx_to_glb(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        overwrite: bool = False,
        auto_install: bool = True,
        prompt: Union[bool, Callable[[str], bool]] = True,
        timeout: Optional[float] = AUTO_TIMEOUT,
        extra_args: Optional[List[str]] = None,
        sidecar: Optional[Dict[str, Any]] = None,
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
        data_export: Optional[Dict[str, Any]] = None,
        lightmaps: bool = True,
        lightmap_dirs: Sequence[str] = (),
        shadow_dirs: Sequence[str] = (),
        report: Optional[Dict[str, Any]] = None,
        hdr_codec: Any = None,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
        strip_lights: bool = False,
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
    ) -> str:
        """Convert an FBX file to a binary glTF 2.0 (GLB) file.

        FBX2glTF reads a copy whose grayscale embedded textures carry every
        color channel (:meth:`FbxMedia.expand_grayscale`): it packs roughness
        and metallic from their maps' green and blue, so a grayscale map read
        as it is ships as 1.0. A file with no grayscale embed is read as is.

        Parameters:
            src:           Input FBX path.
            dst:           Output GLB path. Defaults to src with .glb extension.
                           ``.glb`` is appended if absent.
            overwrite:     Replace existing destination -- once FBX2glTF has
                           succeeded; a failed conversion leaves it in place.
            auto_install:  Download FBX2glTF if missing.
            prompt:        Consent policy for that download (see
                           :meth:`resolve_binary`).
            timeout:       Subprocess timeout in seconds. The default derives
                it from the input's size (:meth:`conversion_timeout`), because
                a flat budget that suits a prop discards a production
                assembly's finished deliverable. An explicit number is used
                as given; ``None`` disables the limit.
            extra_args:    Extra CLI flags forwarded to FBX2glTF
                           (e.g. ``["--draco"]``, ``["-v"]``). The SDK's
                           embedded-media extraction goes to a temp store
                           removed when the call returns, unless these name
                           ``--fbx-temp-dir`` themselves.
            sidecar:       A note (``HandoffRecord.block("glb", ...)``) to embed in
                           place of the one the FBX's own note implies;
                           ``None`` -- every export -- reads it off the file,
                           so the GLB says what its FBX says, and a file with
                           no note gets none. An envelope (an older host's
                           ``{"source", "handoff", "sections"}``) gives its
                           note; its sections are no longer read
                           -- the FBX's ``materials`` record states every
                           material.
            rendering:     The export's choices over the lighting recipe
                           (``HandoffRecord.rendering_policy``), laid over the FBX's
                           ``rendering`` record -- a preview's own GLB rows.
            data_export:   ``{channel key: value or None}`` overlaid on the
                           file's in-band channels (:meth:`overlay_data_export`)
                           BEFORE any pass reads them, so every pass builds from
                           the overlay as if the FBX had carried it. How a
                           preview shows an effect the scene does not carry
                           (:meth:`effect_preview_channels`); ``None`` builds
                           from the FBX alone.
            lightmaps:     Wire the host scene's committed lightmaps into the
                           GLB (:meth:`apply_glb_lightmaps`). Default on and
                           self-feeding -- the manifest travels inside the FBX,
                           so a scene with no committed bake is a clean no-op
                           and callers pass nothing. Off, the GLB carries
                           neither the maps nor the record naming them.
            lightmap_dirs: Extra directories to resolve the manifest's EXR
                           basenames against, forwarded as that method's
                           ``search_dirs``. The manifest carries its own
                           authoring-directory hint, but that is recorded when
                           the bake is COMMITTED and goes stale the moment the
                           project is reorganized or handed to another machine
                           -- at which point the bind silently finds nothing.
                           A host that knows where its textures live now (a
                           DCC's workspace, the scene's own folder) passes them
                           here rather than relying on a historical hint.
            hdr_codec:     What encodes the lightmaps and the reflection probe,
                           forwarded to :meth:`apply_glb_lightmaps` -- a host
                           with no cv2 (Blender) hands its own image writer.
            lights:        The export's lights, in memory (:meth:`drawn_lights`
                           takes them), forwarded to :meth:`apply_glb_lightmaps`:
                           drawn into the probe and its copies where the FBX's
                           record names a probe not drawn yet.
            strip_lights:  Leave every light out of this GLB, and the
                           channels animating one, each node kept
                           (:meth:`strip_glb_baked_lights`). Off by default:
                           a GLB carries the lights its FBX was exported
                           with, as glTF means them
                           (:meth:`state_glb_lights`), and an export that
                           wants none exports none.
            track_files:   The host's resolver of the sounds the ``audio``
                           record's cues play (``AudioUtils.track_files``:
                           track ids in, ``(track id + extension, path)``
                           out), for one the FBX does not embed; ``None``
                           carries only those it embeds. Each rides the GLB as
                           the bufferView named by its file, the record's
                           digests restated from what rode
                           (:meth:`embed_glb_sounds`).
            shadow_dirs:   Directories to find the shadow rigs' maps in
                           (:meth:`apply_glb_shadows`) where the FBX does not
                           embed them -- the horizon data maps, the
                           silhouettes and their atlas. The FBX's own embedded
                           copies are searched first; after these, the FBX's own
                           directory, a ``sourceimages`` folder inside or
                           beside it (the Maya project layout), and every
                           *lightmap_dirs* entry -- the host's live texture
                           folders, which is where a rig's maps are written.
            report:        A dict this fills with what the chain did, for a
                           caller that reports rather than logs:
                           ``"materials"`` (what :meth:`apply_glb_materials`
                           wrote), ``"sidecar"`` (an old envelope's
                           per-section outcome, ``{}`` otherwise) and
                           ``"lightmaps"`` (:meth:`lightmap_report`
                           -- what the manifest wanted of THIS file against
                           what bound) and ``"data_export"`` (the channel keys
                           the overlay replaced; set when one was given),
                           ``"lights_left_out"`` (the lights the GLB does
                           not carry: those glTF cannot state and those
                           of a source that could not be read,
                           :meth:`state_glb_lights`, which the caller names,
                           :attr:`LIGHTS_LEFT_OUT`, and without a report
                           this call does; with *strip_lights*, every
                           light's node), ``"sounds"`` (what
                           :meth:`embed_glb_sounds` returns) and
                           ``"timings"`` -- seconds spent in ``"fbx2gltf"``
                           (staging the input, the converter, placing its
                           GLB) and in ``"passes"`` (the edit session every
                           repair above runs in).
                           The return value stays the path, so
                           every existing caller is unchanged.

        Returns:
            Absolute path to the written GLB file.

        Raises:
            FileNotFoundError: *src* does not exist.
            ValueError: *src* is not an ``.fbx``.
            FileExistsError: *dst* exists and *overwrite* is False.
            PermissionError: *dst* is held open by another process (asked
                before converting).
            RuntimeError: FBX2glTF failed, timed out, or wrote no GLB.
        """
        return cls._fbx2gltf.fbx_to_glb(
            src,
            dst,
            overwrite=overwrite,
            auto_install=auto_install,
            prompt=prompt,
            timeout=timeout,
            extra_args=extra_args,
            sidecar=sidecar,
            rendering=rendering,
            data_export=data_export,
            lightmaps=lightmaps,
            lightmap_dirs=lightmap_dirs,
            shadow_dirs=shadow_dirs,
            report=report,
            hdr_codec=hdr_codec,
            lights=lights,
            strip_lights=strip_lights,
            track_files=track_files,
        )

    @classmethod
    def prune_glb_unused_skins(cls, glb: GlbTarget) -> Dict[str, int]:
        """Drop the skinning data no node binds.

        glTF gives a skin meaning only through a node's ``skin``, and
        ``JOINTS_n``/``WEIGHTS_n`` only on a mesh a skinned node instantiates;
        FBX2glTF writes both regardless. Measured on a production assembly
        (2026-09-14): 255 of its 262 skins bound by no node, and JOINTS_0/
        WEIGHTS_0 on 836 meshes no skinned node instantiates -- 0.49 MB of
        vertex data, and a Khronos validator warning per node
        (NODE_SKINNED_MESH_WITHOUT_SKIN x1493).

        Removes every skin no node references (renumbering ``node.skin``) and
        those attributes from each primitive of a mesh no skinned node
        instantiates -- a mesh a skinned node shares keeps them, and so does a
        primitive whose extension names its attributes again
        (:attr:`_ATTRIBUTE_REFERRING_EXTENSIONS`) -- then deletes the accessors
        that leaves unread and repacks the BIN.

        Returns:
            ``{"skins": removed, "attributes": stripped, "bytes": reclaimed}``.
            ``bytes`` stays 0 when the file uses an extension that may hold
            accessor indices of its own (:meth:`_drop_orphaned_accessors`).
        """
        return cls._fbx2gltf.prune_glb_unused_skins(glb)

    @classmethod
    def fix_glb_skin_skeletons(cls, glb: GlbTarget) -> List[str]:
        """Point every ``skin.skeleton`` at a common root of the skin's joints.

        glTF requires the skeleton node to be the joints' closest common root
        or an ancestor of it. FBX2glTF names a skin's first joint, which holds
        only while the other joints hang below it; an export that re-parents a
        chain's joints side by side under their group (a sheared-chain flatten
        does) breaks it. Measured on a production assembly (2026-09-14): all 7
        skins invalid, rejected by the Khronos validator
        (SKIN_SKELETON_INVALID x7) -- three.js never reads the field, so no
        viewer showed it.

        A valid skeleton is left alone; an invalid one becomes the joints'
        closest common root, or is removed -- the field is optional -- when the
        joints share no root.

        Returns:
            The repaired skins' names (``skin <index>`` when unnamed), in file
            order.
        """
        return cls._fbx2gltf.fix_glb_skin_skeletons(glb)

    @classmethod
    def fix_glb_nonfinite_keys(cls, glb: GlbTarget) -> Dict[str, int]:
        """Give every non-finite animation key time and value a finite one.

        glTF allows no NaN or infinity in an animation's key times or values,
        and its validator refuses a file holding one. FBX2glTF writes one where
        a node's transform is degenerate: it bakes each node's local matrix per
        frame and decomposes it, and a zero scale leaves no rotation to
        recover, so that frame's quaternion comes out NaN
        (``test_assets/fbx/maya_tangents.fbx`` keys its ``tangents`` node at
        scale 0 on frame 1). :meth:`fbx_to_glb` runs this first, on the
        converter's own output, ahead of every pass that reads a key.

        A non-finite key time takes its place in the finite ones' spacing:
        between two by index, past an end by the end pair's spacing. A
        non-finite value is what the motion had there: interpolated by time
        from the finite keys either side (a slerp for a rotation, a lerp for
        anything else), and held from the nearest finite key at an end. A cubic
        spline's repaired key takes flat tangents. Each repaired output is
        warned about once, naming its animations, its channels and how many
        keys it lost. A channel with no finite value, or fewer than two finite
        key times, is dropped with a warning: there is nothing to give it. A
        finite key time out of order is left (it has no one right place;
        :meth:`gltf_to_fbx` refuses it by name). Float accessors only, the one
        kind that can hold a NaN; a sparse or interleaved one is left as it is.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.

        Returns:
            ``{"keys": n, "channels": n, "dropped": n}`` -- the key times and
            values repaired, the channels reading them, and the channels
            dropped.
        """
        return cls._fbx2gltf.fix_glb_nonfinite_keys(glb)

    @staticmethod
    def fbx_media_dirs(fbx_path: str) -> List[str]:
        """Where a file an FBX names loosely is looked for beside it.

        The FBX's own directory, a ``sourceimages`` folder inside it, and one
        beside it (the Maya project layout). A host that converts a STAGED
        copy passes the deliverable's own set as ``shadow_dirs``, so the
        search still reaches the folder the file ships to.

        Parameters:
            fbx_path: The FBX (or the path it will be delivered to).

        Returns:
            The three directories, nearest first.
        """
        return _Fbx2Gltf.fbx_media_dirs(fbx_path)

    @classmethod
    def fix_glb_tangents(cls, glb: GlbTarget) -> Dict[str, int]:
        """Point every shipped TANGENT the way its UVs run, and give a
        zero-length one a direction.

        FBX2glTF ships ``w = +1`` on every vertex, and three.js takes a shipped
        TANGENT over its own frame, so every mirrored UV shell rendered its
        normal map with green inverted; a DCC writes a zero tangent where it
        cannot orient one, which glTF forbids and three.js turns into NaN --
        see :class:`~pythontk.file_utils.mesh_convert.glb.tangents.GlbTangents`.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.

        Returns:
            ``{"primitives": n, "signs": n, "directions": n}`` -- primitives
            reading a rewritten TANGENT, vertices whose ``w`` was set, and
            vertices whose direction was rebuilt.
        """
        return cls._fbx2gltf.fix_glb_tangents(glb)

    @classmethod
    def restore_glb_skin_weights(cls, glb: GlbTarget, fbx: str) -> Dict[str, int]:
        """Give every skinned mesh the weights its FBX clusters hold.

        FBX2glTF merges identical vertices across the whole file and compares
        everything but the skin weights, so a duplicated rigged mesh whose
        chain runs another way ships the first mesh's weights read against its
        own joints -- see
        :class:`~pythontk.file_utils.mesh_convert.glb.skin_weights.GlbSkinWeights`.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.
            fbx: The FBX the GLB was converted from.

        Returns:
            ``{"meshes": n, "vertices": n, "ambiguous": n}`` -- meshes and
            vertices rewritten, and vertices left as shipped because their
            control point could not be told apart.
        """
        return cls._fbx2gltf.restore_glb_skin_weights(glb, fbx)

    @classmethod
    def restore_glb_rotations(
        cls, glb: GlbTarget, fbx: str, fps: Optional[float] = None
    ) -> Dict[str, int]:
        """Give each node scaled flat on an axis the rotation FBX2glTF dropped.

        A zero scale leaves the converter's matrix decomposition no rotation to
        recover, and it drops what it cannot say: the node's rest rotation
        and every rotation channel compared against it, or a take's channel
        when every frame of it is flat -- so the node plays unrotated while its
        FBX twin keeps the tilt. The FBX's own ``Lcl Rotation`` curves are read
        back and composed as the converter composes them (rotation order,
        pre/post rotation, the axis turn of a root child), on the time input
        the converter wrote for each take -- see
        :class:`~pythontk.file_utils.mesh_convert.glb.rotations.GlbRotations`.
        :meth:`fbx_to_glb` runs it on the converter's own output.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.
            fbx: The FBX the GLB was converted from.
            fps: The rate the converter baked at; :attr:`CONVERSION_BAKE_FPS`
                when not given.

        Returns:
            ``{"nodes": n, "channels": n}`` -- rest rotations and rotation
            channels written. Its FBX is read only when a node is flat at rest
            or at every key of a take, and lacks a rotation.
        """
        return cls._fbx2gltf.restore_glb_rotations(glb, fbx, fps)

    # Read beyond the facade (its tests, sibling modules): the part's own.
    @classmethod
    def _platform_exe_name(cls) -> str:
        return cls._fbx2gltf._platform_exe_name()

    @classmethod
    def _remove_glb_nodes(cls, gltf: Dict[str, Any], doomed: Set[int]) -> List[str]:
        return cls._fbx2gltf._remove_glb_nodes(gltf, doomed)

    # ---------------- _sidecar.py: the handoff block, the data_export channels

    HOST_PROPERTIES = _Sidecar.HOST_PROPERTIES
    DATA_EXPORT_NODE = _Sidecar.DATA_EXPORT_NODE

    @classmethod
    def strip_fbx_records(cls, gltf: dict) -> int:
        """Drop what the source FBX's records left in a converted glTF's nodes.

        FBX2glTF transcribes every user property into node extras
        (``extras.fromFBX.userProperties``; a native glTF export writes them
        at the top of the node's extras), so a GLB built from an FBX carried
        the FBX's own account of itself a second time: every channel of the
        ``data_export`` carrier and each baked object's ``lightmapInfo``
        marker. The build consumes them -- the materials stated, the
        lightmaps bound, the clips joined -- and states each in glTF's own
        terms (the materials, its note and the records), so what remains is
        a repeat, and a record of another file: the note it held describes
        the FBX. Run last, once every pass has read them.

        Removes every record of a carrier node and, from every other node,
        each stamp a record states whole
        (``_Sidecar.RESTATED_PROPERTIES``: the bake marker, a rig's
        ``articulatedRigData``), and the
        converter's own notes with them -- what a host
        writes on every node of its own accord (:attr:`HOST_PROPERTIES`) and
        FBX2glTF's flags beside the user properties and a material's
        ``fromFBX`` (its shading model and ``isTruePBR``): nothing reads them
        once the passes ran. Nothing private to a scene (``SceneRecords.
        private``) is left either: a native export writes a scene's own
        properties whole, the host's private carrier among them, and the
        folders of the machine it ran on with it. A user property the artist authored is content and stays, under
        ``fromFBX.userProperties`` as the converter wrote it, as does another
        program's extras. An extras object left empty goes, and so does a
        carrier node that holds no content (no mesh, camera, skin or child)
        (:meth:`_remove_glb_nodes`), but the scene's own where the document
        holds records: the file holds them on it (``SceneRecords.glb_dump``).

        Returns:
            How many of the file's objects changed -- nodes, a removed one
            included, meshes, scenes and materials.
        """
        return cls._sidecar.strip_fbx_records(gltf)

    @classmethod
    def finish_glb(
        cls,
        glb: GlbTarget,
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
        records: Optional[Mapping[str, str]] = None,
        marks: Iterable[str] = (),
    ) -> bool:
        """State a GLB as every deliverable states itself, whatever wrote it.

        What the FBX route's build does at its end, for a GLB a host's own
        exporter wrote (blendertk's ``LightmapWebExport``), run once the file
        is: each block of ours it left in its first scene's extras -- where a
        native exporter puts a scene's custom properties, as JSON text --
        moves to the root's as an object (:meth:`_lift_scene_blocks`); the
        handoff its carrier's ``handoff`` record implies is embedded and named
        against those blocks (:meth:`_fbx_handoff`); each entry that says where
        its node is points at it by an id the node carries (:class:`RecordIds`);
        and the records leave its nodes, and what is private to the scene the file
        (:meth:`strip_fbx_records`). A file whose carrier holds no
        handoff record gets none -- a raw export claims no approved scene.
        Idempotent.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            rendering: The export's choices over the lighting recipe, laid
                over the record's.
            records: What the write composed (``ExportSnapshot.written``, each
                key with its text): the file states these and no other,
                whatever the scene's carriers held when it was written. ``None``
                keeps what the file holds.
            marks: The properties to take out of everything the file holds, a
                material or a mesh as a node: the writing host's own notes on it.

        Returns:
            Whether the file changed.
        """
        return cls._sidecar.finish_glb(glb, rendering, records, marks)

    @classmethod
    def embed_glb_handoff(cls, edit: "GlbEdit", handoff: Mapping[str, Any]) -> None:
        """Write *handoff* (``HandoffRecord.block("glb", ...)``) as the open GLB's
        note, at its head (``asset.extras.handoff``), name the records the file
        carries in it (:meth:`_finish_glb_handoff`), and stamp this pipeline in
        ``asset.generator``.

        Parameters:
            edit: The open session; marked dirty.
            handoff: The block. A copy is written: the caller's stays theirs.
        """
        return cls._sidecar.embed_glb_handoff(edit, handoff)

    @classmethod
    def drop_records(cls, path: str) -> List[str]:
        """Take the scene's records out of a finished FBX or GLB, in place:
        the ``data_export`` node (every module's with it) and the files only a
        record names, the note then saying they were left out. What the file
        states in its own terms -- its materials, takes, sounds -- is as it
        was: what a Scene Exporter run with the data node off delivers. A USD
        delivery is written so (``UsdDelivery.package``'s *plain*).

        Returns:
            The keys of the records dropped, sorted; a file holding no such
            node is left as it is.
        """
        return cls._sidecar.drop_records(path)

    @classmethod
    def read_glb_handoff(cls, glb: GlbTarget) -> Optional[Dict[str, Any]]:
        """The note a GLB carries (``HandoffRecord.glb_note``: at its head,
        ``asset.extras.handoff``, else at the root of a file written before),
        or ``None``.

        What a downstream tool (or a test) calls to get the file's account of
        itself back out with no side files. Reads only the JSON chunk; the
        geometry is never touched.
        """
        return cls._sidecar.read_glb_handoff(glb)

    @classmethod
    def verify_glb(
        cls, glb: GlbTarget, *, described: Optional[Iterable[str]] = None
    ) -> Dict[str, Any]:
        """Check a delivered GLB against what it says of itself.

        The reader a *recipient* runs: read-only and side-file-free, so one on
        another machine, in another DCC, or holding nothing but the ``.glb``
        can run it, and it can never be what damages the asset it inspects.

        Decodes one channel of each ORM image (see
        :meth:`suspect_orm_materials`); everything else reads the JSON chunk.
        That cost is deliberate here and nowhere else -- this is an explicit
        recipient-side call, not an export step.

        Parameters:
            glb: The GLB, a path or an open session.
            described: What the build knows and the file no longer says: the
                materials whose metal / roughness packing this pipeline wrote
                (the ``materials`` record's, which the GLB's materials are),
                exempt from the ORM finding (:meth:`suspect_orm_materials`).
                ``None``: the file alone is judged.

        Returns:
            A report dict, always carrying ``ok`` (bool), ``problems`` (the
            findings that made ``ok`` False) and ``notes`` (observations that
            did not), plus what was inspected: ``handoff`` (``version`` and
            ``source`` of its note, ``HandoffRecord.glb_note``, or ``None``), ``orm`` (per
            :meth:`suspect_orm_materials`, when it found a destructive
            packing), ``animation`` (clip counts, rate and default clip, when
            the file carries that block), ``extensions`` (``required`` /
            ``used`` -- what a reader must SUPPORT to open the file at all),
            ``lightmap`` and ``generator``. ``problems`` and ``ok`` are kept
            strictly in step: an empty ``problems`` always means ``ok``. A GLB
            with no handoff is reported, not raised -- an asset from another
            producer is a legitimate thing to point this at.
        """
        return cls._sidecar.verify_glb(glb, described=described)

    @classmethod
    def data_export_channel(cls, gltf: dict, key: str) -> Optional[Any]:
        """Decoded value of one ``data_export`` channel in a parsed glTF, or ``None``.

        Every in-band metadata system publishes onto the same carrier -- the
        lightmap manifest, the shot definitions, the take list, the audio cues
        -- so reading one is the same puzzle every time, and the puzzle is the
        two on-disk SHAPES, not the channel. Hand-rolled per channel, the second
        copy is the one that probes only the nested shape and turns its whole
        feature into a silent no-op on a natively exported GLB.

        Read off a parsed glTF so an applier can read from the session it is
        ALREADY holding -- a second ``open_glb`` on the path
        would re-read and re-parse the file, which is exactly what
        :class:`GlbEdit` exists to avoid.

        Returns whatever the channel decodes to (the producers publish JSON, so
        in practice a dict or a list); a caller wanting one shape checks. An
        unparsable channel is warned and read as absent -- a half-decoded
        manifest is worse than none.
        """
        return cls._sidecar.data_export_channel(gltf, key)

    @classmethod
    def glb_record(
        cls,
        gltf: dict,
        item: Union[RecordSpec, str],
        *,
        say: Union[bool, Callable[[str], Any]] = True,
        reader: str = "pythontk",
        shape: bool = True,
        carrier: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """The record *item* a parsed glTF document carries, where a reader
        reads it, else ``None`` -- the one read of a record in a glTF document.

        The document's own copy first -- its root ``extras``, under the
        record's key, where an edit session holds the file's (``GlbEdit.read``
        lifts each off its ``data_export`` node: a record a GLB carries as it
        stands, ``RecordSpec.glb_verbatim``) -- else -- with *carrier* -- its
        carrier's (a converter's, before the carry, the
        :meth:`data_export_channel` precedence). Every pass that applies a
        record reads it here. Each copy is
        held by ``SceneRecords.accepted``: another version, text that is not
        JSON or (with *shape*) a shape the declaration refuses is refused,
        and said once -- the carrier's refusal where it holds a copy, else the
        root's. Text at the root is no record (a GLB carries the record
        itself there), and neither is the text ``null`` on a carrier.

        Parameters:
            gltf: The parsed document.
            item: The record's declaration, or its key.
            say: Where a refusal is said: ``True`` warns it through the
                ``pythontk.file_utils.mesh_convert._sidecar`` logger (once
                in a conversion, however many passes read the record),
                ``False`` says nothing (a read the pass that applies the
                record has said already), a callable is handed the sentence
                (a reader that reports it elsewhere: a list of issues).
            reader: The package reading it, named in a newer record's cure.
            shape: As ``SceneRecords.accepted``'s: ``False`` holds the
                version alone, for a reader that reads the fields it finds.
            carrier: Whether a converted carrier's copy is read where the
                root holds none a reader reads -- a build's passes read the
                FBX's records so, before the carry. ``False`` reads what a
                viewer of the GLB reads, the root alone: what a verifier holds
                a file to.

        Returns:
            The record, or ``None``. The root's copy is the document's own
            object, so a pass that edits it edits the document; the carrier's
            is parsed from its text.
        """
        return cls._sidecar.glb_record(
            gltf, item, say=say, reader=reader, shape=shape, carrier=carrier
        )

    @classmethod
    def overlay_data_export(cls, gltf: dict, channels: Dict[str, Any]) -> List[str]:
        """Replace ``data_export`` channels in a parsed glTF, ahead of every reader.

        The in-band channels are the passes' only input -- the gate, the fades,
        the clips all read "out of the deliverable itself" -- which is what
        makes them self-feeding, and also what left a build no way to show
        anything but the scene as exported. An overlay is that way: a caller
        states a channel for THIS build (a preview of an effect at a panel's
        settings, say), the passes read it exactly as if the FBX had carried
        it, and nothing upstream -- the scene, the exported file -- is touched.

        Each named channel is removed from every node in BOTH on-disk shapes
        :meth:`data_export_channel` reads (a file may carry several carriers,
        one per referenced module, and the build's channel is the only one a
        reader may meet: a module's copy left behind would answer for it),
        then written once as top-level node extras of the scene's own carrier
        (made at the root when the file has none). ``None`` clears a channel:
        absent, not empty, on every carrier, so no reader reads one.

        Parameters:
            gltf: The parsed glTF, edited in place.
            channels: ``{channel key: decoded value or None}``.

        Returns:
            The channel keys that changed, sorted; the caller marks its edit
            session dirty when this is non-empty.
        """
        return cls._sidecar.overlay_data_export(gltf, channels)

    # Read beyond the facade (its tests, sibling modules): the part's own.
    @classmethod
    def _lift_scene_blocks(cls, gltf: dict) -> bool:
        return cls._sidecar._lift_scene_blocks(gltf)

    @classmethod
    def _write_glb_handoff(cls, edit: "GlbEdit", handoff: Mapping[str, Any]) -> None:
        return cls._sidecar._write_glb_handoff(edit, handoff)

    @classmethod
    def _finish_glb_handoff(
        cls,
        edit: "GlbEdit",
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> bool:
        return cls._sidecar._finish_glb_handoff(edit, rendering)

    _requirement_note = staticmethod(_Sidecar._requirement_note)

    @classmethod
    def _carry_glb_records(cls, gltf: dict, skip: Iterable[str] = ()) -> List[str]:
        return cls._sidecar._carry_glb_records(gltf, skip)

    # ------------------ _lightmaps.py: a host's bake, carried for the web viewer

    LIGHTMAP_INFO_KEY = _Lightmaps.LIGHTMAP_INFO_KEY

    @classmethod
    def lightmap_manifest_coverage(cls, glb: GlbTarget) -> Dict[str, List[str]]:
        """Split a GLB's bake manifest by whether this GLB actually carries each object.

        The manifest is a **scene** record -- the bake commits to the scene, and
        every export of any subset of it carries the whole thing -- so the
        manifest's length is not the number of objects a given deliverable was
        supposed to light. Reading it as one makes a selection export report
        every unselected object as unlit, which is a false alarm raised
        precisely when the deliverable is correct.

        Returns ``{"present", "absent"}`` name lists -- one item per ENTRY, so a
        name two objects share is listed once per object -- where *present* has
        its mesh in this GLB, by the id the mesh's node carries, and *absent*
        has none. Over the record the file carries: the file's own once
        carried, the converter's copy before.
        """
        return cls._lightmaps.lightmap_manifest_coverage(glb)

    @staticmethod
    def lightmap_report(
        coverage: Dict[str, List[str]], bound: Sequence[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """``{"expected", "bound", "unbound", "out_of_scope"}`` for one bind.

        *coverage* is :meth:`lightmap_manifest_coverage` (only the record can
        say what was wanted), *bound* what :meth:`apply_glb_lightmaps`
        returned. Scoped to
        this GLB: the bake manifest is a SCENE record every export carries
        whole, and counting it against a selection reported every unselected
        object as unlit. ``out_of_scope`` is kept rather than dropped: "3 of 3
        lit" over a 50-object scene is only reassuring once you can see the
        other 47 were never in the export.
        """
        return _Lightmaps.lightmap_report(coverage, bound)

    @classmethod
    def lit_nodes(cls, gltf: Dict[str, Any]) -> Dict[int, Dict[str, Any]]:
        """``{node index: entry}``: the mesh nodes a GLB's ``lightmaps`` record
        lights in this file.

        Each node carrying the id of a record's entry (``RecordIds.find``) whose map the file carries as the
        bufferView of its name (``SceneRecords.GLB_MEDIA``): what a reader
        binds. The record read is the file's own (:meth:`glb_record`), else
        the converter's copy, in the current schema only.

        Parameters:
            gltf: A parsed glTF document.

        Returns:
            Each lit node's index and the record entry lighting it; empty for a
            file without a record or with nothing of its in this file.
        """
        return cls._lightmaps.lit_nodes(gltf)

    #: How a GLB build names the lights its format cannot state, once per
    #: file (``{names}``): :meth:`fbx_to_glb` in its report, else its log.
    LIGHTS_LEFT_OUT = _Lights.LEFT_OUT
    #: How a delivered FBX states a light, in one statement.
    FBX_LIGHT_CONVENTION = _Lights.FBX_CONVENTION

    @classmethod
    def state_glb_lights(cls, glb: GlbTarget, fbx: str) -> List[str]:
        """Make the lights of a GLB converted from the FBX *fbx* glTF's own,
        and name the FBX's lights glTF cannot state.

        A light is stated once (``ptk.LightStatement``) and each format's
        writer converts from it, as each converts a length to its file's
        unit: an FBX by :attr:`FBX_LIGHT_CONVENTION`, a GLB in
        ``KHR_lights_punctual``'s lux and candela. The FBX converter copies
        an FBX light's numbers as they are, so this pass converts them: a
        point's or a spot's intensity by the FBX's unit, a spot's whole cone
        angles to half angles, and the light onto a child of its node
        (``<node>_light``) turned from the FBX's -Y to glTF's -Z, the node
        itself untouched. Run once, on the converter's output
        (:meth:`fbx_to_glb` does).

        Parameters:
            glb: The GLB, a path or an open edit.
            fbx: The binary FBX it was converted from; read only when it or
                the GLB holds a light.

        Returns:
            The names of the FBX's lights with a surface (an area light)
            and of negative intensity, which no GLB carries (the second
            taken out of it): said by the caller, once per file
            (:attr:`LIGHTS_LEFT_OUT`).
        """
        return cls._lights.state_glb_lights(glb, fbx)

    @classmethod
    def state_written_glb_lights(
        cls,
        glb: GlbTarget,
        entries: Sequence[Mapping[str, Any]],
        meters_per_unit: float = 1.0,
        logger: Optional[logging.Logger] = None,
    ) -> Dict[str, List[str]]:
        """Set each light of a GLB a host's own glTF writer wrote from its
        statement, so it holds the light the GLB converted from the FBX of
        the same scene holds (:meth:`state_glb_lights`). Run on the written
        file, before anything reads it; the scene is not touched.

        Such a writer puts each light on its own node, turned so its -Z is
        the light's, in its own numbers (measured 2026-12-08 on one host's: by
        default 683 times the statement's candela and lux, a color
        temperature unfolded past glTF's range, a spot with no soft edge at
        an inner angle equal to its outer one). So each light becomes its
        statement's punctual light (``ptk.LightStatement.punctual``) on a
        ``<node>_light`` child turned to glTF's -Z, as every delivery's GLB
        holds one: the node's own frame is turned to shine along its -Y, as an
        FBX's light node does, its children, rest pose and keys turned back so
        nothing moves (a cubic spline's tangents with its values). A spot's
        inner angle stays its writer's where the statement leaves the edge to
        the host, as in an FBX. What the statement does not state (a range)
        is not kept, and the light is named, as :meth:`gltf_to_fbx` names it.

        A node a statement joins holds its writer's light, whatever it is
        named; nodes sharing the statement's name are one name, each stated.
        All or nothing per light: a light with a surface or one that takes
        light away (glTF states neither), a light no statement joins, and
        one whose node cannot be turned without moving what it holds or
        plays (a mesh on it, a pointer channel into it or a child, keys that
        are not floats) ships no light, never its writer's numbers, and is
        named once, by its reason; a value its writer animated is stated at
        rest, and named. A light no statement joins on its node's own
        ``<node>_light`` child (this pass's, or an FBX-built GLB's) is passed
        over unsaid, so a second run changes nothing.

        Parameters:
            glb: The GLB, a path or an open edit.
            entries: ``ptk.LightTransfer.entry`` per light: its node's path,
                root to node, and its statement. A hidden light ships none.
            meters_per_unit: The meters one of the file's lengths is: 1 by
                glTF's definition, the scene's unit for a writer that writes a
                scene unit as a meter whatever it is. A point's or a spot's
                candela are divided by its square, so it lights the file's
                geometry as the statement lights the scene.
            logger: Where each light left out, stated at rest or stated
                with no range is named, one line a reason; this package's
                otherwise.

        Returns:
            ``{"stated", "left_out", "animated"}``: the names of the nodes
            whose light was stated; of those that ship none, by reason
            (``_Lights.WRITTEN_LEFT``'s order); and of those stated at rest.

        Raises:
            ValueError: A light's keys must be turned and the file's buffer
                is external; the GLB is left as it was.
        """
        return cls._lights.state_written_glb_lights(glb, entries, meters_per_unit, logger)

    @classmethod
    def state_fbx_lights(
        cls,
        fbx: str,
        entries: Sequence[Mapping[str, Any]],
        logger: Optional[logging.Logger] = None,
        refused: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> Dict[str, List[str]]:
        """Set each light of a written FBX from its statement, by
        :attr:`FBX_LIGHT_CONVENTION`, so every reader of the file and the GLB
        converted from it (:meth:`state_glb_lights`) show the light the USD of
        the same scene states. Run on the written file, before anything reads
        it; the scene is not touched.

        For a host whose FBX writer does not follow the convention, in whole
        or in part (measured 2026-12-08: one host's writer states a point
        light as its watts times 100, which a reader that takes the file's
        unit into account shows about 800 times too dim on a centimeter
        file; another's states a plain light's intensity by it, but ignores
        a renderer's exposure and color temperature and writes no ``Color``
        or ``DecayType`` row). A spot's inner angle is set only where the
        statement states its edge (``shaping:cone:softness``).

        Parameters:
            fbx: The binary FBX, rewritten in place.
            entries: ``ptk.LightTransfer.entry`` per light: its node's path
                in the file, root to node, and its statement. A hidden light
                is left as written.
            logger: Where each light left as written is named, once a
                reason; this package's otherwise.
            refused: The lights the host states nothing of, ``{name: why}``
                (sentences): each the file holds keeps its writer's numbers,
                and is named with why.

        Returns:
            ``{"stated", "unstated", "ambiguous", "animated"}`` -- the lights
            set, each by its path (``"|grp|Lamp"``); those left as written
            because their statement has no punctual form (a light with a
            surface: an FBX states no unit for one); those that join no
            light because several of the file's hold their path or else
            their name, which are left as written (a tie is never guessed);
            and those left as written because the file animates them
            (``FbxMedia.state_lights``). A file that is no binary FBX (an
            ASCII write) is left alone.
        """
        return cls._lights.state_fbx_lights(fbx, entries, logger, refused)

    @classmethod
    def fbx_light_values(
        cls, light: Mapping[str, Any], meters_per_unit: float, shadows: bool = True
    ) -> Dict[str, Any]:
        """The FBX properties of a punctual light on a file whose length unit
        is *meters_per_unit* (:attr:`FBX_LIGHT_CONVENTION`).

        Parameters:
            light: A punctual light (``ptk.LightStatement.punctual``).
            meters_per_unit: The file's length unit in meters (a centimeter
                file: 0.01).
            shadows: Whether it casts shadows.

        Returns:
            ``LightType``, ``Color``, ``Intensity``, ``DecayType`` and
            ``CastShadows``; a spot's ``InnerAngle`` and ``OuterAngle`` too.
        """
        return cls._lights.fbx_values(light, meters_per_unit, shadows)

    @classmethod
    def strip_glb_baked_lights(cls, glb: GlbTarget) -> List[str]:
        """Drop every ``KHR_lights_punctual`` light from a GLB, the channels
        animating them with them; the nodes stay.

        A caller's own choice, never a conversion's: a file carries the
        lights it was exported with (:meth:`state_glb_lights`), and an export
        that wants none exports none. A reader that lights a baked scene by
        its lightmaps leaves the file's own lights off over the bake (the
        WebXR viewer does), so a light that ships beside its bake is not
        counted twice.

        Returns:
            The names of the nodes that carried a light, in file order.
        """
        return cls._lightmaps.strip_glb_baked_lights(glb)

    @classmethod
    def embed_glb_sounds(
        cls,
        glb: GlbTarget,
        fbx: Optional[str] = None,
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
    ) -> Dict[str, Any]:
        """Carry the sounds a GLB's ``audio`` record's cues play inside it,
        each as the bufferView named by its file (``SceneRecords.GLB_MEDIA``),
        and state the record's ``media`` from the bytes carried, as the FBX
        and the USD of the same scene do (``_Media.embed_sounds``). Each is
        taken from the FBX *fbx* embeds, else from the host's *track_files*
        (``AudioUtils.track_files``). A GLB with no such record is left as it
        is.

        Returns:
            ``{"carried": [...], "missing": [...]}``: the sounds now in the
            file, and those no source held (warned).
        """
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        with TempArtifacts("glb_sounds", policy="scoped") as store, cls.open_glb(glb) as edit:
            return cls._media.embed_sounds(edit, fbx, track_files, store.dir_path())

    @classmethod
    def apply_glb_lightmaps(
        cls,
        glb: GlbTarget,
        search_dirs: Sequence[str] = (),
        *,
        percentile: Optional[float] = None,
        hdr_codec: Any = None,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Carry a host DCC's committed bake into a GLB for the web viewer.

        The GLB consumer half of the scene-state contract: the bake commits to
        the *scene* (per-shape markers -> the ``lightmaps`` record on the FBX
        ``data_export`` carrier), and this reads that record back **out of the
        GLB itself** (:meth:`glb_record`; a native export's, gathered by
        :meth:`finish_glb`, is read there). One layout, two containers: the
        record rides the ``data_export`` node as it stands, and every file it
        names rides as the bufferView named by that file
        (``SceneRecords.GLB_MEDIA``) -- each map an entry of this file
        reads, in the web encoding (:meth:`ImgUtils.encode_hdr_for_web`: 8-bit
        sRGB PNG whose decoded texels times ``extras.scale`` are the map), the
        probe and its highlight copies as OpenEXR. No material is bound and
        none is cloned: a reader resolves each entry to its node and binds the
        map on its second UV set (the WebXR viewer, on a material copy of its
        own made at load).

        A GLB with no record is a clean no-op, which is what makes it safe to
        run unconditionally after every conversion. An entry lights each mesh
        that carries its id (``RecordIds.find``). Every miss is loud: a
        primitive without ``TEXCOORD_1`` (the FBX was exported without the
        second UV set) and a map that cannot be found or encoded are each
        warned, and a map no entry of this file reads does not ride. An entry
        with no node in the file (a selection export of a scene-wide record) is
        out of scope, counted once.

        **The bake's reflection probe rides along**, when anything here is lit
        -- placed in meters, as the record states every length. Given the
        export's *lights* and a probe not drawn yet, the lights are drawn
        into it and into its complete copies on this file's geometry
        (:meth:`embed_fbx_highlight_probes`' drawing), and the record names
        the drawn files and the probe as captured beside them: the GLB and
        its FBX twin carry the same probe. A second pass adds nothing; a GLB
        built from a finished FBX rides the files its record names.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            search_dirs: Directories to find the record's files in, in priority
                order -- the host's own answer to where its maps live (a DCC's
                ``LightmapRecords.search_dirs``) -- before the GLB's directory.
            lights: The export's lights, as :meth:`drawn_lights` takes them;
                ``None`` draws none.
            percentile: Divide each map by this percentile of its lit values
                instead of its capped peak (see
                :meth:`ImgUtils.encode_hdr_pixels_for_web`).
            hdr_codec: What encodes the float images: an object with
                :class:`ImgUtils`' two HDR encoders --
                ``encode_hdr_for_web(path, percentile) -> (png_bytes, scale)``
                for each lightmap and ``encode_hdr_exr(path) -> bytes``
                for the probe. ``None`` is :class:`ImgUtils`, whose only
                float-image codec is cv2; a host whose Python has none
                (Blender's) hands its own image writer
                (blendertk's ``LightmapWebExport``).

        Returns:
            One record per (entry, node) binding: ``{"object", "map", "scale",
            "scaleOffset", "entry"}`` -- ``entry`` is the record entry's index,
            which tells apart objects that share a name. Empty when there was
            no record or nothing of it is in this file.
        """
        return cls._lightmaps.apply_glb_lightmaps(
            glb, search_dirs, percentile=percentile, hdr_codec=hdr_codec, lights=lights
        )

    # ---------------- _highlights.py: the bake's lights in its probe and its copies

    HIGHLIGHT_ROUGHNESS = _Highlights.HIGHLIGHT_ROUGHNESS
    HIGHLIGHT_MAX_COPIES = _Highlights.HIGHLIGHT_MAX_COPIES
    HIGHLIGHT_MAX_LIGHTS = _Highlights.HIGHLIGHT_MAX_LIGHTS
    HIGHLIGHT_SAMPLES_PER_M2 = _Highlights.HIGHLIGHT_SAMPLES_PER_M2
    HIGHLIGHT_MIN_SAMPLES = _Highlights.HIGHLIGHT_MIN_SAMPLES
    _HIGHLIGHT_MAX_SAMPLES = _Highlights._HIGHLIGHT_MAX_SAMPLES
    HIGHLIGHT_MIN_ANGLE = _Highlights.HIGHLIGHT_MIN_ANGLE
    HIGHLIGHT_SUPERSAMPLE = _Highlights.HIGHLIGHT_SUPERSAMPLE
    HIGHLIGHT_EYE_NODE = _Highlights.HIGHLIGHT_EYE_NODE
    HIGHLIGHT_PROBE_NAME = _Highlights.HIGHLIGHT_PROBE_NAME
    HIGHLIGHT_ENVIRONMENT_NAME = _Highlights.HIGHLIGHT_ENVIRONMENT_NAME
    HIGHLIGHT_COPY_NAME = _Highlights.HIGHLIGHT_COPY_NAME

    @classmethod
    def highlight_probe_layers(
        cls,
        glb,
        lights: Optional[Sequence[Dict[str, Any]]],
        probe: Optional[Dict[str, Any]] = None,
        width: Optional[int] = None,
        baked: Optional[Sequence[str]] = None,
        eye: Optional[Sequence[float]] = None,
        *,
        record: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """The probe's highlight layers: for each receiver group, the lights it is shown.

        Each layer is what its group's complete copy adds to the probe as
        captured (radiance in the probe's own units, the three.js equirect
        layout -- top row +Y): the bake's lights, each drawn where box
        projection shows it true for that group and scaled so the light it
        gives the group's surfaces is the light's own (see the module). A
        delivery's copies are the probe plus these, and its probe the probe
        plus the first layer, the capture point's own (receivers ``"probe"``)
        -- what every receiver in no copy reads
        (:meth:`embed_fbx_highlight_probes`).

        Parameters:
            glb: ``.glb`` path or an open :class:`GlbEdit`: the geometry the
                groups are read from (model space, meters), and -- unless given
                -- its ``lightmaps`` record's probe (in meters) and the
                materials its lightmapped nodes wear.
            lights: The lights in the drawn form, meters (:meth:`lights_in_metres`,
                applied here too: a light it leaves out is left out;
                :meth:`drawn_lights` makes an export's).
            probe: ``{"position", "box"}`` (meters; ``box`` ``{min, max}`` or
                ``None`` for a probe read as distant); default the file's.
            width: The probe's width in texels (the interior's copy is drawn
                at it, an unbaked object's at half); default 1024.
            baked: Material names that carry a lightmap; default the file's
                record, by receiver as a delivery groups them (a lightmapped
                node by its material, map and rect, an unbaked one by its
                material).
            eye: Where the room is seen from; default the start camera's node
                (:attr:`HIGHLIGHT_EYE_NODE`), else the probe's position.
            record: The file's ``lightmaps`` record as the caller has read it
                (``{}`` for none), so a caller that reads it once -- and says
                once why it refuses one (``LookCapture``) -- is not read
                again; default: read here (:meth:`glb_record`, its version
                held).

        Returns:
            ``[{"materials", "objects", "nodes", "receivers", "image"}]`` --
            ``receivers`` ``"probe"`` (the capture point's layer, first,
            reading no copy: no materials or objects), ``"interior"`` or
            ``"unbaked"``; ``materials`` the group's material names,
            ``objects`` the mesh nodes reading its copy as the record names
            them (``{"name", "hierarchy"}``), ``nodes`` their indices; ``image`` an ``(h, w, 3)``
            float32 array. Empty when there is nothing to light.
        """
        return cls._highlights.highlight_probe_layers(
            glb, lights, probe, width, baked, eye, record=record
        )

    @classmethod
    def lights_in_metres(
        cls,
        lights: Optional[Sequence[Dict[str, Any]]],
        unit_scale: Optional[float] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Lights in the form the highlight pass draws, in meters, or ``None``.

        The form (:meth:`drawn_lights`' output, and a look capture's): ``{"name",
        "type", "position", "color", "intensity"}`` -- ``type`` ``point``,
        ``spot``, ``rect`` or ``disk``; a point or spot light's radiant
        intensity, a rect's or disk's radiance -- with a spot's
        ``direction``, ``angle`` (half angle, radians) and ``penumbra``, a
        rect's ``direction``, ``right``, ``width`` and ``height``, a disk's
        ``direction`` and ``radius``, and a sphere's ``radius``. Lights given
        in another unit carry its meters per unit as ``unit_scale`` beside
        each (a host's ``specular_lights``), else *unit_scale*, else meters: a
        radiant intensity scales by it squared, a radiance not at all. One
        without a position, a type or a positive intensity is left out -- a
        field that is no number leaves its light out, never the pass.
        Idempotent on its own output.
        """
        return cls._highlights.lights_in_metres(lights, unit_scale)

    @classmethod
    def drawn_lights(
        cls, lights: Optional[Sequence[Mapping[str, Any]]]
    ) -> Optional[List[Dict[str, Any]]]:
        """An export's lights as the highlight pass draws them, or ``None`` for none.

        The pass's one input (``lights=`` on :meth:`finish_fbx_deliverable`,
        :meth:`embed_fbx_highlight_probes`, :meth:`apply_glb_lightmaps` and
        :meth:`fbx_to_glb`): each light ``{"name", "light", "matrix"}`` --
        its :class:`~pythontk.LightStatement` (UsdLux's terms, world sizes in
        meters) and its node's world matrix in the frame (meters, +Y up), 16
        floats or 4 rows, row vectors: an axis a row, the position last; its
        local -Z the way it shines, a rect's width along its local X. Drawn as
        UsdLux defines it (a SphereLight a point or, coned under 90 degrees, a
        spot; a RectLight or DiskLight a surface); a DistantLight or
        CylinderLight, a light that emits nothing, and an entry that is no
        statement placed by a matrix are left out and named (INFO).

        Returns:
            :meth:`lights_in_metres`' form, in the order given.
        """
        return cls._highlights.drawn_lights(lights)

    @classmethod
    def embed_fbx_highlight_probes(
        cls,
        fbx: str,
        glb: Optional[str] = None,
        *,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
        search_dirs: Sequence[str] = (),
        logger: Optional[logging.Logger] = None,
    ) -> List[str]:
        """Draw the export's lights into an FBX deliverable's probe and its copies.

        The deliverable-time highlight pass (lightmaps v4). Its record's probe
        becomes the probe with *lights* drawn in as its capture point sees
        them -- a reader that ignores the copies still sees each light's
        highlight -- under :attr:`HIGHLIGHT_PROBE_NAME`, the probe as captured
        named beside it (``probe.environment``,
        :attr:`HIGHLIGHT_ENVIRONMENT_NAME`); and each group of receivers gets
        a COMPLETE copy, the probe with the lights drawn where box projection
        shows them true for that group, used in the probe's place at its own
        size, under :attr:`HIGHLIGHT_COPY_NAME` (:meth:`highlight_probe_layers`;
        the module). Each goes inside the FBX as its OpenEXR bytes, under its
        file name, and the record names them: ``probe.map``,
        ``probe.environment`` and ``probe.highlights: [{"map", "objects":
        [{"name", "hierarchy"}]}]``. An engine binds a renderer, not a
        material, so each mesh node is listed under the one copy holding most
        of its triangles. The groups are read from *glb* -- the GLB this
        export built from *fbx* -- or, without one, a GLB built here the same
        way (:meth:`fbx_to_glb`) from *fbx* without its takes
        (:meth:`_fbx_static_scene`) less its lightmap pass; the probe image
        from *search_dirs*, then the FBX's own folder. A GLB this export built
        with the same lights draws the same files (:meth:`apply_glb_lightmaps`).

        Run on a freshly written FBX: a name the file already embeds keeps its
        bytes (:meth:`FbxMedia.embed`). A no-op without lights (the record is
        not read), on a file whose record has no probe, or whose probe is
        drawn already. Never the deliverable's cost: a failure is warned and
        the file stays as written.

        Parameters:
            fbx: The FBX deliverable, rewritten in place.
            glb: A GLB built from *fbx*; ``None`` builds one (FBX2glTF must be
                installed: none is downloaded for this).
            lights: The export's lights, as :meth:`drawn_lights` takes them.
            search_dirs: Where the bake's probe image is.
            logger: Where the outcome is said; the ``_highlights`` module's
                logger otherwise.

        Returns:
            The file names the pass embedded, in the record's order -- the
            lit probe, the environment, then each copy; empty when none
            shipped.
        """
        return cls._highlights.embed_fbx_highlight_probes(
            fbx, glb, lights=lights, search_dirs=search_dirs, logger=logger
        )

    @classmethod
    def usd_highlight_probes(
        cls,
        usd_path: str,
        record: Any,
        *,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
        search_dirs: Sequence[str] = (),
        logger: Optional[logging.Logger] = None,
    ) -> Optional[Dict[str, Any]]:
        """Draw the export's lights into the probe a USD delivery ships, and
        its copies: the files :meth:`embed_fbx_highlight_probes` puts in an
        FBX of the same scene, for the stage at *usd_path* at rest. Nothing is
        written: the package takes them in as it is made
        (``UsdDelivery.package``'s ``highlights``).

        Parameters:
            usd_path: The layer the host's exporter wrote.
            record: Its ``lightmaps`` record, each object named as the layer
                names its prim.
            lights: The export's lights, as :meth:`drawn_lights` takes them.
            search_dirs: Where the bake's probe image is; the layer's own
                folder after them.
            logger: Where the outcome is said; the ``_highlights`` module's
                logger otherwise.

        Returns:
            ``{"record", "files", "lights"}``: the record naming the files,
            ``[(name, OpenEXR bytes)]`` (the lit probe, the environment, then
            each copy) and how many lights were drawn. ``None`` with no light
            to draw, for a record with no placed probe or one drawn already,
            and for a failure, which is warned: never the delivery's cost.
        """
        return cls._highlights.usd_highlight_probes(
            usd_path, record, lights=lights, search_dirs=search_dirs, logger=logger
        )

    # Read beyond the facade (its tests, sibling modules): the part's own.
    _fbx_static_scene = staticmethod(_Highlights._fbx_static_scene)
    _probe_place = staticmethod(_Highlights._probe_place)

    @classmethod
    def _highlight_receivers(
        cls,
        gltf: Dict[str, Any],
        materials: Sequence[set],
        keys: Optional[Mapping[Tuple[int, int], Any]] = None,
    ) -> List[Dict[int, Dict[str, Any]]]:
        return cls._highlights._highlight_receivers(gltf, materials, keys)

    @classmethod
    def _highlight_eye(cls, edit) -> Optional[List[float]]:
        return cls._highlights._highlight_eye(edit)

    @classmethod
    def _highlight_meshes(cls, edit) -> List[Dict[str, Any]]:
        return cls._highlights._highlight_meshes(edit)

    @classmethod
    def _highlight_samples(
        cls, meshes: Sequence[Dict[str, Any]], seed: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        return cls._highlights._highlight_samples(meshes, seed)

    @classmethod
    def _highlight_groups(
        cls,
        meshes: Sequence[Dict[str, Any]],
        baked: set,
        lo: Optional[np.ndarray],
        hi: Optional[np.ndarray],
    ) -> List[Dict[str, Any]]:
        return cls._highlights._highlight_groups(meshes, baked, lo, hi)

    _box_exit = staticmethod(_Highlights._box_exit)

    @classmethod
    def _highlight_placement(cls, light, points, normals, eye, lo, hi, irradiance):
        return cls._highlights._highlight_placement(
            light, points, normals, eye, lo, hi, irradiance
        )

    @classmethod
    def _highlight_layer(cls, lights, focal, scales, C, lo, hi, width):
        return cls._highlights._highlight_layer(lights, focal, scales, C, lo, hi, width)

    @classmethod
    def _proxy_radius(cls, light, F, C, lo, hi, width) -> float:
        return cls._highlights._proxy_radius(light, F, C, lo, hi, width)

    # ------------- _shadow_rigs.py: the shadows record and the files it names

    @classmethod
    def apply_glb_shadows(
        cls, glb: GlbTarget, *, search_dirs: Sequence[str] = (), own_dirs: Sequence[str] = ()
    ) -> Optional[Dict[str, Any]]:
        """Carry a scene's ``shadows`` record into a GLB, and every file it names.

        The GLB half of the shadow-rig contract (``pythontk/docs/
        reference/formats/shadow_planes.md``). One layout, two containers:
        the DCC rigs publish ``shadows`` on the ``data_export`` carrier -- per
        plane its node, source and contact names, its horizon map, the
        projection model's constants, its fade's terms and its projected
        silhouette (an extension) -- and the GLB carries that record as it
        stands, on its ``data_export`` node under its key (``RecordSpec.
        glb_verbatim``), and every file it names -- each plane's
        ``horizon.texture``, ``silhouette.texture`` and
        ``silhouette.atlas.texture`` -- as the bufferView named by that file
        (``SceneRecords.GLB_MEDIA``), its bytes as they are (a horizon map is
        data, never decoded or re-encoded), through the writer the lightmaps
        ride by. Nothing is bound by index, and no glTF image, texture or
        sampler is made: a reader resolves each plane, its source and its
        contact by name in the file's own scene -- the rule the ``lightmaps``
        record is resolved by -- and decodes each map off its view. The
        packaged viewer script (``preview/features/shadow_rig/``) does that
        on load, samples a horizon map with no mipmaps, clamped, and per frame
        places each plane and evaluates its fade (``ShadowProjection.model``
        and ``.fade``, ported).

        A file rides only for a plane this GLB carries (a mesh node its name
        resolves to): a plane elsewhere (a selection export) is counted once,
        and an ambiguous one warned. Each file is the FBX's own copy where
        the GLB holds one -- an image the converter named by the file (an FBX
        that embedded a plane's map for its material; two that differ are none)
        -- or *own_dirs* do, else the one the latest write ships
        (``MaterialFamilies.packed_file``), else looked for in *search_dirs*, then
        the GLB's own folder; one found nowhere is warned once, naming its
        planes, which draw without it. A record of another
        schema, or one the current shape refuses (the file's or the
        converter's copy), is refused and said: re-export.

        Idempotent: a file already riding is its view (a second pass adds
        nothing); the record the file holds is the one read on a rerun.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            search_dirs: Directories to find the record's files in, in order;
                the GLB's own directory is tried last.
            own_dirs: Directories holding the files the source of the GLB
                embeds, tried before any other.

        Returns:
            The record as the file carries it, or ``None`` when the file
            carries none in the current schema.
        """
        return cls._shadow_rigs.apply_glb_shadows(
            glb, search_dirs=search_dirs, own_dirs=own_dirs
        )

    # ------------------------------------- _units.py: a written GLB's length unit

    @classmethod
    def scale_glb_roots(cls, glb: GlbTarget, factor: float) -> int:
        """Change a written GLB's length unit by *factor*, as the FBX route's
        writer puts a scene's unit on the export's root: each root node (one
        no node lists as a child) and each key of a channel that moves or
        scales one, times *factor*; everything under a root rides it.

        For a writer that writes one unit of its scene as glTF's meter
        whatever that unit is: *factor* is the meters one of the scene's
        units is over those the writer wrote it as. A light's values ignore
        its node's scale (``KHR_lights_punctual``), so the caller states them
        in meters; a camera's view takes its node's rotation and translation
        alone (glTF 2.0, "View Matrix"). A channel through
        ``KHR_animation_pointer`` is not read.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            factor: The scale, applied about the origin; 1 leaves the file
                as written.

        Returns:
            How many roots were scaled (0: none).

        Raises:
            ValueError: A root's keys the pass cannot rewrite (an external,
                interleaved or non-float buffer); nothing is written.
        """
        return cls._units.scale_glb_roots(glb, factor)

    # ------------------------------ _articulation.py: the articulation record

    @classmethod
    def apply_glb_articulation(cls, glb: GlbTarget) -> Optional[Dict[str, Any]]:
        """Carry the ``articulation`` record into the GLB as it stands
        (``data_export.articulation``): the scene's articulated rigs, as the
        FBX's carrier holds them.

        The GLB half of the articulated-rig contract. The DCC's
        ``ArticulatedRig`` publishes the ``articulation`` record on the
        ``data_export`` carrier -- per rig its joints (node name, parent
        joint, rest, anchor, rotate order, channels and limits, in meters)
        and the parts a hand grabs. One layout, two containers
        (``RecordSpec.glb_verbatim``): the GLB carries that record as it
        stands, in its version and shape, and binds nothing to a node index.
        Each reader finds a rig's joints and grabbed parts by the ids their
        nodes carry, and poses every part from its parent JOINT's pose, so a
        flat model chains. The packaged viewer script
        (``preview/features/articulated_rig/``) is one such reader.

        What a reader cannot pose is said here, as the record is carried,
        and by :meth:`verify_glb`: a rig with a joint no node carries the id of
        (not posed), a grabbed part that is no node beside its joint (not
        grabbable; the rig still plays its clips). Another version, or a record its shape
        refuses, is refused and said: a re-export is the cure.

        Idempotent: the record is written whole on every run, the root
        ``extras``' copy read first. The channel is left in place.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.

        Returns:
            The record carried, or ``None`` when the file carries none in
            the current shape.
        """
        return cls._articulation.apply_glb_articulation(glb)

    @classmethod
    def apply_glb_lods(
        cls,
        glb: GlbTarget,
        fbx: Any = None,
        heights: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> Dict[str, Any]:
        """State the GLB's LOD groups in ``MSFT_lod`` (:class:`GlbLods`).

        A group is a node whose children are named ``<base>_LOD0..n``
        (:class:`pythontk.LodChain`): its LOD0 node names the lower levels in
        ``extensions.MSFT_lod`` and they leave the node tree, so a reader
        without the extension draws LOD0 alone (the spec's fallback), and
        ``extras.MSFT_screencoverage`` carries each level's switch height:
        *fbx*'s LodGroup thresholds where it states them in percent, else the
        default ladder. A malformed group is left as written; idempotent.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            fbx: The FBX the GLB was converted from, a path or a parsed
                :class:`FbxFile` (its switch heights); ignored when *heights*
                is given.
            heights: ``{group node name: heights}`` already read
                (:meth:`FbxMedia.lod_heights`) -- how the conversion passes them
                off its one parse of the input.

        Returns:
            ``GlbLods.apply``'s report: ``{"groups", "levels", "names"}``.
        """
        from pythontk.file_utils.mesh_convert.glb.lods import GlbLods

        if heights is None and fbx is not None:
            from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

            heights = FbxMedia.lod_heights(fbx)
        with GlbEdit.open(glb) as edit:
            report = GlbLods.apply(edit.gltf, heights)
            if report["groups"]:
                edit.dirty = True
        return report

    @classmethod
    def merge_glb_lods(
        cls,
        sources: Union[str, Sequence[str]],
        dst: Optional[str] = None,
        heights: Optional[Mapping[str, Sequence[float]]] = None,
    ) -> str:
        """One GLB of LOD groups from GLBs of one node tree at falling detail
        (:meth:`GlbLods.merge`): every mesh node becomes ``<name>`` over
        ``<name>_LOD0..n``, stated in ``MSFT_lod``, a level left out for a
        node it does not draw with fewer triangles.

        A CAD import's profiles are such levels, each a tessellation of the
        exact surfaces rather than a decimation, so its record is a source of
        its own::

            ptk.MeshConvert.merge_glb_lods(ptk.CadImport.convert(step, profiles=("hero", "realtime")))

        Parameters:
            sources: GLB paths, finest first; or a :class:`CadImport` record
                (``.cad.json``), whose assemblies are taken finest chord first.
            dst: The GLB written; default ``<stem>_lods.glb`` beside the record
                (``<stem>`` its source's) or beside the first GLB.
            heights: ``{node name: heights}`` (see :meth:`GlbLods.merge`).

        Returns:
            The written GLB's path.
        """
        from pythontk.file_utils.mesh_convert.glb.lods import GlbLods

        return GlbLods.merge(sources, dst, heights)["path"]

    @classmethod
    def cad_to_glb(
        cls,
        src: str,
        output_dir: Optional[str] = None,
        *,
        heights: Optional[Mapping[str, Sequence[float]]] = None,
        **convert: Any,
    ) -> str:
        """Convert the STEP or IGES file at *src*; return the one GLB to open
        -- no DCC involved.

        :meth:`CadImport.convert` does the conversion and writes its folder
        (the record, a mesh per part, a GLB per profile); this names the GLB
        a viewer, a DCC or an engine opens: the assembly of the one profile
        asked for, or, of several, their merge into one GLB of ``MSFT_lod``
        groups (:meth:`merge_glb_lods`), each profile a level. Needs
        OpenCascade (``pythontk[cad]``; ``CadImport.available()``).

        Parameters:
            src: The source (``.step``/``.stp``/``.iges``/``.igs``).
            output_dir: Where to write; default ``<stem>_cad`` beside *src*.
            heights: With several profiles, ``{part name: heights}`` for the
                merge (see :meth:`merge_glb_lods`).
            **convert: What :meth:`CadImport.convert` takes: ``profiles``
                (default the ``standard`` one), ``up_axis``, ``verify``,
                ``heatmaps``, ``part_id``.

        Returns:
            The GLB's path, in *output_dir* beside the record
            (``<stem>.cad.json``): ``<stem>_<profile>.glb``, or
            ``<stem>_lods.glb`` for several profiles.
        """
        import json
        import os

        from pythontk.file_utils.cad_import._cad_import import CadImport

        record_path = CadImport.convert(src, output_dir, **convert)
        with open(record_path, encoding="utf-8") as fh:
            assemblies = json.load(fh)["assemblies"]
        if len(assemblies) > 1:
            return cls.merge_glb_lods(record_path, heights=heights)
        (glb,) = assemblies.values()
        return os.path.join(os.path.dirname(record_path), glb)

    # ----------------------- _animation.py: shot clips, the animation manifest

    DEFAULT_CLIP_NAME = _Animation.DEFAULT_CLIP_NAME

    @classmethod
    def prune_glb_animations(cls, glb: GlbTarget) -> List[str]:
        """Drop every animation that carries no channels or no samplers.

        glTF requires both arrays on an animation to hold at least one entry,
        so a hollow animation is not a quiet clip -- it is a file a strict
        reader rejects outright. Two writers produce one (both measured on
        Maya 2025 -> FBX2glTF 0.13.1):

        * Maya writes its whole-timeline ``Take 001`` AnimStack whenever
          animation export is armed, keyed scene or not. On a static scene
          that is a stack and a layer with no curves, and the converter
          transcribes it as an animation with neither channels nor samplers
          (two production modules, 2026-09-02).
        * A take split emits an AnimStack per declared range and bakes no
          curve for a range in which nothing exported moves.

        Runs after every pass that can ADD channels (visibility, fades) and
        before the manifest, which reports what the file carries. A
        DECLARED take that is still hollow here is dropped like any other --
        there is no valid way to ship an empty clip -- and the manifest then
        reports it as a take the file lacks.

        Parameters:
            glb: Path to a GLB, or an open :class:`GlbEdit`.

        Returns:
            The names of the animations dropped, in file order; empty when
            the file was left alone.
        """
        return cls._animation.prune_glb_animations(glb)

    @classmethod
    def compact_glb_animations(cls, glb: GlbTarget) -> Dict[str, int]:
        """Collapse every animation channel that never moves to two keys.

        A baked export writes a key on every frame for every node in every
        clip, because a clip must PIN the pose of everything it does not
        animate: a viewer playing clip B after clip A leaves any node B omits
        wherever A left it. That pinning is the reason the channels exist, and
        it needs exactly two keys -- one at each end of the clip -- not one per
        frame. Measured on the PROPS assembly: 13,187 of 22,654 channels (58%)
        carry a value that never changes, costing 16.6 MB of a 215 MB
        deliverable to say a node stood still.

        Byte-exact, so the file plays identically: a channel is collapsed only
        when every one of its elements has the same bit pattern, and the two
        keys it keeps span the clip's own first and last time, so no clip
        changes duration. Channels that move are not touched, and neither is a
        sampler whose output is shared with one that moves.

        Wired into :meth:`fbx_to_glb`'s session after every pass that ADDS
        channels (clips, visibility, fades) and after
        :meth:`prune_glb_animations` -- it can only shrink what is already
        there. The time inputs the collapsed channels stop reading are deleted
        (:meth:`_drop_orphaned_accessors`), and the orphaned payload is
        reclaimed by :meth:`_compact_bin`.
        Also safe to run standalone on any finished GLB.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.

        Returns:
            ``{"channels": n, "accessors": n, "bytes": n}`` -- channels
            collapsed, accessors rewritten, and BIN payload reclaimed. A file
            with nothing to collapse is not rewritten.
        """
        return cls._animation.compact_glb_animations(glb)

    @classmethod
    def reduce_glb_animations(
        cls,
        glb: GlbTarget,
        tolerance: float,
        rotation_tolerance: Optional[float] = None,
    ) -> Dict[str, int]:
        """Drop the keys a GLB's samplers do not need to reproduce their motion.

        :mod:`~pythontk.file_utils.mesh_convert.glb.key_reduction` does the
        work -- why, and what "need" means, are its docstring; this is the
        session-aware entry the pipeline and a caller with an open edit use.
        Runs after the constant channels are collapsed: it can only shrink
        what is already there.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.
            tolerance: The deviation any original sample may show under the
                viewer's interpolation, in the sampler's own units (meters for
                translation / scale, quaternion components for rotation; 1e-4
                is 0.1 mm / 0.006 degrees).
            rotation_tolerance: A separate bound for rotations; None takes
                *tolerance*.

        Returns:
            ``{"samplers": n, "keys_before": n, "keys_after": n, "bytes": n}``.
        """
        return cls._animation.reduce_glb_animations(glb, tolerance, rotation_tolerance)

    @classmethod
    def apply_glb_animations(cls, glb: GlbTarget) -> Optional[Dict[str, Any]]:
        """Carry the FBX's ``animation`` record into the GLB as it stands:
        ``data_export.animation``, the record's own version and shape (one
        layout, two containers; 2026-11-05).

        The GLB consumer half of the shots contract. The FBX carries one
        take per shot, named after it and spanning its range (a scene with no
        shots, one whole-timeline take and no record), and the converter
        makes each take one glTF animation of the same name; the record
        states per shot what a clip cannot hold (its description and
        metadata) and the scene's frame rate, which glTF cannot hold either.
        Every reader joins a shot to the animation of its clip's NAME, so
        this guarantees the name: an animation named after a shot's clip in
        another case alone is renamed to it, and a shot no animation is named
        after is warned (the take split did not reach the file, its take held
        no keyframes and was pruned, or the names disagree). A record of
        another version is refused, warned with its cure
        (``SceneRecords.accepted``), and carries nothing.

        Reads its inputs out of the deliverable itself (the shots record,
        ``animation``, on the ``data_export`` carrier) rather than
        from the host, so it is self-feeding: it runs unconditionally after
        every conversion, and is a clean no-op on a GLB with no record. One
        with shots but no animation states the shots.

        Also the one place the double encoding is undone. The channels arrive
        as JSON *strings* nested under ``extras.fromFBX.userProperties`` (a
        consumer has to parse the JSON it just parsed); this is the decoded
        record, and the carrier's copy leaves the file at its end with every
        other record (:meth:`strip_fbx_records`), so it states each thing once.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.

        Returns:
            The record carried, or ``None`` when the file carries none to
            read.
        """
        return cls._animation.apply_glb_animations(glb)

    # Read beyond the facade (its tests, sibling modules): the part's own.
    @classmethod
    def _animation_time_span(cls, edit: "GlbEdit", animation: Dict[str, Any]) -> tuple:
        return cls._animation._animation_time_span(edit, animation)

    # ------------------------ _visibility.py: render effects, curves, previews

    VISIBILITY_TRACK_DIGITS = _Visibility.VISIBILITY_TRACK_DIGITS
    EFFECT_STEP_SECONDS = _Visibility.EFFECT_STEP_SECONDS

    @classmethod
    def effect_preview_channels(
        cls,
        nodes: Sequence[Tuple[str, Sequence[str]]],
        channel: str,
        keys: Sequence[Sequence[float]],
        colors: Optional[Sequence[Optional[Sequence[float]]]] = None,
        fps: float = 30.0,
    ) -> Dict[str, Any]:
        """The :meth:`overlay_data_export` channels that preview ONE render effect.

        What a panel pushes to show an effect at its current settings on the
        objects it names, whatever they carry already: every node gets the same
        *keys* on *channel*, the scene's own effects are replaced rather than
        merged (an object's existing fade would otherwise play over the
        highlight being judged), and the shot record is cleared, the effect
        being nobody's shot. The ``render_effects`` record states the curve
        itself, on the file's one take (clip ``""``: its one clip, made in a
        file that has none), so the passes build exactly what they would had
        the keys been authored.

        Parameters:
            nodes: ``(name, places)`` of each: its name in the file (the DCC's
                leaf name), and where it stands in its scene
                (``RecordSpec.place``), which points the record at it.
            channel: A node channel of :data:`glb.fades.CHANNELS`
                (``"opacity"``, ``"highlight"``).
            keys: ``[(frame, value), ...]`` -- a :class:`RampKeys` plan.
            colors: One ``(r, g, b)`` or ``None`` per color stop of the
                channel, high first; ``None`` leaves that stop to its default.
            fps: The rate *keys* are quoted in.

        Returns:
            ``{render_effects: record, shots: None}``.

        Raises:
            KeyError: For a channel no node carries as a pointer row.
            ValueError: When there are no nodes, no rate, or fewer than two keys.
        """
        return cls._visibility.effect_preview_channels(
            nodes, channel, keys, colors, fps
        )

    @classmethod
    def record_curves(
        cls, record: Optional[Dict[str, Any]], offsets: Optional[Dict[str, float]] = None
    ) -> Dict[str, Dict[Tuple[str, str], List[List[Any]]]]:
        """A ``render_effects`` record's curves, take by take, as the GLB
        passes take them.

        Parameters:
            record: The record's payload (``FbxMedia.record``,
                :meth:`glb_record`); ``None`` states none.
            offsets: ``{take: seconds}`` each take's curves shift by, where a
                file's clip puts its t=0 before the take's start (FBX2glTF
                opens a clip on its first key floored to its grid).

        Returns:
            ``{take: {(target, channel): [[seconds, value,
            interpolation], ...]}}``, a node by its id (``EffectKeys.target``), ``""`` a file's one take; ``{}`` for no
            curve.
        """
        return cls._visibility.record_curves(record, offsets)

    @classmethod
    def apply_glb_visibility(
        cls,
        glb: GlbTarget,
        curves: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Realize presence as ``scale`` channels every glTF viewer plays.

        glTF animates four things -- translation, rotation, scale and morph
        weights -- and visibility is none of them. Each node the
        ``render_effects`` record says carries ``visibility`` or ``opacity``
        gets, in each clip whose *curves* move it, a ``scale`` channel with
        ``STEP`` interpolation between its authored scale and zero: present
        where its visibility is on AND its opacity above 0 (a fade's ramp is
        present from the instant it leaves 0), absent elsewhere -- the
        record's "hidden at 0" stated for a viewer that knows no record. A
        zero-scale node rasterizes nothing, which is the established glTF
        idiom for boolean visibility precisely because it needs no extension.
        A node the clip scales already has its own scale held to nothing while
        it is absent, in the channel that plays it.
        The gate holds its last state to the clip's end. A clip whose curve
        keeps the node present costs no channel, nor does one with no curve
        for it (it plays the node's rest).

        Runs BEFORE :meth:`apply_glb_animations`, which reports on what the
        clips hold: a shot whose content is entirely visibility is empty until
        this pass has run.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            curves: The curves, per clip (:meth:`record_curves`, shifted to
                each clip's t=0); ``None`` reads the record's as they stand. A
                curve plays on each node that carries its target's id.

        Returns:
            ``{"nodes": n, "channels": n, "clips": n}`` describing what was
            written, or ``None`` when there was nothing to write (a record of
            another version is refused, warned: re-export).
        """
        return cls._visibility.apply_glb_visibility(glb, curves)

    @classmethod
    def build_visibility_tracks(
        cls,
        tracks: Sequence[Dict[str, Any]],
        materials: Optional[Sequence[Dict[str, Any]]] = None,
        curves: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Any]]:
        """The versioned ``render_effects`` record of *tracks*, *materials*
        and *curves*.

        The one place that record is built. Both DCC packages publish through
        it rather than shaping the dict themselves, so what every reader reads
        cannot fork between the toolkit that wrote it and the one that did
        not. A track is a node's settings, ``{"node", "highlight_color"?,
        "highlight_color_dim"?}``; a material entry a material's,
        ``{"material", "emission_color"?, "emission_strength"?, "tint"?,
        "states"?}``; a curve ``{"clip", "target", "channel", "keys"}``, one
        per channel per take (:meth:`clip_effect_curves`)
        (``RenderEffectsRecord``). Every float is rounded to
        :attr:`VISIBILITY_TRACK_DIGITS` places.

        Returns ``None`` when there is nothing to publish, which is the
        producers' signal to CLEAR the channel rather than stamp an empty one.
        """
        return cls._visibility.build_visibility_tracks(tracks, materials, curves)

    @classmethod
    def clip_effect_curves(
        cls,
        curves: Sequence[Dict[str, Any]],
        takes: Sequence[Dict[str, Any]],
        fps: float,
        window: Optional[Tuple[float, float]] = None,
    ) -> List[Dict[str, Any]]:
        """Cut each effect curve on the timeline into the curves of the takes
        that play it: the ``render_effects`` record's ``curves``
        (``SceneRecords.VISIBILITY``), one rule for every DCC's producer, as
        :meth:`AudioUtils.clip_cues <pythontk.AudioUtils.clip_cues>` cuts
        sounds into cues.

        A take is one the file declares: one per shot (*takes*), or, in a
        file with no shots, its one take (``clip: ""``) over *window*. Each
        curve is stated in every take, in seconds from the take's start and
        pinned at both of its ends -- a key before the take gives way to the
        value the curve holds there -- so a take no key falls in still states
        the value it holds (a split take drops a held value it does not key).
        A key its neighbors' segments say without it is left out.

        Parameters:
            curves: ``[{"target", "channel", "keys": [[frame, value,
                interpolation?], ...]}]`` -- the scene's curves as its host
                reads them (``RenderEffects.effect_curves``), each key its
                segment's interpolation (``"step"`` / ``"linear"``, the
                default; a cubic segment sampled at each frame).
            takes: ``{"name", "start", "end"}`` entries, timeline frames.
            fps: The scene's frame rate.
            window: For a file with no usable take, the ``(start, end)``
                frames its one take declares; None, and it has no take.

        Returns:
            ``[{"clip", "target", "channel", "keys"}]``, take by take in
            *takes*' order, each key ``[seconds, value, interpolation]``.

        Raises:
            ValueError: *fps* is not above 0.
        """
        return cls._visibility.clip_effect_curves(curves, takes, fps, window)

    @classmethod
    def apply_glb_fades(
        cls,
        glb: GlbTarget,
        curves: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Realize animated material values as ``KHR_animation_pointer`` channels.

        The other half of :meth:`apply_glb_visibility`: each channel the
        ``render_effects`` record names -- a node's ``opacity`` and
        ``highlight``, a material's ``emission`` -- written per clip from its
        curve (:class:`~pythontk.file_utils.mesh_convert.glb.fades.GlbFades`
        does the writing). No material is written BLEND (opaque at rest: a
        reader blends only while the alpha is below 1), an emissive map stays
        (the channel states the spans a highlight is above 0, over which a
        reader sets the map aside), and each channel's ``extras`` name the
        record's channel and target.

        Parameters:
            glb: ``.glb`` path (modified in place) or an open :class:`GlbEdit`.
            curves: As :meth:`apply_glb_visibility`.

        Returns:
            ``{"nodes", "materials", "channels", "by_channel"}``, or ``None``
            when there was nothing to write.
        """
        return cls._visibility.apply_glb_fades(glb, curves)

    # ----------------------- _materials.py: checks and the normal-scale writer

    INTERMEDIATE_PNG_LEVEL = _Materials.INTERMEDIATE_PNG_LEVEL
    GLTF_ORM_CHANNELS = _Materials.GLTF_ORM_CHANNELS
    _ORM_HARMFUL_CHANNEL = _Materials._ORM_HARMFUL_CHANNEL
    ORM_FINDING_METALLIC_FULL = _Materials.ORM_FINDING_METALLIC_FULL
    ORM_FINDING_UNVALIDATED = _Materials.ORM_FINDING_UNVALIDATED
    UNLIT_EXTENSION = _Materials.UNLIT_EXTENSION

    @classmethod
    def check_glb_materials(cls, glb: GlbTarget) -> List[Dict[str, str]]:
        """Inspect a GLB for materials flagged transparent that should be opaque.

        Catches the Maya/Stingray/OpenPBR/Standard-Surface failure mode where
        a color texture happens to carry an alpha channel (often PNG palette
        transparency) without any actual transparency intent. Maya's FBX
        exporter writes a TransparencyFactor; FBX2glTF then sets
        ``alphaMode: BLEND`` and the renderer disables depth-write —
        producing the "inverted face" / wrong-render-order artifact.

        A material is flagged when its ``alphaMode`` is BLEND or MASK *and*
        its base-color texture's alpha channel is uniformly 255. Genuine
        transparency (varying alpha) is not reported.

        Parameters:
            glb: Path to a binary glTF (.glb) file, or an open
                :class:`GlbEdit` session to inspect. Read-only either way.

        Returns:
            List of findings. Each finding is a dict with keys:
                material   — material name (or '<material[i]>')
                alpha_mode — "BLEND" or "MASK"
                image      — image name / uri / fallback id
                reason     — short human-readable explanation
        """
        return cls._materials.check_glb_materials(glb)

    @classmethod
    def fix_glb_phantom_opaque_alpha(cls, glb: GlbTarget) -> List[Dict]:
        """Repair the Maya phong → FBX → FBX2glTF transparency translation bug.

        When a Maya phong/lambert/blinn shader has its ``.transparency`` fed
        by a file node's ``.outTransparency``, Maya's FBX exporter writes
        ``TransparencyFactor=1.0`` (the texture is meant to modulate
        per-pixel). FBX2glTF then computes
        ``baseColorFactor[3] = 1 - 1 = 0`` — multiplying every fragment's
        alpha by zero and rendering the mesh fully invisible regardless of
        texture content.

        A material is fixed when ALL of:
            - ``alphaMode`` is BLEND or MASK
            - ``baseColorFactor[3]`` is ~0
            - ``baseColorTexture`` exists and references an image with
              *varying* alpha (a real cutout mask, not uniformly 0 or 255)

        On match, ``baseColorFactor[3]`` is reset to 1.0 so per-pixel alpha
        from the texture controls visibility as intended.

        Parameters:
            glb: Path to a binary glTF (.glb), modified in place, or an open
                :class:`GlbEdit` session whose owner will write it.

        Returns:
            List of fix records. Empty when nothing matched. Each record:
                material   — material name
                old_alpha  — original baseColorFactor[3]
                new_alpha  — 1.0
                image      — the baseColorTexture image identifier
        """
        return cls._materials.fix_glb_phantom_opaque_alpha(glb)

    @classmethod
    def suspect_orm_materials(
        cls, glb: GlbTarget, *, described: Optional[Iterable[str]] = None
    ) -> Dict[str, Dict[str, str]]:
        """Materials whose delivered ORM binding this pipeline never validated.

        Two findings, one walk, because both are the same question asked of the
        same slot -- *is what a consumer will read here what the scene meant?*

        ``metallic=1 everywhere``
            The measured production failure. FBX2glTF white-fills a grayscale
            ("L"-mode) PBR source; glTF reads metallic from **blue**; a
            solid-white packing therefore renders metallic=1, which has no
            diffuse response, and a baked lightmap contributes to diffuse
            alone -- so a lightmapped viewer renders it pure black.

        ``unvalidated``
            The material carries an ORM binding that the envelope never
            described, so nothing in this pipeline checked its channel
            semantics. This is the case a whiteness test cannot see: a mask map
            packed for another engine (an HDRP MaskMap is R=Metallic,
            G=Occlusion, B=Detail) that reaches the GLB unrepaired is read as
            ORM and misinterpreted channel for channel, while looking like
            perfectly ordinary image data. Reported only when the caller says
            what WAS described, since only they know.

        Parameters:
            glb: Path to a binary glTF (.glb) or an open :class:`GlbEdit`. Read
                only -- nothing here marks the session dirty.
            described: Material names whose metal/roughness packing this
                pipeline wrote from the authoring maps -- the materials
                record's ORM packs (:meth:`apply_glb_materials`), not the
                converter's. They are exempt from both findings (any
                whiteness in them is a source question
                :meth:`MapFactory.pack_orm_texture` already logs per map).
                ``None`` means "nothing is known to be described", which
                suppresses the ``unvalidated`` finding rather than reporting
                every material.

        Returns:
            ``{material name: {"image": label, "finding": str}}``; empty when
            none, which is the common case and the one that costs no decode.
        """
        return cls._materials.suspect_orm_materials(glb, described=described)

    @classmethod
    def set_glb_normal_scale(
        cls, glb: GlbTarget, scale: float, lightmapped_only: bool = True
    ) -> int:
        """Write ``normalTexture.scale`` into a GLB's materials.

        How strongly a normal map reads is a DELIVERY decision, not an
        authoring one, and it is felt hardest on baked geometry: a lightmap
        contributes irradiance with no direction in it, so on a lightmapped
        surface the normal map survives only through the environment term --
        which the viewer deliberately dims, because that surface's lighting is
        already in its bake. The result is a correct but flat-looking room, and
        the dial that brings the detail back without touching the bake is this
        one.

        Written as ``normalTexture.scale`` because glTF already has the field:
        it is core (no extension), every runtime honors it, and three.js reads
        it straight into ``material.normalScale``. So the preview's slider and
        the delivered file say the same thing in the same place, and a value
        saved here comes back on the next load with nothing to re-apply it.

        Parameters:
            glb: Path to a binary glTF (.glb), modified in place, or an open
                :class:`GlbEdit` session whose owner will write it.
            scale: The multiplier. ``1.0`` is glTF's default and REMOVES the
                key rather than writing it, so a reset leaves the file as it
                would have been had the dial never moved.
            lightmapped_only: Restrict to the materials the nodes the file's
                ``lightmaps`` record lights wear (:meth:`lit_nodes`) -- the
                ones the flattening applies to; a material those share with
                unbaked nodes is written for all its wearers. ``False`` writes
                every material carrying a normal map. A file with no record
                matches nothing under ``True``.

        Returns:
            How many materials were changed.
        """
        return cls._materials.set_glb_normal_scale(glb, scale, lightmapped_only)

    # --------------------------- _fbx_materials.py: the FBX's materials record

    MATERIALS_KEY = _FbxMaterials.MATERIALS_KEY
    FBX_FAMILIES = _FbxMaterials.FBX_FAMILIES
    FBX_MAP_SLOTS = _FbxMaterials.FBX_MAP_SLOTS

    @classmethod
    def fbx_materials(
        cls, fbx: FbxSource, *, logger: Optional[logging.Logger] = None
    ) -> Dict[str, Any]:
        """The ``materials`` record for *fbx*: every material it carries.

        The record the file carries states each material it names -- the
        scene's own ``data_export`` carrier, else a referenced module's, the
        rule every carrier channel is read by -- copied whole; a material it
        does not name is read from the file's own properties
        (:meth:`read_fbx_materials`). A carried record a reader does not read
        (version 1, the flat shape) is ignored whole and warned: re-export. An
        entry naming a material the file does not carry is out of scope.

        Parameters:
            fbx: A binary FBX path, or an :class:`FbxFile` already loaded.
            logger: Where what a material's reading cannot state is said;
                the ``_fbx_materials`` module's logger otherwise.

        Returns:
            The record's payload (literal glTF, version stamped); a material
            read from the file names the image its metal and roughness would
            be packed into (``MaterialFamilies.packed_name``) -- the GLB
            build packs it. No ``materials`` for a file with none.

        Raises:
            ValueError: *fbx* is not a binary FBX this reader can parse.
        """
        return cls._fbx_materials.fbx_materials(fbx, logger=logger)

    @classmethod
    def read_fbx_materials(
        cls, fbx: FbxSource, *, logger: Optional[logging.Logger] = None
    ) -> Dict[str, Any]:
        """*fbx*'s own materials read into the record, whatever it carries.

        Each by its shading family (:attr:`FBX_FAMILIES`), its maps by the
        file names the file binds them under -- the reading a file without a
        record gets, and what a carried record is checked against. Its metal
        and roughness maps are named as the image they would be packed into
        (``MaterialFamilies.packed_name``); nothing is written.

        Parameters:
            fbx: A binary FBX path, or an :class:`FbxFile` already loaded.
            logger: Where what a material's reading cannot state is said.

        Raises:
            ValueError: *fbx* is not a binary FBX this reader can parse.
        """
        return cls._fbx_materials.read_fbx_materials(fbx, logger=logger)

    @classmethod
    def apply_glb_materials(
        cls,
        glb: GlbTarget,
        record: Optional[Mapping[str, Any]],
        textures: Optional[Mapping[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Make each GLB material *record* names the record's material: a copy.

        The record is literal glTF (``MaterialRecord``), so every material
        carrying a stated name (a converter's duplicates included) becomes
        the record's material whole -- its factors, alpha mode, double
        sidedness, its extensions (``KHR_materials_unlit``,
        ``KHR_materials_emissive_strength``) and each map with its
        ``KHR_texture_transform`` -- its maps bound to the GLB's images of
        the files the record names: one the GLB holds under the name (the
        converter's embed of the FBX's own map) is reused, any other is
        embedded from *textures*. Its ``extras`` are kept; the GLB's
        ``extensionsUsed`` states the record's extensions exactly where a
        material uses them. The lightmap pass that follows takes the
        occlusion slot of a baked material.

        A map that cannot be found is unbound and warned about; a missing
        packed metallicRoughness map leaves its metal dielectric where its
        factor stood in for it (``MapRegistry.absent_value``: a missing metal
        map dielectric, a missing roughness map matte).

        Parameters:
            glb: Path to a binary glTF, modified in place, or an open
                :class:`GlbEdit` session whose owner will write it.
            record: The ``materials`` record (:meth:`fbx_materials`).
            textures: ``{file name: path}`` -- where each named map's bytes
                are (the FBX's own media, extracted).

        Returns:
            One record per material written: ``material``, ``maps`` (the
            file names bound), ``missing`` (those that could not be) and
            ``orm`` (whether its metal and roughness are a packed map).
        """
        return cls._fbx_materials.apply_glb_materials(glb, record, textures)

    # Read beyond the facade (its tests, sibling modules): the part's own.
    @classmethod
    def _carried_record(cls, parsed) -> Optional[Dict[str, Any]]:
        return cls._fbx_materials._carried_record(parsed)

    # ----------------------------- _textures.py: the web-delivery texture pass

    WEB_DELIVERY_MAX_SIZE = _Textures.WEB_DELIVERY_MAX_SIZE
    WEB_DELIVERY_FORMAT = _Textures.WEB_DELIVERY_FORMAT
    ORIGINAL_IMAGE_FORMAT = _Textures.ORIGINAL_IMAGE_FORMAT
    WEB_DELIVERY_KTX2_FALLBACK = _Textures.WEB_DELIVERY_KTX2_FALLBACK
    WEB_DELIVERY_SECONDARY_MAX_SIZE = _Textures.WEB_DELIVERY_SECONDARY_MAX_SIZE
    WEB_DELIVERY_UASTC_RDO = _Textures.WEB_DELIVERY_UASTC_RDO
    WEB_DELIVERY_UASTC_RDO_DICTIONARY = _Textures.WEB_DELIVERY_UASTC_RDO_DICTIONARY
    BASIS_BY_SEMANTIC = _Textures.BASIS_BY_SEMANTIC
    LIGHTMAP_BASIS = _Textures.LIGHTMAP_BASIS
    SECONDARY_SEMANTICS = _Textures.SECONDARY_SEMANTICS
    LOSSY_SAFE_SEMANTICS = _Textures.LOSSY_SAFE_SEMANTICS
    LOSSLESS_WEBP = _Textures.LOSSLESS_WEBP

    @ClassProperty
    def UASTC_RDO_NORMAL_MAX(cls) -> float:
        """The RDO lambda a normal map is capped at whatever the caller asks:
        toktx's guidance, owned by :attr:`Ktx2Encoder.UASTC_RDO_NORMAL_MAX` so
        the map optimizer applies the same number. Read-only."""
        from pythontk.img_utils.ktx2_encoder import Ktx2Encoder

        return Ktx2Encoder.UASTC_RDO_NORMAL_MAX

    @classmethod
    def drop_glb_texture_fallbacks(cls, glb: GlbTarget) -> Dict[str, int]:
        """Drop the PNG/JPEG twin of every texture that also ships KTX2.

        ``KHR_texture_basisu`` is written as an OPTIONAL extension: the texture
        names a supercompressed image through the extension and an ordinary one
        through ``source``, so a reader without the extension still has a
        picture. The cost is that the deliverable carries both encodings of
        every map -- on the PROPS assembly, 40.66 MB of PNG beside 34.71 MB of
        KTX2, so the KTX2 pass more than doubled the texture budget it was
        meant to cut.

        This drops the fallbacks and moves ``KHR_texture_basisu`` into
        ``extensionsRequired``, which is what the spec asks of a file that can
        no longer be read without it. That is a DELIVERY decision, not a
        cleanup: the result needs a reader with the extension (in three.js, a
        registered ``KTX2Loader``). Callers that cannot promise one must not
        run this pass.

        Deliberately NOT wired into :meth:`fbx_to_glb` -- unlike
        :meth:`compact_glb_animations`, which is byte-exact and therefore
        unconditional. The pipeline owns this decision one step earlier:
        :meth:`web_delivery_texture_params` builds with ``ktx2_fallback=False``,
        so ``optimize_glb_textures`` never writes the twin in the first place.
        This is the RETROFIT, for a finished GLB that already carries twins --
        one built before that policy, or by a caller that asked for them.

        Only a texture that HAS a KTX2 twin loses its fallback -- a texture
        shipping a lone PNG keeps it -- and the orphaned images are collected
        by :meth:`prune_glb_unreferenced_textures`, which owns image
        renumbering and BIN repacking.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.

        Returns:
            ``{"textures": n, "images": n, "bytes": n}``.
        """
        return cls._textures.drop_glb_texture_fallbacks(glb)

    @classmethod
    def describe_texture_pass(
        cls,
        summary: Dict[str, Any],
        image_format: str,
        max_size: int = 0,
        secondary_max_size: int = 0,
        uastc_rdo: Optional[float] = None,
        uastc_rdo_dictionary: Optional[int] = None,
    ) -> str:
        """Human-readable outcome of :meth:`optimize_glb_textures`, for log lines.

        Twin of :meth:`MapOptimizer.describe_size_clamp`, and here for the same
        reason: the wording is a claim about THIS method's contract, and both
        DCC exporters have to make it. They cannot import each other, so a
        sentence written in both drifts in both -- which it already had, the
        Blender copy trailing Maya's.

        The claim worth centralizing is that *max_size* is a **ceiling, not a
        target**. An asset authored at the ceiling resamples nothing, so a
        caller that reports the MODE ("resized") tells its user the exporter
        rescaled textures it never touched -- read, on a 2048 set under a 2048
        ceiling, as "it upscaled my maps to 2K". ``summary["resized"]`` is the
        count that actually happened, and this renders it.

        Parameters:
            summary: What :meth:`optimize_glb_textures` returned. Empty means
                the pass ran and replaced nothing, which gets its own sentence
                -- "asked for and got nothing" must not read like "never ran".
            image_format: The carrier the pass was asked for (``"KTX2"``, ...).
            max_size: The ceiling that was in force; ``0`` = never resample.
            secondary_max_size: The data-map ceiling in force, if any.
            uastc_rdo: The UASTC RDO lambda in force, if any.
            uastc_rdo_dictionary: The RDO dictionary size in force, if any
                (None is toktx's own); named only beside an RDO lambda.

        Returns:
            One complete sentence, ready to log.
        """
        return cls._textures.describe_texture_pass(
            summary,
            image_format,
            max_size,
            secondary_max_size,
            uastc_rdo,
            uastc_rdo_dictionary,
        )

    @classmethod
    def web_delivery_texture_params(
        cls,
        image_format: Optional[str] = None,
        max_size: Optional[int] = None,
        ktx2_fallback: Optional[bool] = None,
        secondary_max_size: Optional[int] = None,
        uastc_rdo: Optional[float] = None,
        uastc_rdo_dictionary: Optional[int] = None,
    ) -> Dict[str, Any]:
        """:meth:`optimize_glb_textures` kwargs for a WEB deliverable.

        The one definition of "finished for the web", so the producers of that
        deliverable cannot each hold their own. They did, and it showed:
        measured on one production assembly, in one session, from one scene --
        the WebXR preview shipped 8.71 MB of WebP, the scene exporter with its
        panel dials untouched shipped 280.13 MB of full-resolution PNG, and the
        same exporter with the dials set to WebP shipped 22.06 MB because its
        size ceiling resolved from an absent template budget to "never
        resample". An artist approves the first and hands a developer the
        second; nothing in either log says they differ.

        The container this policy names is a web push's. A file delivered to
        any pipeline starts instead at :attr:`ORIGINAL_IMAGE_FORMAT` (the Scene
        Exporter's Original): measured 2026-12-08, a stock glTF importer
        without WebP reads no texture of a GLB delivered in this policy's, so
        the untouched export keeps glTF's own PNG and JPEG and the row, shown
        in both panels, says which a GLB took.

        Every parameter distinguishes *unspecified* from *chosen*: ``None``
        takes the policy, and any other value -- ``0`` for "keep every pixel"
        included -- is the caller's decision. That matters because the callers
        pass values resolved from UI dials whose own "unset" is falsy, and a
        falsy default reaching :meth:`optimize_glb_textures` as an explicit
        argument stops inheriting anything and starts meaning something.

        ``ktx2_fallback`` is policy too, and off: the PNG/JPEG twin a KTX2 image
        can carry serves only a stock glTF importer, and a web deliverable is
        read by a basisu-capable viewer. Leaving it to each producer ("a
        property of the consumer") let the exporters keep the twins -- a
        production 4K assembly shipped 145.8 MB of them beside 123.1 MB of KTX2,
        48% of the GLB. A caller whose GLB must also open in Blender or Unreal
        asks for the twins here -- the scene exporters' ``KTX2 + PNG/JPEG``
        Texture File Type does.

        Parameters:
            image_format: Container override, as a format id (``"WEBP"``) or a
                file extension (``"jpg"``, the vocabulary of the Scene
                Exporter's Texture File Type row) -- returned as the id
                :meth:`optimize_glb_textures` needs. ``None``/empty takes
                :attr:`WEB_DELIVERY_FORMAT`; :attr:`ORIGINAL_IMAGE_FORMAT`
                names none, each image keeping its own.
            max_size: Longest-edge ceiling in pixels; ``None`` takes
                :attr:`WEB_DELIVERY_MAX_SIZE`, ``0`` skips resizing.
            ktx2_fallback: Whether each KTX2 image also carries a PNG/JPEG
                twin (KTX2 mode only); ``None`` takes
                :attr:`WEB_DELIVERY_KTX2_FALLBACK` (no twins).
            secondary_max_size: A lower ceiling for the packed data maps
                (:attr:`SECONDARY_SEMANTICS`); ``None`` takes
                :attr:`WEB_DELIVERY_SECONDARY_MAX_SIZE`, ``0`` follows
                ``max_size``.
            uastc_rdo: UASTC RDO lambda for the KTX2 encodes; ``None`` takes
                :attr:`WEB_DELIVERY_UASTC_RDO`, ``0`` is off.
            uastc_rdo_dictionary: RDO dictionary size for those encodes;
                ``None`` takes :attr:`WEB_DELIVERY_UASTC_RDO_DICTIONARY`, ``0``
                is toktx's own.

        Returns:
            ``{"image_format": str, "max_size": int, "ktx2_fallback": bool,
            "secondary_max_size": int, "uastc_rdo": float | None,
            "uastc_rdo_dictionary": int | None}``.
        """
        return cls._textures.web_delivery_texture_params(
            image_format,
            max_size,
            ktx2_fallback,
            secondary_max_size,
            uastc_rdo,
            uastc_rdo_dictionary,
        )

    @classmethod
    def optimize_glb_textures(
        cls,
        glb: GlbTarget,
        max_size: int = WEB_DELIVERY_MAX_SIZE,
        image_format: str = WEB_DELIVERY_FORMAT,
        quality: int = 85,
        workers: Optional[int] = None,
        ktx2_fallback: bool = WEB_DELIVERY_KTX2_FALLBACK,
        secondary_max_size: int = WEB_DELIVERY_SECONDARY_MAX_SIZE,
        uastc_rdo: Optional[float] = WEB_DELIVERY_UASTC_RDO,
        uastc_rdo_dictionary: Optional[int] = WEB_DELIVERY_UASTC_RDO_DICTIONARY,
    ) -> Dict[str, Any]:
        """Downsize and re-encode a GLB's embedded images for web delivery.

        The texture budget IS the file: measured on a production room, the GLB
        was 94.7 MB of which 87.8 MB (93%) was uncompressed source PNG -- a
        24 MB normal map, a 20 MB character texture -- against 2.6 MB of
        geometry. A headset streams that, then holds it decoded in GPU memory.
        blendertk's native web export learned this first
        (``LightmapWebExport``: *"the texture budget is the whole file
        size"*); this is the same policy for the FBX->GLB path the WebXR
        preview and the exporters use, as a separate opt-in pass so plain
        conversions stay byte-stable.

        Every embedded image (bufferView-backed or data URI) is decoded,
        resized so its longest edge is *max_size*, and re-encoded.
        ``image_format="ORIGINAL"`` (:attr:`ORIGINAL_IMAGE_FORMAT`) names no
        container: each image keeps the one it has, so a GLB made from a scene
        stays in glTF's own PNG and JPEG, which every reader opens. An image a
        ceiling resamples is re-encoded in its own container (one a GLB cannot
        carry becomes PNG), and one within the ceiling keeps its bytes. WebP is the
        default, and because nothing core-readable survives that pass (the
        image IS the WebP), ``EXT_texture_webp`` lands in ``extensionsRequired``
        -- the file says it needs a WebP-capable reader instead of handing a
        core one WebP bytes through a plain ``source``, which glTF 2.0, whose
        core permits image/jpeg and image/png only, does not allow. WebP is
        alpha-capable, universally decoded by WebXR-class browsers, and roughly
        an order of magnitude smaller than PNG at visually equal quality.

        The lossy encoder is used only where the channels ARE color -- base
        color and emissive (:attr:`LOSSY_SAFE_SEMANTICS`). Normal and
        metallic-roughness/occlusion maps re-encode LOSSLESS, because WebP's
        lossy mode is YUV 4:2:0 and their X/Z and metalness/occlusion channels
        sit in the half-resolution chroma planes, where they are resampled as
        if the eye were judging them; the same split
        :attr:`BASIS_BY_SEMANTIC` makes for KTX2. Lightmaps are additionally
        exempt from the resize (the bake sized them deliberately) and never
        lossy-encoded whatever they are sampled as; a lightmap is found by its
        binding -- a texCoord-1 occlusion/emissive map -- never by its name, so
        a digest-deduped image whose name lies is still protected. A re-encode
        that comes out larger keeps the original bytes.

        The BIN chunk is repacked -- image payloads replaced, former data-URI
        images relocated into it (dropping base64's 33%), every other
        bufferView's bytes copied verbatim with offsets recomputed. Textures
        sampling a converted image gain the standard ``EXT_texture_webp``
        binding while keeping their plain ``source`` as the fallback the
        extension spec describes.

        ``image_format="KTX2"`` is the GPU-memory half: images are encoded to
        KTX2/Basis Universal (requires the ``toktx`` encoder -- see
        ``pythontk.Ktx2Encoder``; the pass raises upfront when it is missing
        rather than silently shipping WebP) and textures rebind through
        ``KHR_texture_basisu``. Where WebP only shrinks the wire, Basis stays
        block-compressed in GPU memory -- measured on a delivered preview GLB,
        6 MB of WebP decoded to ~740 MB of RGBA+mips, which is the actual
        headset ceiling. Specifics of this mode, chosen deliberately:

        * **Per-slot codecs** -- images sampled as normal / metallic-roughness /
          occlusion encode UASTC + linear; base color / emissive encode ETC1S +
          sRGB; an image shared across slots takes the stricter treatment, and
          one bound to a texture but to no material slot gets UASTC + sRGB. An
          image *no texture samples* is left as found -- nothing could rebind
          it, and a non-core ``image/ktx2`` that no declaration enables is
          invalid glTF. Same rule as ``MapOptimizer.resolve_compression``,
          keyed structurally (by glTF slot) instead of by filename.
        * **Lightmaps take UASTC + sRGB** (:attr:`LIGHTMAP_BASIS`, which says
          why and what it measured) -- never ETC1S, which blotches them as
          lossy WebP does, never RDO, and never resampled: a lightmap whose
          edges are not both powers of two cannot meet the snap below, so it
          keeps a lossless container instead, as every lightmap does with
          :attr:`LIGHTMAP_BASIS` set to None. That container follows
          *ktx2_fallback*: with fallbacks ON it is the core-readable PNG,
          because EXT_texture_webp may only stay out of ``extensionsRequired``
          when the texture carries a PNG/JPEG twin, and WebP + twin costs more
          than the PNG alone (measured: 103 KB + 209 KB vs 209 KB). Pure
          delivery takes lossless WebP and requires the extension.
        * **No core-readable fallback by default** (*ktx2_fallback*, the
          web-delivery policy): the extension lands in
          ``extensionsRequired`` and the deliverable needs a
          ``KHR_texture_basisu``-capable viewer (three.js ``KTX2Loader``; the
          bundled preview page wires it). ``ktx2_fallback=True`` embeds a
          resized PNG/JPEG twin per converted image, bound as the texture's
          plain ``source`` -- the escape hatch the spec defines -- so the
          extension stays in ``extensionsUsed`` and a stock glTF importer
          (a DCC's, an engine's) still opens the file. That premium is a
          second copy, not a modest one: UASTC-class images (normals,
          metallic-roughness/occlusion) fall back to PNG, about the size of
          their KTX2, and ETC1S color to JPEG at *quality* (PNG when it
          carries alpha) -- measured on a production 4K assembly, 145.8 MB
          of twins beside 123.1 MB of KTX2. A fallback whose own encode
          fails is logged and dropped, and that image's binding re-tips the
          extension into ``extensionsRequired`` -- never an unreadable
          texture with a declaration claiming otherwise.
        * **Dimensions snap down to power-of-two** -- ``KHR_texture_basisu``
          requires multiple-of-4 dimensions and full mip pyramids (generated at
          encode time; a GPU-compressed texture cannot mip itself), and POT is
          what the WebGL/WebGPU backends want for that anyway. No-op for the
          usual POT sources.
        * **A larger encode is kept** (unlike the transport formats): UASTC can
          exceed a source PNG on the wire and still be the right answer,
          because the win being bought is GPU-resident format, not bytes.

        Parameters:
            glb: Path to a .glb, modified in place, or an open session.
            max_size: Longest edge kept after resize. 0/None skips resizing.
            image_format: ``"WEBP"`` (default), ``"KTX2"``, ``"ORIGINAL"``
                (each image its own) or any PIL-writable format.
            quality: Lossy quality for WEBP/JPEG, and the ETC1S quality dial in
                KTX2 mode (UASTC's tier is fixed by the encoder). Also the
                JPEG quality of KTX2-mode fallback images.
            workers: Concurrent encode threads. Defaults to
                :meth:`ImgUtils.encode_workers` (a memory-capped count shared
                with every other texture pass); 1 forces the serial path.
            ktx2_fallback: KTX2 mode only. ``False`` (default,
                :attr:`WEB_DELIVERY_KTX2_FALLBACK`) ships KTX2 alone and
                hard-requires a basisu-capable viewer
                (``extensionsRequired``). ``True`` embeds a core-readable
                PNG/JPEG twin per converted image and binds it as the
                texture's plain ``source``, keeping the GLB importable
                everywhere (extension in ``extensionsUsed``).
            secondary_max_size: A lower longest-edge ceiling for the packed
                data maps alone (:attr:`SECONDARY_SEMANTICS`: metallic-
                roughness / occlusion), never above *max_size*; ``0`` follows
                *max_size*. Color and normal maps keep the primary ceiling.
            uastc_rdo: KTX2 mode only. UASTC rate-distortion lambda for the
                normal / data encodes (``toktx --uastc_rdo_l``); a normal map
                is capped at :attr:`UASTC_RDO_NORMAL_MAX`. ``None`` is off.
                Measured on a 4K production set: ORM packs -30% at 1.0 (PSNR
                50/44/48 dB), a noisy normal map -3.5%, encode 3-4x slower.
            uastc_rdo_dictionary: KTX2 mode with *uastc_rdo* only. The RDO
                dictionary size (``toktx --uastc_rdo_d``); the default is the
                web-delivery policy (:attr:`WEB_DELIVERY_UASTC_RDO_DICTIONARY`),
                ``None`` toktx's own.

        Returns:
            Summary dict: ``images`` (converted count), ``bytes_before`` /
            ``bytes_after`` (image payload totals), ``media`` -- how many
            lightmaps riding as media (``SceneRecords.GLB_MEDIA``) were
            re-encoded, losslessly, for the delivery -- and ``resized`` -- how many
            of those images were actually RESAMPLED. *max_size* is a ceiling,
            never a target: a source already within it keeps its pixels, so
            ``resized`` is 0 for a whole asset authored at the ceiling and a
            caller reporting the mode ("resized") rather than this count tells
            its user their textures were rescaled when nothing was. Empty when
            Pillow is unavailable or there is nothing to do.
        """
        return cls._textures.optimize_glb_textures(
            glb,
            max_size,
            image_format,
            quality,
            workers,
            ktx2_fallback,
            secondary_max_size,
            uastc_rdo,
            uastc_rdo_dictionary,
        )

    # Read beyond the facade (its tests, sibling modules): the part's own.
    @classmethod
    def _uastc_rdo_for(
        cls, semantic: Optional[str], uastc_rdo: Optional[float]
    ) -> Optional[float]:
        return cls._textures._uastc_rdo_for(semantic, uastc_rdo)

    _largest_first = staticmethod(_Textures._largest_first)

    # -------------------------- _images.py: embedding, de-duplication, pruning

    IMAGE_MIME_TYPES = _Images.IMAGE_MIME_TYPES
    GLB_IMAGE_FORMATS = _Images.GLB_IMAGE_FORMATS

    @classmethod
    def decode_glb_textures(
        cls, glb: str, dst: str, *, overwrite: bool = False
    ) -> Optional[str]:
        """Write a copy of *glb* whose KTX2 images are PNG; return its path.

        The way in for an importer that cannot read ``KHR_texture_basisu``:
        Blender 5.1's refuses the WHOLE file when the extension is required,
        which every KTX2 deliverable this package writes declares. Each KTX2
        image is decoded (:meth:`Ktx2Encoder.decode`) and replaced in place --
        same index, so every texture keeps its source -- the extension is
        dropped from each texture and from ``extensionsUsed`` /
        ``extensionsRequired``, and the KTX2 payload is reclaimed. Geometry,
        animation and every other byte are untouched. *glb* itself never is.

        Parameters:
            glb: The source GLB.
            dst: Where the copy goes.
            overwrite: Replace an existing *dst*.

        Returns:
            *dst*, or ``None`` when no texture needs the extension to reach
            its image (none uses KTX2, or each has a core ``source`` fallback):
            every importer reads *glb* as it is.

        Raises:
            FileExistsError: *dst* exists and *overwrite* is False.
            FileNotFoundError: A KTX2 image needs decoding and no ``ktx``
                tool (KTX-Software) is installed.
            RuntimeError: ``ktx`` could not decode an image.
        """
        return cls._images.decode_glb_textures(glb, dst, overwrite=overwrite)

    @classmethod
    def dedupe_glb_images(cls, glb: GlbTarget) -> Dict[str, int]:
        """Collapse byte-identical embedded images onto one copy.

        FBX2glTF embeds per MATERIAL, so two DCC materials wiring one texture
        file arrive as two images with identical bytes -- and glTF has no
        reason to keep both, since a texture names an image by index and any
        number may name the same one. The session's ``image_digests`` dedupe
        cannot reach this: it is write-side, stopping a WRITER from appending a
        payload already embedded, and by the time it runs the converter's own
        pair is already in the file. Measured on a production assembly: two
        duplicate pairs, 154.7 KB of a delivered 5.9 MB -- and, because this
        runs before :meth:`optimize_glb_textures`, two full-size decodes,
        resizes and re-encodes that bought nothing.

        Content-addressed, never name-addressed, for the same reason
        ``image_digests`` is: the copies arrive by different routes and their
        names are the one thing that may lie in either direction -- two
        different maps can share a name, and one map can carry two.

        Every texture pointing at a dropped image is rebound to the survivor
        (``source`` and every entry of :attr:`TEXTURE_CONTAINER_EXTENSIONS`,
        the same set `image_for_texture` resolves a binding through), as is
        every scene-sidecar reference to it; then the orphaned images and their
        exclusive bufferViews are reclaimed by
        :meth:`prune_glb_unreferenced_textures` -- which already owns index
        remapping and BIN repacking, so this pass only has to decide WHAT is
        redundant. Textures themselves are kept: two textures sampling one
        image may still differ by sampler, and collapsing them is a separate
        question this pass does not answer.

        Parameters:
            glb: Path to a ``.glb``, modified in place, or an open session.

        Returns:
            ``{"images": n, "bytes": n}`` -- images dropped and BIN payload
            reclaimed. A file with nothing to collapse is not rewritten.
        """
        return cls._images.dedupe_glb_images(glb)

    @classmethod
    def prune_glb_unreferenced_textures(cls, glb: GlbTarget) -> Dict[str, int]:
        """Drop textures no material samples, and the images/bufferViews only they used.

        The applier-tail sweep. Every channel writer here REBINDS a slot to the
        image it embeds and leaves whatever that slot named before in place --
        which for the ORM repack is FBX2glTF's own ``ao_met_rough_<mat>``
        packing, a full-size PNG in the BIN chunk. Measured on a production
        delivery (HOOKS_PINS.glb): 4 images, 1 unreferenced, 2 MB of dead
        payload the reviewer flagged as an orphaned texture -- one per repacked
        material, every export. Writers cannot prune for themselves: a texture
        is only provably dead once EVERY writer on the session has run, and
        dropping an image renumbers everything after it.

        Referenced means sampled by a material: any ``textureInfo`` in the
        material tree (a dict under a key ending in ``Texture`` with an integer
        ``index`` -- the spec's own naming for the core slots and every
        ``KHR_materials_*`` extension). Images are kept when a surviving
        texture reads them through ``source`` or an extension source
        (``KHR_texture_basisu``, ``EXT_texture_webp``). A bufferView is dropped
        only when the pruned images were its ONLY readers -- FBX2glTF does point
        two images at one view, and a view could in principle be shared with an
        accessor. Every surviving index is remapped in place: texture indices
        across the material tree and the session's embed cache, image indices
        in ``textures``, and ``bufferView`` keys anywhere in the document (the
        key is spec-uniform, so a generic walk covers accessors, sparse
        indices/values, images and compression extensions alike). The BIN is
        rebuilt from the surviving views only, 4-byte padded like every
        repack here.

        Runs after the materials are stated, and again wherever a later
        applier unbinds an image. Safe to run standalone on any GLB; a file
        with nothing to drop is not rewritten.

        Returns:
            ``{"textures": n, "images": n, "bytes": n}`` -- what was dropped;
            ``bytes`` is BIN payload reclaimed (a data-URI image counts 0 here,
            its saving shows up in the JSON chunk).
        """
        return cls._images.prune_glb_unreferenced_textures(glb)

    # ----------------------------------- _gltf2fbx.py: glTF -> FBX with no DCC

    GLTF_EXTENSIONS = GLTF_EXTENSIONS
    GLTF_UNDECODABLE_EXTENSIONS = GLTF_UNDECODABLE_EXTENSIONS

    @classmethod
    def gltf_to_fbx(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        texture_dir: Optional[str] = None,
        include_animation: bool = True,
        fps: Optional[float] = None,
        overwrite: bool = False,
        report: Optional[Dict[str, Any]] = None,
        records: bool = False,
    ) -> str:
        """Convert a ``.glb`` / ``.gltf`` to a binary FBX -- no DCC involved.

        Writes the FBX an application with no glTF importer reads (see the
        module docstring for what crosses and what does not), and the material
        images as files in *texture_dir*. Maya takes a glTF whole through
        :meth:`gltf_to_ma`.

        Parameters:
            src: The glTF container.
            dst: Output FBX path; defaults to *src* with ``.fbx``.
            texture_dir: Where the images are written, each named for the map
                type it feeds; defaults to ``<dst stem>_textures`` beside *dst*.
                KTX2 images are decoded to PNG through KTX-Software's ``ktx``
                (:meth:`Ktx2Encoder.decode`); without it they are skipped and
                reported, and the geometry still converts.
            include_animation: Write each animation as a take, the first the
                current one.
            fps: The rate keys are resampled at where they must be (cubic
                splines; slerped rotation between sparse keys). ``None`` reads
                it off the key spacing, else 24.
            overwrite: Replace an existing *dst*.
            report: Filled with counts (nodes, meshes, materials, textures,
                textures_missing, skins, keys, lod_groups), ``animation`` (the
                current take), ``takes`` (each name), ``fps`` and ``skipped``
                (what was not carried, by kind).
            records: Write the delivery the glTF is, as a Scene Exporter's own
                FBX: every record the glTF holds, its materials as the
                ``materials`` record beside them, the note, every file a record
                names embedded, the nodes' custom properties, and objects and
                takes under the glTF's own names. A USD's way to an FBX is
                :meth:`usd_to_glb`, then this.

        Returns:
            The FBX path.

        Raises:
            FileNotFoundError: *src* does not exist.
            FileExistsError: *dst* exists and *overwrite* is False.
            ValueError: *src* is not a glTF container, or requires an
                extension whose geometry cannot be decoded here
                (:data:`GLTF_UNDECODABLE_EXTENSIONS`).
        """
        return _GltfToFbx.gltf_to_fbx(
            src,
            dst,
            texture_dir=texture_dir,
            include_animation=include_animation,
            fps=fps,
            overwrite=overwrite,
            report=report,
            records=records,
        )

    @classmethod
    def gltf_to_ma(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        texture_dir: Optional[str] = None,
        include_animation: bool = True,
        fps: Optional[float] = None,
        up_axis: str = "y",
        overwrite: bool = False,
        report: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Convert a ``.glb`` / ``.gltf`` to a Maya ASCII scene -- no Maya involved.

        The same reading :meth:`gltf_to_fbx` writes an FBX of, stated in Maya's own
        nodes, so Maya opens it with no importer between and nothing to repair. The clips
        that agree play; each other is written whole beside them, for an importer to park
        (:class:`~pythontk.KeyStash`).

        Parameters:
            src: The glTF container.
            dst: Output path; defaults to *src* with ``.ma``.
            texture_dir: As :meth:`gltf_to_fbx`.
            include_animation: Write its clips.
            fps: The rate keys are resampled at where they must be, and the file's time
                unit; ``None`` reads it off the file.
            up_axis: ``"y"`` or ``"z"``: the up axis of the scene it is for (a ``.ma``
                is read in the session's own, whatever it was written in).
            overwrite: Replace an existing *dst*.
            report: As :meth:`gltf_to_fbx`, with the clips ``playing`` and ``parked``.

        Returns:
            The ``.ma`` path.

        Raises:
            FileNotFoundError, FileExistsError, ValueError: As :meth:`gltf_to_fbx`.
        """
        from pythontk.file_utils.mesh_convert._gltf2ma import GltfToMa

        return GltfToMa.gltf_to_ma(
            src,
            dst,
            texture_dir=texture_dir,
            include_animation=include_animation,
            fps=fps,
            up_axis=up_axis,
            overwrite=overwrite,
            report=report,
        )

    @classmethod
    def usd_to_glb(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        lods: bool = True,
        sidecar: Optional[Dict[str, Any]] = None,
        rendering: Optional[Mapping[str, Mapping[str, Any]]] = None,
        data_export: Optional[Dict[str, Any]] = None,
        lightmaps: bool = True,
        lightmap_dirs: Sequence[str] = (),
        shadow_dirs: Sequence[str] = (),
        report: Optional[Dict[str, Any]] = None,
        hdr_codec: Any = None,
        lights: Optional[Sequence[Mapping[str, Any]]] = None,
        track_files: Optional[Callable[[List[str]], Iterable[Tuple[str, str]]]] = None,
    ) -> str:
        """Write the USD stage at *src* as a GLB -- no DCC involved.

        What the stage composes, as glTF states it: meters and +Y up (the
        stage's ``metersPerUnit`` and up axis conformed on the root nodes),
        each polygon as triangles wound as USD winds them, each
        ``materialBind`` subset a primitive wearing its bound material
        (double-sided where the mesh is), UVs flipped to glTF's top-left
        origin, an instance's mesh written once and reused, a transform holding
        one unmoved mesh as that mesh's node, and each ``LOD`` variant set a
        ``MSFT_lod`` group. The materials are the ones its meshes wear, as
        ``UsdMaterials`` reads them, their maps embedded.

        What moves is a clip per shot the stage's ``animation`` record ranges,
        each starting at 0, else one clip over the stage's range
        (:attr:`DEFAULT_CLIP_NAME`): transforms, skeletons and blend shapes.
        Cameras are carried, each ``userProperties:`` value as its node's
        ``extras``, and a delivered package's records, sounds and maps as its
        FBX's GLB carries them (the passes :meth:`fbx_to_glb` runs). Each
        light is glTF's ``KHR_lights_punctual`` light by the one rule
        (``LightStatement.punctual``), held as the GLB converted from the
        scene's FBX holds it: on a ``<node>_light`` child turned from its
        node's -Y to glTF's -Z. A light glTF has no form for (one with a
        surface, a dome, one of negative intensity) is named, once per file, by its path
        (:attr:`LIGHTS_LEFT_OUT`). Not carried, and said once per file: point
        instancers, shapes that are no mesh, subdivision, and a value that
        changes over time any other way (a light's too).
        Needs ``pxr`` (``pythontk[usd]``, or a host's own).

        Parameters:
            src: The stage's root layer (any USD format, ``.usdz`` included).
            dst: The GLB's path (default: beside *src*, ``<stem>.glb``).
            lods: Expand each ``LOD`` variant set into a ``MSFT_lod`` group;
                off, the selected variant alone is written.
            sidecar, rendering, data_export, lightmaps, lightmap_dirs,
            shadow_dirs, report, hdr_codec, lights, track_files: What the
                delivery's passes take, as :meth:`fbx_to_glb` does. *report*
                also names the lights left out (``lights_left_out``), which
                are then not logged.

        Returns:
            The GLB's path.

        Raises:
            FileNotFoundError: No file at *src*.
            RuntimeError: ``pxr`` cannot read it (its ``Tf.ErrorException``).
        """
        from pythontk.file_utils.mesh_convert._usd2glb import _UsdToGlb

        return _UsdToGlb.usd_to_glb(
            cls,
            src,
            dst,
            lods=lods,
            report=report,
            sidecar=sidecar,
            rendering=rendering,
            data_export=data_export,
            lightmaps=lightmaps,
            lightmap_dirs=lightmap_dirs,
            shadow_dirs=shadow_dirs,
            hdr_codec=hdr_codec,
            lights=lights,
            track_files=track_files,
        )

    # ------------------------- _routes.py: the conversions, declared once

    #: Every format a step reads or writes, by name: ``{name: FileFormat}``,
    #: each with its label and its extensions (the first the one written),
    #: read from its reader's own table (``CadImport.EXTENSIONS``,
    #: ``USD_EXTENSIONS``, ``GLTF_EXTENSIONS``).
    FORMATS = FORMATS
    #: Each conversion made in one call, a :class:`ConversionStep`: the
    #: format it reads, the one it writes, the method that makes it, whether
    #: it writes a folder of its own, and the class of the Python package it
    #: needs. Every other conversion is a chain of these (:meth:`route`).
    STEPS = STEPS

    @classmethod
    def format_of(cls, path: str) -> Optional[str]:
        """The :attr:`FORMATS` name of the file at *path*, read off its
        extension (any case), or None for a file of no format a step reads
        or writes."""
        return cls._routes.format_of(path)

    @classmethod
    def sources(cls) -> Tuple[str, ...]:
        """The formats MeshConvert converts from, in :attr:`STEPS`' order:
        ``("fbx", "cad", "usd", "glb")``."""
        return cls._routes.sources()

    @classmethod
    def targets(cls, source: Optional[str] = None) -> Tuple[str, ...]:
        """The formats MeshConvert converts to, in :attr:`STEPS`' order.

        Parameters:
            source: A format name: only those a :meth:`route` reaches from it
                (never *source* itself). None: every format a step writes.

        Raises:
            ValueError: *source* is no :attr:`FORMATS` name.
        """
        return cls._routes.targets(source)

    @classmethod
    def route(cls, source: str, target: str) -> Tuple[ConversionStep, ...]:
        """The shortest chain of :attr:`STEPS` from *source* to *target*:
        ``route("cad", "fbx")`` is ``cad_to_glb``, then ``gltf_to_fbx``.

        Raises:
            ValueError: Either is no :attr:`FORMATS` name, or no chain joins
                them (*source* is *target*, or nothing reads what it writes),
                saying what *source* converts to.
        """
        return cls._routes.route(source, target)

    @classmethod
    def convert(
        cls,
        src: str,
        to: str,
        *,
        progress: Optional[Callable[..., Optional[bool]]] = None,
        **options: Mapping[str, Any],
    ) -> str:
        """Convert the file at *src* to the format *to*, by the :meth:`route`
        from its own (:meth:`format_of`) -- no DCC involved.

        Each step is the method its :attr:`STEPS` row names, called with the
        options given under that name; a step the route does not take ignores
        its options. Where a step writes:

        * a file between two steps goes to a scratch folder
          (``TempArtifacts.scoped``), removed once the route is done: written
          beside the source, it could replace a file of the person's;
        * a step that writes a folder of its own (``cad_to_glb``: the record,
          a mesh per part and the GLB, in ``<stem>_cad``) writes it where it
          always does, and the next step writes beside what it made;
        * the last step writes where it writes by default, beside its input
          and named after it, or, after a scratch file, beside *src* and named
          after it. A ``dst`` in its options wins.

        Example:
            >>> MeshConvert.convert("C:/parts/pump.step", "fbx",
            ...     cad_to_glb={"profiles": CadImport.levels([0.005, 0.1])},
            ...     gltf_to_fbx={"overwrite": True})
            'C:/parts/pump_cad/pump_lods.fbx'

        Parameters:
            src: The source file.
            to: The format to write, a :attr:`FORMATS` name (``"fbx"``).
            progress: What :meth:`conversions` hands a step a package added;
                none of this engine's own reports any.
            **options: ``{step method: its keyword arguments}``, as each
                step takes them (``fbx_to_glb={"overwrite": True}``).

        Returns:
            The path written.

        Raises:
            TypeError: An option names no step.
            ValueError: *src* is of no format a step reads, or no route
                reaches *to* from it.
            Whatever a step raises (``FileExistsError`` where its own
            ``overwrite`` is off, a missing package's ``RuntimeError``).
        """
        return cls._routes.convert(src, to, progress=progress, **options)

    @classmethod
    def conversions(cls) -> FileConversions:
        """This engine's conversions and those installed packages add
        (:meth:`FileConversions.installed`), in one planner: what a front end
        offers. :meth:`route` and :meth:`convert` know this engine's alone, so a
        script gets the same answer whatever is installed.

        Example:
            >>> planner = MeshConvert.conversions()
            >>> planner.convert("C:/scenes/crate.fbx", "glb", fbx_to_glb={"overwrite": True})
            'C:/scenes/crate.glb'
        """
        return FileConversions(
            ConversionTable(cls.FORMATS, cls.STEPS), *FileConversions.installed(), owner=cls
        )
