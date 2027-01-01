# !/usr/bin/python
# coding=utf-8
"""The FBX2glTF CLI driver behind :meth:`MeshConvert.fbx_to_glb`, and the
repairs its output needs.

Resolves (or installs) the pinned godotengine/FBX2glTF binary, sizes the
conversion's timeout from the FBX, runs it, and drives every post-conversion
pass on one edit session. The spec-validity repairs of what the converter
itself writes -- unbound skins, skin skeleton roots, tangent handedness,
non-finite animation keys -- live here with it.

One job of :class:`MeshConvert`, composed in ``_mesh_convert.py``; it reaches
the other passes through the facade it holds (``self._mc``).
"""

import logging
import math
import os
import platform as _platform
import shlex
import shutil
import struct
import subprocess
from time import perf_counter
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

from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit, GlbTarget
from pythontk.file_utils.mesh_convert.glb.lods import GlbLods

if TYPE_CHECKING:
    from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

logger = logging.getLogger(__name__)

# godotengine/FBX2glTF — single-binary FBX -> glTF/GLB converter, the same
# tool Godot 4 uses internally for FBX import. Pinned to v0.13.1.
FBX2GLTF_VERSION = "0.13.1"
FBX2GLTF_PLATFORMS = {
    "windows": {
        "url": f"https://github.com/godotengine/FBX2glTF/releases/download/v{FBX2GLTF_VERSION}/FBX2glTF-windows-x86_64.zip",
        "type": "zip",
        "executable": "FBX2glTF-windows-x86_64",
    },
    "linux": {
        "url": f"https://github.com/godotengine/FBX2glTF/releases/download/v{FBX2GLTF_VERSION}/FBX2glTF-linux-x86_64.zip",
        "type": "zip",
        "executable": "FBX2glTF-linux-x86_64",
        "arch": "x86_64",  # no arm64 Linux build is published
    },
    "darwin": {
        "url": f"https://github.com/godotengine/FBX2glTF/releases/download/v{FBX2GLTF_VERSION}/FBX2glTF-macos-x86_64.zip",
        "type": "zip",
        "executable": "FBX2glTF-macos-x86_64",
    },
}


class _Fbx2Gltf:
    """FBX2glTF driver: install, timeouts, :meth:`fbx_to_glb`, output repairs.

    A private part of :class:`MeshConvert`; call it through the facade.
    """

    TOOL_NAME = "fbx2gltf"
    #: The pinned godotengine/FBX2glTF release this class downloads and drives
    #: -- public here so a UI can name it without importing this module's path.
    FBX2GLTF_VERSION = FBX2GLTF_VERSION
    #: FLOOR for a conversion, in seconds. Kept at the historical value so no
    #: small file converts on a shorter leash than before; the effective budget
    #: for a large one is derived by :meth:`conversion_timeout`.
    DEFAULT_TIMEOUT = 300
    #: Seconds of conversion budget allowed per MB of input FBX. Measured on a
    #: production assembly (250 MB FBX, 757 meshes, 98k triangles, 30 embedded
    #: textures): ~0.8 s/MB with the machine otherwise idle. 3 s/MB was that
    #: with room for a workstation doing something else -- and a second
    #: incident (2026-08-31: a 173 MB assembly timed out at 495s while a test
    #: suite shared the machine) blew through it, discarding another finished
    #: export's GLB. The asymmetry only sharpens with margin: a generous
    #: budget merely delays the report of a genuinely hung process, a tight
    #: one discards a deliverable.
    TIMEOUT_SECONDS_PER_MB = 10.0
    #: Seconds of budget per node-frame FBX2glTF bakes. Size is a WEAK proxy
    #: for its cost: the converter evaluates every node at every frame of
    #: every take (:attr:`CONVERSION_BAKE_FPS`) whether or not the node is
    #: animated, so a scene's bake cost is nodes x frames. Measured on a
    #: production assembly: 2485 nodes x 1591 frames (3.95M node-frames,
    #: counted at 24 fps) took ~250 s of a ~400 s conversion -- and a 12 MB
    #: TEXTURELESS export of the same scene, budgeted 300 s by size alone,
    #: timed out and lost the push. ~63 us per node-frame measured; this is
    #: that with the same ~5x margin the per-MB term carries (~6x at the real
    #: 30 fps bake).
    TIMEOUT_SECONDS_PER_NODE_FRAME = 3e-4
    #: The converter's default bake rate (``bake30``): measured 2026-10-31, a
    #: 24 fps file and a 30 fps file both bake at 1/30 s.
    CONVERSION_BAKE_FPS = 30.0
    #: ``timeout=AUTO_TIMEOUT`` (the default) derives the budget from the input.
    #: Negative because no real timeout can be, so it cannot collide with a
    #: caller's value -- and unlike ``None`` it is not already meaningful to
    #: ``subprocess.run``, where None means "wait forever".
    AUTO_TIMEOUT = -1.0

    def __init__(self, mc: type) -> None:
        self._mc = mc  # the facade class: every name it exposes is read through it

    def conversion_timeout(self, src: str, fbx: Optional["FbxFile"] = None) -> float:
        try:
            megabytes = os.path.getsize(src) / (1024 * 1024)
        except OSError:
            megabytes = 0.0
        node_frames = self._mc.bake_node_frames(src, fbx=fbx)
        return float(
            max(
                self._mc.DEFAULT_TIMEOUT,
                megabytes * self._mc.TIMEOUT_SECONDS_PER_MB,
                node_frames * self._mc.TIMEOUT_SECONDS_PER_NODE_FRAME,
            )
        )

    def bake_node_frames(self, src: str, fbx: Optional["FbxFile"] = None) -> int:
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

        if fbx is None:
            fbx = self._read_curves(src)
        nodes = fbx.objects_census().get("Model", 0)
        spans = {take: last - first for take, (first, last) in fbx.take_spans().items()}
        for take in (fbx.section("Takes") or {}).get("children", []):
            props = take.get("props") or [b""]
            name = (
                props[0].decode("utf-8", "replace")
                if isinstance(props[0], bytes)
                else ""
            )
            if take.get("name") != "Take" or name in spans:
                continue
            for child in take.get("children", []):
                if (
                    child.get("name") == "LocalTime"
                    and len(child.get("props", [])) >= 2
                ):
                    start, end = child["props"][:2]
                    if isinstance(start, int) and isinstance(end, int) and end > start:
                        spans[name] = (end - start) / FbxFile.TICKS_PER_SECOND
        return int(nodes * sum(spans.values()) * self._mc.CONVERSION_BAKE_FPS)

    @staticmethod
    def _read_curves(src: str) -> "FbxFile":
        """*src* parsed for what a conversion reads of it -- its census and
        each curve's key extent, never its media -- or an EMPTY file when it
        cannot be read, so each reader degrades to "nothing measured" rather
        than raising: the budget falls back to the size, and no clip is
        noted with its take."""
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

        try:
            return FbxFile.load(src, span_arrays=("KeyTime",), raw_payloads=False)
        except (OSError, ValueError) as error:
            logger.debug("FBX curves not read: %s", error)
            return FbxFile(src, 0, [])

    def _platform_exe_name(self) -> str:
        """Return the FBX2glTF binary name for the current platform."""
        plat = _platform.system().lower()
        info = FBX2GLTF_PLATFORMS.get(plat)
        if not info:
            raise LookupError(f"FBX2glTF: unsupported platform '{plat}'")
        return info["executable"]

    def resolve_binary(
        self,
        required: bool = True,
        auto_install: bool = False,
        prompt: Union[bool, Callable[[str], bool]] = True,
    ) -> Optional[str]:
        platform_exe = self._mc._platform_exe_name()
        # Try platform-specific binary name first (matches release zip),
        # then plain "FBX2glTF" for users who renamed it.
        for candidate in (platform_exe, "FBX2glTF"):
            on_path = shutil.which(candidate)
            if on_path:
                return on_path

        from pythontk.core_utils.app_installer import AppInstaller

        managed = AppInstaller.get_path(
            self._mc.TOOL_NAME,
            executable=platform_exe,
            add_to_path=True,
            version=FBX2GLTF_VERSION,
        )
        if managed:
            return managed

        if not auto_install:
            if required:
                raise FileNotFoundError(
                    f"FBX2glTF not found on PATH (looked for {platform_exe!r}). "
                    "Pass auto_install=True to download it."
                )
            return None

        answer = AppInstaller.consent(
            prompt,
            f"FBX2glTF v{FBX2GLTF_VERSION} is not installed. "
            "Download to ~/.pythontk/tools/ now?",
        )
        if answer is None:
            # No interactive console (CI, GUI host, pythonw.exe, etc.).
            # Refuse to silently download — caller must opt-in via prompt=False.
            if required:
                raise FileNotFoundError(
                    "FBX2glTF is not installed and no interactive console "
                    "is available to confirm the download. Pass "
                    "prompt=False to install non-interactively."
                )
            return None
        if not answer:
            if required:
                raise FileNotFoundError("User declined FBX2glTF installation.")
            return None

        try:
            return AppInstaller.ensure(
                self._mc.TOOL_NAME,
                platforms=FBX2GLTF_PLATFORMS,
                executable=platform_exe,
                version=FBX2GLTF_VERSION,
                progress_callback=AppInstaller.progress_of(prompt),
            )
        except (RuntimeError, OSError, LookupError) as exc:
            if required:
                raise
            logger.warning("FBX2glTF install failed: %s", exc)
            return None

    def _converter_input(self, src: str, store: Any, hidden: bool) -> str:
        """The FBX that FBX2glTF reads: *src*, or its copy in *store* without
        the sounds it crashes on (:meth:`FbxMedia.drop_sounds`), each light
        named apart from the others, which it would merge
        (:meth:`FbxMedia.name_lights`), what rests *hidden*, of which it reads
        nothing, shown, and every grayscale embed expanded
        (:meth:`FbxMedia.expand_grayscale`).

        A failure costs a warning, never the conversion: the file converts as
        it did before. A source that is not a binary FBX (an ASCII export) is
        read as it is, since the payload writer cannot re-emit one.
        """
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        if not FbxFile.is_fbx(src):
            return src
        silent = store.path(extension=".fbx")
        try:
            FbxMedia.drop_sounds(src, silent)
        except Exception as exc:  # noqa: BLE001 -- the conversion still runs
            logger.warning(
                "The FBX's sounds not set aside (%s): FBX2glTF crashes on them.", exc
            )
        if os.path.isfile(silent):
            src = silent
        named = store.path(extension=".fbx")
        try:
            if FbxMedia.name_lights(src, named):
                src = named
        except Exception as exc:  # noqa: BLE001 -- the conversion still runs
            logger.warning(
                "The FBX's lights not named apart (%s): FBX2glTF takes two lights of one name and type for one.",
                exc,
            )
        shown = store.path(extension=".fbx")
        try:
            if hidden and FbxMedia._surgery._show_hidden(src, shown):
                src = shown
        except Exception as exc:  # noqa: BLE001 -- the conversion still runs
            logger.warning("The FBX's hidden objects not shown (%s): FBX2glTF makes an empty node of each.", exc)
        copy = store.path(extension=".fbx")
        try:
            outcome = FbxMedia.expand_grayscale(src, copy)
        except Exception as exc:  # noqa: BLE001 -- the conversion still runs
            logger.warning(
                "Grayscale texture expansion skipped (%s): FBX2glTF packs a "
                "grayscale roughness or metallic map as white.",
                exc,
            )
            return src
        if not outcome["expanded"]:
            return src
        logger.info(
            "FBX2glTF input: %d of %d embedded image(s) grayscale, expanded to "
            "RGB so the packed ORM texture keeps their values.",
            outcome["expanded"],
            outcome["images"],
        )
        return copy

    def fbx_to_glb(
        self,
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
        src_abs = os.path.abspath(src)
        if not os.path.isfile(src_abs):
            raise FileNotFoundError(f"FBX source not found: {src_abs}")
        if os.path.splitext(src_abs)[1].lower() != ".fbx":
            raise ValueError(f"Expected .fbx input, got: {src_abs}")

        if dst is None:
            dst = os.path.splitext(src_abs)[0] + ".glb"
        elif not dst.lower().endswith(".glb"):
            dst = dst + ".glb"
        dst_abs = os.path.abspath(dst)

        if os.path.exists(dst_abs) and not overwrite:
            raise FileExistsError(
                f"GLB output already exists: {dst_abs}. Pass overwrite=True to replace."
            )
        from pythontk.file_utils._file_utils import FileUtils

        if FileUtils.is_locked(dst_abs):
            # Asked BEFORE the conversion: Windows refuses to replace a file a
            # viewer or a sync client holds open, and the move that ends a
            # conversion -- minutes in -- is the costliest place to learn it.
            raise PermissionError(
                FileUtils.describe_lock(dst_abs)
                or f"GLB output is held open by another process: {dst_abs}"
            )

        os.makedirs(os.path.dirname(dst_abs) or ".", exist_ok=True)

        binary = self._mc.resolve_binary(
            required=True, auto_install=auto_install, prompt=prompt
        )

        # The input's curves, parsed ONCE for every reader of them -- the
        # budget, the takes' offsets and spans --
        # because a production FBX takes seconds to parse (8 s, a 133 MB
        # Maya assembly, 2026-10-04) and each reader parsed it again. Released
        # before the converter runs.
        auto = timeout is not None and timeout < 0
        fbx = self._read_curves(src_abs)
        # Where the converter puts each clip's t=0, off the same parse: the
        # render effects' curves ride the record in seconds from each take's
        # declared start, and the converter opens a clip on the take's first
        # key floored to its grid, so each take's curves shift by the
        # difference (``_Visibility.record_curves``).
        effect_offsets: Dict[str, float] = {}
        if fbx is not None:
            try:
                effect_offsets = self._clip_offsets(fbx, self._bake_fps(extra_args or ()))
            except Exception as exc:  # noqa: BLE001 -- the effects, not the file
                logger.warning("Take offsets not read: %s", exc)
        # Each declared take's span, off the same parse: every take is a clip
        # of its name spanning its window, the still ones the converter drops
        # and the ones it cuts short included (``_Animation.take_clip_spans``).
        take_spans: Dict[str, float] = {}
        if fbx is not None:
            try:
                take_spans = self._mc._animation.take_clip_spans(
                    fbx, bake_fps=self._bake_fps(extra_args or ())
                )
            except Exception as exc:  # noqa: BLE001 -- the spans, not the file
                logger.warning("Take windows not read: %s", exc)
        if auto:
            # The default. An explicit number wins outright (a caller that says
            # 60 means 60) and ``None`` still means no limit.
            timeout = self._mc.conversion_timeout(src_abs, fbx=fbx)
        # The file's own materials, off the same parse: the materials pass
        # below needs a few hundred bytes of it, never the parse itself.
        own_materials = None
        if fbx is not None and fbx.roots:
            try:
                own_materials = self._mc._fbx_materials._read_statements(fbx)
            except Exception as exc:  # noqa: BLE001 -- the pass parses it then
                logger.debug("FBX materials not read with the curves: %s", exc)
        # Whether an object rests hidden, of which the converter reads nothing, and when the file
        # shows it, off the same parse: shown to the converter, that alone hides it.
        hidden, own_curves = False, []
        if fbx is not None:
            try:
                own_curves = self._mc._visibility.fbx_curves(fbx)
                hidden = not all(map(fbx._shown, fbx.user_properties("Visibility")))
            except Exception as exc:  # noqa: BLE001 -- the hidden objects, not the file
                logger.warning("When the FBX shows its objects was not read, so those hidden at rest are left out: %s", exc)
        # The LOD groups' switch heights, off the same parse: a few floats.
        lod_heights = None
        if fbx is not None and fbx.roots:
            try:
                from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

                lod_heights = FbxMedia.lod_heights(fbx)
            except Exception as exc:  # noqa: BLE001 -- the default ladder then
                logger.warning("FBX LOD thresholds not read (%s): its groups switch at the default ladder.", exc)
        del fbx

        # FBX2glTF wants the output base WITHOUT extension; --binary forces .glb.
        # --user-properties copies FBX user properties into per-node glTF
        # ``extras`` (measured against v0.13.1 + Maya 2025: the DataNodes
        # ``data_export`` channels arrive with it and are silently dropped
        # without). A carrier must not drop data another carrier deliberately
        # embedded, and the flag is a no-op on an FBX with no user properties.
        # FBX2glTF writes into a store of this call's own, and its GLB replaces
        # *dst* only once the converter has succeeded: deleting *dst* up front
        # meant a conversion that failed or timed out -- minutes in, on a
        # production assembly -- also cost the file it was to replace, and in a
        # synced export folder that deletion reached every copy.
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        converted = TempArtifacts("fbx2gltf_output", policy="scoped")
        output_base = os.path.join(
            converted.dir_path(), os.path.splitext(os.path.basename(dst_abs))[0]
        )
        cmd = [
            binary,
            "-i",
            src_abs,
            "-o",
            output_base,
            "--binary",
            "--user-properties",
        ]
        if extra_args:
            cmd.extend(extra_args)

        # The SDK's import EXTRACTS every embedded texture into `<stem>.fbm`
        # beside the FBX it reads -- payload-sized (311 MB on a production
        # assembly), never read again once the GLB holds the images, and left
        # in whatever folder the input sits in: a synced export folder, or the
        # temp dir beside a pipeline's scratch copy. A store of this call's own
        # keeps it here; a caller naming its own directory keeps that one.
        media = TempArtifacts("fbx2gltf_media", policy="scoped")
        # Either CLI spelling counts: a second option beside the caller's
        # `--fbx-temp-dir=DIR` is a duplicate the parser can refuse.
        if not any(arg.split("=", 1)[0] == "--fbx-temp-dir" for arg in cmd):
            cmd += ["--fbx-temp-dir", media.dir_path()]

        # The converter reads a copy without sounds and with its grayscale embeds
        # expanded, released as soon as it is done reading. Made inside the try: an
        # interrupted copy must not strand a full-size copy, or the stores above.
        staged = TempArtifacts("fbx2gltf_input", policy="scoped")
        # Timed in two halves, because they answer different questions: the
        # converter is the push on a production assembly (87% of it, measured
        # by hand before this was recorded), and what moves it lives on the
        # DCC side -- the take, the node count -- while the passes are ours.
        started = perf_counter()
        try:
            cmd[cmd.index("-i") + 1] = self._converter_input(src_abs, staged, hidden)
            logger.debug("FBX2glTF: %s", shlex.join(cmd))
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    errors="replace",
                    check=False,
                    timeout=timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"FBX2glTF timed out after {timeout}s converting {src_abs}"
                ) from exc
            finally:
                media.cleanup()
                staged.cleanup()

            if result.returncode != 0:
                raise RuntimeError(
                    f"FBX2glTF failed converting {src_abs} (exit={result.returncode}):\n"
                    f"  cmd: {shlex.join(cmd)}\n"
                    f"  stdout: {result.stdout}\n"
                    f"  stderr: {result.stderr}"
                )
            produced = output_base + ".glb"
            if not os.path.isfile(produced):
                raise RuntimeError(
                    f"FBX2glTF exited 0 but its GLB was not created ({produced}); {dst_abs} is unchanged.\n"
                    f"  stdout: {result.stdout}"
                )
            # Copied to a sibling of dst and swapped in by one atomic replace. A
            # move is not that: the store is in the system temp dir, usually on
            # another volume, where a move copies straight over dst -- as it
            # does on any volume on Windows, whose rename refuses an existing
            # file -- so a disk-full or I/O error part way through a
            # multi-hundred-MB GLB left the deliverable truncated.
            FileUtils.copy_file(
                produced, os.path.dirname(dst_abs), os.path.basename(dst_abs)
            )
        finally:
            converted.cleanup()
            media.cleanup()
            staged.cleanup()
        converted_at = perf_counter()

        # One post-conversion edit session for everything that touches the
        # JSON chunk: the alpha repair and (when given) the scene sidecar.
        # The alpha repair keeps its own guard so its failure never costs the
        # sidecar, and neither ever costs the successful conversion. Several
        # passes read one record (the prune, the manifest and the carry read
        # the shots), so each refusal is said once in the session.
        try:
            with self._mc.open_glb(dst_abs) as edit, self._mc._sidecar.said_once():
                # FIRST, on the converter's own output: FBX2glTF merges
                # identical vertices across meshes and hands a later skinned
                # mesh an earlier one's weights, which only the FBX it read
                # still holds right. Self-gating: the FBX is read only when a
                # skinned mesh shares a vertex position with another mesh.
                try:
                    self._mc.restore_glb_skin_weights(edit, src_abs)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("GLB skin weight restore skipped: %s", exc)
                # On the converter's own output too, and before the key repair:
                # a node scaled flat on an axis has no rotation to decompose,
                # and the converter DROPS it -- the rest rotation and each
                # channel -- so only the FBX still holds it. It reads the
                # converter's key times (finite: frame indices) and needs the
                # animation the converter wrote for each take, which the repair
                # prunes once it drops that animation's last channel.
                # Self-gating: the FBX is read only when a node is flat.
                try:
                    self._mc.restore_glb_rotations(
                        edit, src_abs, fps=self._bake_fps(cmd)
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("GLB rotation restore skipped: %s", exc)
                # Ahead of every pass that reads a key: the converter bakes
                # each node's local matrix and decomposes it, and a degenerate
                # one (a zero scale) comes out a NaN rotation glTF forbids.
                self._state_lenses(edit, src_abs)
                # The converter turns a camera's node at rest, its children
                # with it, and none of its keys: such a camera rides a turned
                # child of its own, named before the lights name theirs.
                try:
                    self._hold_cameras(edit)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("GLB camera placement skipped: %s", exc)
                # On the converter's own output too: it copies an FBX light's
                # numbers as they are, and glTF means others by them. A caller
                # that asks for no light gets the converter's nodes as they are.
                unstated: List[str] = []
                if not strip_lights:
                    try:
                        unstated = self._mc.state_glb_lights(edit, src_abs)
                    except Exception as exc:  # noqa: BLE001
                        # All or nothing: the converter's numbers are not
                        # glTF's, so lights the pass could not convert leave
                        # the file, each named.
                        logger.warning("GLB lights left out, their source unread: %s", exc)
                        try:
                            unstated = self._mc.strip_glb_baked_lights(edit)
                        except Exception as inner:  # noqa: BLE001
                            logger.warning("GLB light strip skipped: %s", inner)
                try:
                    self._mc.fix_glb_nonfinite_keys(edit)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("GLB non-finite key repair skipped: %s", exc)
                try:
                    fixes = self._mc.fix_glb_phantom_opaque_alpha(edit)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("fix_glb_phantom_opaque_alpha skipped: %s", exc)
                    fixes = []
                for fx in fixes:
                    logger.info(
                        "fix_glb_phantom_opaque_alpha: %s baseColorFactor[3] %.3f -> %.3f (image: %s)",
                        fx["material"],
                        fx["old_alpha"],
                        fx["new_alpha"],
                        fx["image"],
                    )
                # Before every pass that reads or rewrites images, because it
                # RENUMBERS them: the sidecar's texture map and the optimizer's
                # per-image work both describe indices, and both would then
                # describe a file that no longer exists. Also the cheapest
                # point at which to remove work -- an image collapsed here is
                # one the texture pass never decodes.
                try:
                    self._mc.dedupe_glb_images(edit)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("dedupe_glb_images skipped: %s", exc)
                self._mc._delivery.state(
                    edit,
                    src_abs,
                    take_spans=take_spans,
                    effect_offsets=effect_offsets,
                    own_curves=own_curves,
                    own_materials=own_materials,
                    lod_heights=lod_heights,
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
                # Named once: in the report a caller says it from, else here.
                if report is not None:
                    report["lights_left_out"] = [*unstated, *(report.get("lights_left_out") or ())]
                elif unstated:
                    logger.info(self._mc.LIGHTS_LEFT_OUT.format(names=", ".join(unstated)))
        except Exception as exc:  # noqa: BLE001 — never let post-process kill a successful conversion
            logger.warning("GLB post-process skipped: %s", exc)

        if report is not None:
            report["timings"] = {
                "fbx2gltf": round(converted_at - started, 3),
                "passes": round(perf_counter() - converted_at, 3),
            }
        return dst_abs

    @staticmethod
    def _state_lenses(edit: "GlbEdit", src: str) -> None:
        """Each camera of *edit*, converted from the FBX *src*, as glTF states
        one. The converter brings a file of any unit to centimeters, then
        scales every position to meters and leaves the near and far planes. An
        orthographic view's it swaps too, and it states that view's size as
        the file's zoom, on both axes: glTF's are the view's half-width
        (``FbxWriter.ZOOM_WIDTH`` a zoom) and, by the film's aspect, its
        half-height. The aspect is read off *src*, for such a view alone."""
        from pythontk.file_utils.mesh_convert._fbx_writer import FbxWriter
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

        cameras = edit.gltf.get("cameras") or []
        edit.dirty = edit.dirty or bool(cameras)
        flat: Dict[int, Dict[str, Any]] = {}
        for index, camera in enumerate(cameras):
            lens = camera.get(camera.get("type")) or {}
            planes = {p: lens[p] * 0.01 for p in ("znear", "zfar") if p in lens}
            if camera.get("type") == "orthographic":
                flat[index] = lens
                if len(planes) == 2:
                    planes = dict(zip(("znear", "zfar"), sorted(planes.values())))
            lens.update(planes)
        if not flat:
            return
        try:
            aspects = FbxFile.load(src, raw_payloads=False).film_aspects()
        except (OSError, ValueError) as exc:  # a text FBX: the view stays square
            logger.warning("An orthographic camera's height is its width: %s", exc)
            aspects = {}
        nodes = edit.gltf.get("nodes") or []
        # The converter holds a camera on a node of its own, under the camera's.
        above = {child: i for i, node in enumerate(nodes) for child in node.get("children") or []}
        for i, node in enumerate(nodes):
            lens = flat.pop(node.get("camera"), None)
            if lens is None:
                continue
            names = [node.get("name"), nodes[above[i]].get("name") if i in above else None]
            lens["xmag"] *= FbxWriter.ZOOM_WIDTH * 0.01 / 2.0
            lens["ymag"] = lens["xmag"] / next((aspects[n] for n in names if aspects.get(n)), 1.0)

    #: The converter's turn of a camera's node at rest, from FBX's view axis
    #: (+X) to glTF's (-Z): -90 degrees about Y, as a quaternion (x, y, z, w).
    CAMERA_TURN = [0.0, -math.sqrt(0.5), 0.0, math.sqrt(0.5)]
    #: What a camera's own child is named after its node (``<node>_camera``).
    CAMERA_SUFFIX = "_camera"

    @classmethod
    def _hold_cameras(cls, edit: "GlbEdit") -> int:
        """Move each camera whose node has a child or a rotation key onto a
        child of its own, turned by :attr:`CAMERA_TURN`
        (``_Lights.turned_child``, as a light rides one), and return how many
        moved.

        The converter turns a camera's node at rest and none of its keys
        (measured on its output, 2026-12-09): what hangs under the camera
        stood turned with it (a part 0.447 m off), and a camera keyed in
        rotation looked 90 degrees off its view as it played. The node takes
        the turn off its rest and keeps its name, its children and its keys:
        the FBX's transform, which every record and clip naming it reads. A
        camera with neither keeps its node as written, its turn reaching
        nothing else. Run on the converter's own output; a second run changes
        nothing (a camera on a child of its own has neither)."""
        from pythontk.file_utils.mesh_convert._gltf_scene import _Gltf
        from pythontk.file_utils.mesh_convert._lights import _Lights
        from pythontk.math_utils.quaternion import Quaternion

        gltf = edit.gltf
        nodes = gltf.get("nodes") or []
        keyed = cls.rotation_keyed(gltf)
        moving = [i for i, node in enumerate(nodes) if "camera" in node and (node.get("children") or i in keyed)]
        if not moving:
            return 0
        taken = {node.get("name") for node in nodes}
        back = Quaternion.conjugate(cls.CAMERA_TURN)
        for index in moving:
            node = nodes[index]
            if "matrix" in node:  # column-major, as glTF states it; never keyed
                unturn = _Gltf.trs_matrix((0.0, 0.0, 0.0), back, (1.0, 1.0, 1.0))
                node["matrix"] = _Gltf.mul([float(v) for v in node["matrix"]], unturn)
            else:
                rest = node.get("rotation", Quaternion.IDENTITY)
                node["rotation"] = list(Quaternion.normalize(Quaternion.multiply(rest, back)))
            held = {"camera": node.pop("camera")}
            _Lights.turned_child(gltf, index, held, cls.CAMERA_TURN, cls.CAMERA_SUFFIX, taken)
        edit.dirty = True
        return len(moving)

    @staticmethod
    def rotation_keyed(gltf: Mapping[str, Any]) -> Set[int]:
        """The nodes *gltf*'s animations key in rotation: a camera on one is
        moved onto a child of its own (:meth:`_hold_cameras`)."""
        return {
            (channel.get("target") or {}).get("node")
            for animation in gltf.get("animations") or ()
            for channel in animation.get("channels") or ()
            if (channel.get("target") or {}).get("path") == "rotation"
        }

    @classmethod
    def held_camera(cls, node: Mapping[str, Any], child: Mapping[str, Any], index: int) -> Optional[int]:
        """The camera *child* holds where it is the one :meth:`_hold_cameras`
        would have moved off *node*, at *index* (``_Lights.is_turned_child``:
        the camera alone, turned by :attr:`CAMERA_TURN`, named
        ``<node>_camera``); else None. Whether the node kept another child or
        a rotation key, the other half of a move, is the caller's to ask
        (``GltfScene._cameras_held``). Reading the glTF back folds it
        back onto its node."""
        from pythontk.file_utils.mesh_convert._lights import _Lights

        camera = child.get("camera")
        if not isinstance(camera, int) or not _Lights.is_turned_child(
            node, child, "camera", cls.CAMERA_TURN, cls.CAMERA_SUFFIX, index
        ):
            return None
        return camera

    def _remove_glb_nodes(self, gltf: Dict[str, Any], doomed: Set[int]) -> List[str]:
        """Remove the nodes at the indices *doomed* names from *gltf*, every
        channel that animates one, and the samplers and accessors only those
        channels read (``GlbEdit._keep_channels``: a sampler left behind is a
        span every later pass reads -- the take holds, the presence gate's
        tail, the compaction -- and the file no longer plays); renumber every
        reference to the rest -- children, scenes, skins and channel targets
        (no record names a node by index). JSON only: the bytes
        the dropped accessors read are :meth:`GlbEdit.compact_bin`'s, which a
        caller holding the session runs. Returns the removed nodes' names, in
        file order."""
        nodes = gltf.get("nodes") or []
        remap: Dict[int, int] = {}
        kept: List[Dict[str, Any]] = []
        for index, node in enumerate(nodes):
            if index in doomed:
                continue
            remap[index] = len(kept)
            kept.append(node)

        def renumber(indices: Any) -> List[int]:
            return [remap[i] for i in indices if isinstance(i, int) and i in remap]

        for node in kept:
            if "children" in node:
                node["children"] = renumber(node["children"])
                if not node["children"]:
                    del node["children"]
        for scene in gltf.get("scenes") or []:
            if "nodes" in scene:
                scene["nodes"] = renumber(scene["nodes"])
        for skin in gltf.get("skins") or []:
            if "joints" in skin:
                skin["joints"] = renumber(skin["joints"])
            if isinstance(skin.get("skeleton"), int):
                skin["skeleton"] = remap.get(skin["skeleton"])
                if skin["skeleton"] is None:
                    del skin["skeleton"]
        # MSFT_lod names a group's lower levels by node index.
        GlbLods.renumber(kept, remap)

        def animates_doomed(channel: Dict[str, Any], _animation: Dict[str, Any]) -> bool:
            target = channel.get("target") or {}
            return target.get("node") in doomed or GlbEdit.pointed_node(target) in doomed

        _dropped, released = GlbEdit._keep_channels(gltf, animates_doomed)
        for animation in gltf.get("animations") or []:
            for channel in animation.get("channels") or []:
                target = channel.get("target") or {}
                if isinstance(target.get("node"), int):
                    target["node"] = remap[target["node"]]
                GlbEdit.repoint_node(target, remap)
        GlbEdit._drop_unreferenced(gltf, released)
        # No record follows the renumber: every record a GLB carries names its
        # nodes, never an index (RecordSpec.glb_verbatim).
        gltf["nodes"] = kept
        return [str(nodes[i].get("name") or i) for i in sorted(doomed)]

    @staticmethod
    def _node_user_property(node: Dict[str, Any], key: str) -> Any:
        """One user property off a node's extras, in either on-disk shape.

        FBX2glTF nests user properties under ``extras.fromFBX.userProperties``
        as ``{"type", "value"}`` records; a native glTF writer puts a plain
        value at ``extras[key]``.
        """
        return GlbEdit.user_property(node, key)

    #: Primitive extensions that name the primitive's attributes a second
    #: time -- Draco maps each to its compressed stream -- so an attribute
    #: dropped from ``attributes`` alone would leave the extension naming one
    #: that is gone. Same "bail rather than guess" contract as
    #: :attr:`_ACCESSOR_REFERRING_EXTENSIONS`.
    _ATTRIBUTE_REFERRING_EXTENSIONS = frozenset({"KHR_draco_mesh_compression"})

    def prune_glb_unused_skins(self, glb: GlbTarget) -> Dict[str, int]:
        counts = {"skins": 0, "attributes": 0, "bytes": 0}
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            nodes = gltf.get("nodes") or []
            skins = gltf.get("skins") or []
            bound = {node.get("skin") for node in nodes if "skin" in node}
            released: Set[Any] = set()
            remap: Dict[int, int] = {}
            kept: List[Dict[str, Any]] = []
            for index, skin in enumerate(skins):
                if index in bound:
                    remap[index] = len(kept)
                    kept.append(skin)
                else:
                    released.add((skin or {}).get("inverseBindMatrices"))
            counts["skins"] = len(skins) - len(kept)
            if counts["skins"]:
                for node in nodes:
                    if node.get("skin") in remap:
                        node["skin"] = remap[node["skin"]]
                if kept:
                    gltf["skins"] = kept
                else:
                    del gltf["skins"]  # the schema's minItems is 1
            skinned = {node.get("mesh") for node in nodes if "skin" in node}
            for index, mesh in enumerate(gltf.get("meshes") or []):
                if index in skinned:
                    continue
                for primitive in (mesh or {}).get("primitives") or []:
                    if self._ATTRIBUTE_REFERRING_EXTENSIONS & set(
                        primitive.get("extensions") or ()
                    ):
                        continue
                    attributes = primitive.get("attributes") or {}
                    for name in list(attributes):
                        prefix, _, set_index = name.partition("_")
                        if prefix in ("JOINTS", "WEIGHTS") and set_index.isdigit():
                            released.add(attributes.pop(name))
                            counts["attributes"] += 1
            if not (counts["skins"] or counts["attributes"]):
                return counts
            edit.dirty = True
            if self._mc._drop_orphaned_accessors(edit, released):
                counts["bytes"] = self._mc._compact_bin(edit)
            logger.info(
                "Skins: dropped %d skin(s) no node binds and %d JOINTS/WEIGHTS "
                "attribute(s) from meshes no skinned node instantiates (%.2f MB).",
                counts["skins"],
                counts["attributes"],
                counts["bytes"] / 1048576,
            )
        return counts

    def fix_glb_skin_skeletons(self, glb: GlbTarget) -> List[str]:
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            nodes = gltf.get("nodes") or []
            parents = self._mc._media.node_parents(gltf)
            repaired: List[str] = []
            outcomes: List[str] = []
            for index, skin in enumerate(gltf.get("skins") or []):
                if not isinstance(skin, dict) or not isinstance(
                    skin.get("skeleton"), int
                ):
                    continue
                joints = [j for j in skin.get("joints") or [] if isinstance(j, int)]
                chains = [
                    self._mc._media.node_lineage(parents, joint)
                    for joint in joints
                ]
                if not chains or all(skin["skeleton"] in chain for chain in chains):
                    continue
                shared = set(chains[0]).intersection(*chains[1:])
                root = next((node for node in chains[0] if node in shared), None)
                if root is None:
                    del skin["skeleton"]
                    outcomes.append("removed: no common root")
                else:
                    skin["skeleton"] = root
                    named = 0 <= root < len(nodes) and nodes[root].get("name")
                    outcomes.append(str(named or root))
                repaired.append(str(skin.get("name") or f"skin {index}"))
            if repaired:
                edit.dirty = True
                logger.info(
                    "Skins: %d skeleton(s) were not a common root of their "
                    "joints; re-pointed (%s).",
                    len(repaired),
                    ", ".join(outcomes),
                )
            return repaired

    def fix_glb_nonfinite_keys(self, glb: GlbTarget) -> Dict[str, int]:
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            accessors = gltf.get("accessors") or []
            readers, times_of, cubic = self._key_readers(gltf)
            blob: Optional[bytearray] = None
            keys = 0
            repaired: Set[Tuple[str, str]] = set()
            hollow: Dict[int, str] = {}  # output -> why it has no key to keep
            placed: Dict[int, List[float]] = {}  # time input -> its times, placed

            # Key times first: every value is placed by them.
            for source in sorted(set(times_of.values())):
                rows = self._floats(edit, source)
                if rows is None:
                    continue
                times = [row[0] for row in rows]
                bad = [k for k, t in enumerate(times) if not math.isfinite(t)]
                if bad:
                    reading = [o for o, s in times_of.items() if s == source]
                    if not self._place_times(times, bad):
                        for output in reading:
                            hollow[output] = "fewer than two finite key times"
                        continue
                    blob = self._splice(
                        edit, blob, source, [(t,) for t in times], bad, 1
                    )
                    accessors[source]["min"] = [min(times)]
                    accessors[source]["max"] = [max(times)]
                    keys += len(bad)
                    who = [r for output in reading for r in readers[output]]
                    repaired.update((clip, label) for clip, label, _ in who)
                    head, labels = self._said(who)
                    logger.warning(
                        "%s: the key times of %s held %d non-finite time(s) of %d, "
                        "which glTF does not allow; each took its place in the "
                        "keys' spacing.",
                        head,
                        labels,
                        len(bad),
                        len(times),
                    )
                placed[source] = times

            for output, who in readers.items():
                if output in hollow:
                    continue
                times = placed.get(times_of[output])
                rows = self._floats(edit, output)
                if rows is None or not times:
                    continue
                count = len(times)
                if len(rows) % count:
                    continue
                group = len(rows) // count  # elements per key (3 per value: a spline)
                values = [list(row) for row in rows]
                finite = [
                    all(
                        math.isfinite(v)
                        for row in values[k * group : (k + 1) * group]
                        for v in row
                    )
                    for k in range(count)
                ]
                if all(finite):
                    continue
                if not any(finite):
                    hollow[output] = "no finite key"
                    continue
                good = [k for k, ok in enumerate(finite) if ok]
                bad = [k for k, ok in enumerate(finite) if not ok]
                rotation = any(path == "rotation" for _, _, path in who)
                self._interpolate(
                    values, times, good, bad, group, output in cubic, rotation
                )
                blob = self._splice(edit, blob, output, values, bad, group)
                accessor = accessors[output]
                if "min" in accessor or "max" in accessor:
                    width = len(values[0])
                    accessor["min"] = [
                        min(row[c] for row in values) for c in range(width)
                    ]
                    accessor["max"] = [
                        max(row[c] for row in values) for c in range(width)
                    ]
                keys += len(bad)
                repaired.update((clip, label) for clip, label, _ in who)
                head, labels = self._said(who)
                logger.warning(
                    "%s: %s held %d non-finite key(s) of %d, which glTF does not "
                    "allow%s; each was interpolated from its finite neighbours by "
                    "time, and held from the nearest at an end.",
                    head,
                    labels,
                    len(bad),
                    count,
                    " (a converter decomposing a degenerate transform, such as a "
                    "zero scale, has no rotation to recover)"
                    if rotation
                    else "",
                )
            if blob is not None:
                edit.replace_rest(blob)

            dropped = 0
            if hollow:
                dropped = self._drop_channels(edit, set(hollow))
                for output, why in hollow.items():
                    head, labels = self._said(readers[output])
                    logger.warning(
                        "%s: %s held %s, which glTF does not allow; the channel is "
                        "dropped (there is no value to give it).",
                        head,
                        labels,
                        why,
                    )
            return {"keys": keys, "channels": len(repaired), "dropped": dropped}

    @classmethod
    def _key_readers(
        cls, gltf: Dict[str, Any]
    ) -> Tuple[Dict[int, List[Tuple[str, str, Any]]], Dict[int, int], Set[int]]:
        """``({output: [(clip, channel label, path)]}, {output: its time input},
        the cubic-spline outputs)``: who reads each animation output, once each."""
        nodes = gltf.get("nodes") or []
        readers: Dict[int, List[Tuple[str, str, Any]]] = {}
        times_of: Dict[int, int] = {}
        cubic: Set[int] = set()
        for position, animation in enumerate(gltf.get("animations") or []):
            clip = str(animation.get("name") or f"animations[{position}]")
            samplers = animation.get("samplers") or []
            for channel in animation.get("channels") or []:
                index = channel.get("sampler")
                if not isinstance(index, int) or not 0 <= index < len(samplers):
                    continue
                sampler = samplers[index] or {}
                output, source = sampler.get("output"), sampler.get("input")
                if not isinstance(output, int) or not isinstance(source, int):
                    continue
                target = channel.get("target") or {}
                reader = (clip, cls._channel_label(nodes, target), target.get("path"))
                if reader not in readers.setdefault(output, []):
                    readers[output].append(reader)
                times_of[output] = source
                if sampler.get("interpolation") == "CUBICSPLINE":
                    cubic.add(output)
        return readers, times_of, cubic

    @staticmethod
    def _channel_label(nodes: List[Dict[str, Any]], target: Dict[str, Any]) -> str:
        """``the <path> channel of node '<name>'`` for a channel *target* (a
        KHR_animation_pointer one by its pointer), as a report names it."""
        pointer = (
            (target.get("extensions") or {}).get(SceneRecords.TRANSPORT.glb) or {}
        ).get("pointer")
        node = target.get("node")
        if pointer and node is None:
            return f"the channel animating {pointer!r}"
        named = (
            nodes[node].get("name")
            if isinstance(node, int) and 0 <= node < len(nodes)
            else None
        )
        label = named if named else f"#{node}"
        return f"the {target.get('path')} channel of node {label!r}"

    @staticmethod
    def _said(readers: List[Tuple[str, str, Any]]) -> Tuple[str, str]:
        """``("Animation 'Take'", "the rotation channel of node 'x' and ...")``:
        the clips and the channels *readers* name, each once."""
        clips = list(dict.fromkeys(clip for clip, _, _ in readers))
        labels = list(dict.fromkeys(label for _, label, _ in readers))
        head = ("Animation " if len(clips) == 1 else "Animations ") + ", ".join(
            repr(clip) for clip in clips
        )
        return head, " and ".join(labels)

    def _floats(self, edit: "GlbEdit", index: int) -> Optional[List[Tuple[float, ...]]]:
        """A tightly packed float accessor's elements; ``None`` for any other
        (only a float holds a NaN, and a sparse or interleaved layout is left
        as it is)."""
        accessors = edit.gltf.get("accessors") or []
        if not 0 <= index < len(accessors):
            return None
        if (accessors[index] or {}).get("componentType") != 5126:
            return None
        elements = self._mc._accessor_elements(edit, index)
        if not elements:
            return None
        width = len(elements[0]) // 4
        return [struct.unpack(f"<{width}f", element) for element in elements]

    @staticmethod
    def _place_times(times: List[float], bad: List[int]) -> bool:
        """Give each *bad* key time its place in the finite ones' spacing, in
        place: between two by index, past an end by the end pair's spacing.
        ``False`` (nothing changed) with fewer than two finite times to space
        by. A finite time out of order is not this repair's: it has no one
        right place, and the converter refuses it by name."""
        skip = set(bad)
        good = [k for k in range(len(times)) if k not in skip]
        if len(good) < 2:
            return False
        for k in bad:
            lo = max((j for j in good if j < k), default=None)
            hi = min((j for j in good if j > k), default=None)
            if lo is None:
                lo, hi = hi, min(j for j in good if j > hi)
            elif hi is None:
                lo, hi = max(j for j in good if j < lo), lo
            times[k] = times[lo] + (times[hi] - times[lo]) * (k - lo) / (hi - lo)
        return True

    @staticmethod
    def _interpolate(
        values: List[List[float]],
        times: List[float],
        good: List[int],
        bad: List[int],
        group: int,
        cubic: bool,
        rotation: bool,
    ) -> None:
        """Each non-finite element of the *bad* keys, in place, from the finite
        keys either side by time -- a slerp for a rotation, a lerp otherwise --
        or held from the nearest at an end. A spline's repaired key keeps its
        value's place between its tangents and takes flat ones."""
        from pythontk.math_utils._math_utils import MathUtils
        from pythontk.math_utils.quaternion import Quaternion

        part = group // 3 if cubic else group
        offset = part if cubic else 0
        for k in bad:
            lo = max((j for j in good if j < k), default=None)
            hi = min((j for j in good if j > k), default=None)
            span = times[hi] - times[lo] if lo is not None and hi is not None else 0.0
            u = (times[k] - times[lo]) / span if span > 0.0 else 0.0
            for i in range(offset, offset + part):
                if all(math.isfinite(v) for v in values[k * group + i]):
                    continue
                a = values[lo * group + i] if lo is not None else None
                b = values[hi * group + i] if hi is not None else None
                if a is None or b is None:
                    values[k * group + i] = list(a if b is None else b)
                elif rotation and len(a) == 4:
                    values[k * group + i] = list(Quaternion.slerp(a, b, u))
                else:
                    values[k * group + i] = list(MathUtils.lerp(tuple(a), tuple(b), u))
            if cubic:
                for i in list(range(part)) + list(range(2 * part, group)):
                    values[k * group + i] = [0.0] * len(values[k * group + i])

    @staticmethod
    def _splice(
        edit: "GlbEdit",
        blob: Optional[bytearray],
        index: int,
        values: List[Sequence[float]],
        keys: List[int],
        group: int,
    ) -> bytearray:
        """*keys*' elements of accessor *index* written into a copy of the BIN
        (made on the first write and handed back for the next)."""
        accessor = edit.gltf["accessors"][index]
        view = GlbEdit.bin_view(edit.gltf, accessor) or {}
        start = int(view.get("byteOffset") or 0) + int(accessor.get("byteOffset") or 0)
        if blob is None:
            blob = bytearray(edit.bin_data)
        width = len(values[0])
        for k in keys:
            for i in range(k * group, (k + 1) * group):
                at = start + i * width * 4
                blob[at : at + width * 4] = struct.pack(f"<{width}f", *values[i])
        return blob

    def _drop_channels(self, edit: "GlbEdit", outputs: Set[int]) -> int:
        """Drop every channel reading one of *outputs*, the samplers left
        unread (the rest renumbered: ``GlbEdit._keep_channels``), the
        accessors left orphaned and a clip left empty; how many channels
        went."""

        def reads(channel: Dict[str, Any], animation: Dict[str, Any]) -> bool:
            samplers = animation.get("samplers") or []
            index = channel.get("sampler")
            return (
                isinstance(index, int)
                and 0 <= index < len(samplers)
                and (samplers[index] or {}).get("output") in outputs
            )

        dropped, released = GlbEdit._keep_channels(edit.gltf, reads)
        edit.dirty = True
        self._mc._drop_orphaned_accessors(edit, released)
        self._mc._compact_bin(edit)
        self._mc.prune_glb_animations(edit)
        return dropped

    @staticmethod
    def fbx_media_dirs(fbx_path: str) -> List[str]:
        folder = os.path.dirname(os.path.abspath(fbx_path))
        return [
            folder,
            os.path.join(folder, "sourceimages"),
            os.path.join(os.path.dirname(folder), "sourceimages"),
        ]

    def fix_glb_tangents(self, glb: GlbTarget) -> Dict[str, int]:
        from pythontk.file_utils.mesh_convert.glb.tangents import GlbTangents

        return GlbTangents.repair(glb)

    def restore_glb_skin_weights(self, glb: GlbTarget, fbx: str) -> Dict[str, int]:
        from pythontk.file_utils.mesh_convert.glb.skin_weights import GlbSkinWeights

        return GlbSkinWeights.restore(glb, fbx)

    def restore_glb_rotations(
        self, glb: GlbTarget, fbx: str, fps: Optional[float] = None
    ) -> Dict[str, int]:
        from pythontk.file_utils.mesh_convert.glb.rotations import GlbRotations

        with self._mc.open_glb(glb) as edit:
            return GlbRotations.restore(edit, fbx, fps or self._mc.CONVERSION_BAKE_FPS)

    def _bake_fps(self, args: Sequence[str]) -> float:
        """The rate FBX2glTF bakes at, run with *args*: their
        ``--anim-framerate`` (``bake24`` / ``bake30`` / ``bake60``), else
        :attr:`CONVERSION_BAKE_FPS`."""
        for position, arg in enumerate(args):
            name, _, value = arg.partition("=")
            if name != "--anim-framerate":
                continue
            if not value and position + 1 < len(args):
                value = args[position + 1]
            if value.startswith("bake") and value[4:].isdigit():
                return float(value[4:])
        return float(self._mc.CONVERSION_BAKE_FPS)

    def _clip_offsets(self, fbx: "FbxFile", rate: float) -> Dict[str, float]:
        """``{take: seconds}`` each take's clip puts its t=0 before the take's
        declared start: the converter opens a clip on the take's first key
        floored to its *rate*'s grid (``_Visibility._clip_zero``), and a
        record's curves count from the declared start (the first key, where
        the take declares no window). A file of one take states it for
        ``""`` too: a file with no shots, whose record names its one take
        so."""
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

        tps = FbxFile.TICKS_PER_SECOND
        windows = fbx.take_windows()
        offsets: Dict[str, float] = {}
        for take, (first, _last) in fbx.take_ticks().items():
            zero = self._mc._visibility._clip_zero(first, rate, tps)
            start = windows.get(take, (int(first) / tps, None))[0]
            offsets[take] = round(float(start) - zero, 9) + 0.0
        if len(offsets) == 1:
            offsets[""] = next(iter(offsets.values()))
        return offsets
