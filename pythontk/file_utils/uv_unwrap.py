# !/usr/bin/python
# coding=utf-8
"""Automatic UV unwrapping via external CLI engines (OBJ in -> OBJ out).

Exposed through the pythontk root: ``ptk.UvUnwrap``.
"""

import logging
import math
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple, Union

from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.help_mixin import HelpMixin

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 600  # Dense production meshes; matches the RizomUV bridge ceiling.

# ---------------------------------------------------------------- Ministry of Flat
# Discovery-only: the free license permits local commercial use but forbids
# redistribution, so the executable is never downloaded on the user's behalf.
MOF_DOWNLOAD_URL = "https://www.quelsolaar.com/ministry_of_flat/"
MOF_EXE = "UnWrapConsole3"

# ------------------------------------------------------- Boundary First Flattening
# MIT licensed with versioned release assets -> managed install (FBX2glTF pattern).
BFF_VERSION = "1.6"
BFF_URL = (
    "https://github.com/GeometryCollective/boundary-first-flattening"
    f"/releases/download/v{BFF_VERSION}/windows-v{BFF_VERSION}.zip"
)
BFF_PLATFORMS = {
    "windows": {"url": BFF_URL, "type": "zip", "executable": "bff-command-line"},
}
BFF_SHA256 = {
    "windows": "8d78da327524e6f73fbf1a622f6cb13cf2ee4906a56655d977ed0b7ae4366942"
}
BFF_DOWNLOAD_URL = (
    "https://github.com/GeometryCollective/boundary-first-flattening/releases"
)


class _UvUnwrapInternal:
    """Internal base carrying the per-engine argv builders and scan paths.

    These are :data:`ENGINES` data -- each is referenced as an ``EngineSpec``
    field, so they must exist before the registry is built and cannot live on
    :class:`UvUnwrap` itself (which is defined after it). Keeping them here
    rather than as module functions holds the package's helpers-on-a-class
    rule; ``UvUnwrap`` inherits them alongside its own private staticmethods.
    """

    @staticmethod
    def _tf(value: Any) -> str:
        """Ministry of Flat's boolean token form."""
        return "TRUE" if value else "FALSE"

    @staticmethod
    def _build_mof_args(obj_in: str, obj_out: str, params: Dict[str, Any]) -> List[str]:
        """Ministry of Flat argv: ``<in.obj> <out.obj> [-FLAG <VALUE>]...``.

        Only the documented non-debug settings are exposed. Ministry of Flat's own
        documentation warns that changing anything past that block "is likely to
        result in worse UV mapping and or longer processing time", and it has no
        hard-surface/organic switch at all -- classification is automatic.
        """
        _tf = _UvUnwrapInternal._tf
        args = [obj_in, obj_out]
        for key, flag, coerce in (
            ("resolution", "-RESOLUTION", lambda v: str(int(v))),
            ("aspect", "-ASPECT", lambda v: str(float(v))),
            ("udims", "-UDIMS", lambda v: str(int(v))),
            ("density", "-DENSITY", lambda v: str(int(v))),
            ("separate_hard_edges", "-SEPARATE", _tf),
            ("use_normals", "-NORMALS", _tf),
            ("overlap_identical", "-OVERLAP", _tf),
            ("overlap_mirrored", "-MIRROR", _tf),
            ("world_scale", "-WORLDSCALE", _tf),
        ):
            if key in params:
                args += [flag, coerce(params[key])]
        return args

    @staticmethod
    def _build_bff_args(obj_in: str, obj_out: str, params: Dict[str, Any]) -> List[str]:
        """BFF argv: ``<in.obj> <out.obj> [--nCones=N] [--normalizeUVs]``."""
        args = [obj_in, obj_out]
        if "n_cones" in params:
            args.append(f"--nCones={int(params['n_cones'])}")
        if params.get("normalize_uvs", True):
            # Keeps UVs in [0,1] so the DCC-side layout pass starts from a sane range.
            args.append("--normalizeUVs")
        return args

    @staticmethod
    def _mof_scan_globs() -> Tuple[str, ...]:
        """Manual-install locations searched for Ministry of Flat.

        Pure path-string construction (no I/O), so evaluating at import is free of
        side effects. ``~/.pythontk/tools/mof/`` gives users a canonical drop spot
        that works in PATH-less GUI hosts.
        """
        tools = os.path.join(os.path.expanduser("~"), ".pythontk", "tools")
        exe = MOF_EXE + ".exe"
        return (
            os.path.join(tools, "mof", exe),
            os.path.join(tools, "mof", "**", exe),
            r"{program_files}\MinistryOfFlat*\%s" % exe,
            r"{program_files}\Ministry of Flat*\%s" % exe,
        )


class _UnwrappedObj:
    """The OBJ an engine wrote, and what is put right in it before a host reads it:

    - a corner written as no number (Ministry of Flat's ``-nan(ind)``, at a face with no size) goes
      to the middle of its face's other corners;
    - an island *squashed* to next to nothing for the surface it covers (Ministry of Flat, a thin
      rim) is laid out again at the layout's own density, its faces unfolded
      (:class:`~pythontk.geo_utils.uv._unfold.FlatFaces`), above what the engine laid out. Left as
      it was, its faces read one row of texels, and a pack that evens the islands' density stretches
      it over the whole tile.

    A sound layout is left as written, to the byte."""

    #: An island under this share of the layout's usual scale (texels to a length) is squashed. What
    #: the engine stretches on purpose keeps 0.6 of it and more (measured on five dense meshes).
    SQUASHED = 0.2
    #: The room left round what is laid out again, as a share of the layout's size.
    GAP = 0.004

    def __init__(self, path: str):
        self.path = path
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            self.lines = f.readlines()
        self.points: List[List[float]] = []
        self.rows: List[int] = []  # each vt's line
        self.uvs: List[List[float]] = []
        self.faces: List[Tuple[int, List[int], List[int]]] = []  # its line, its v and vt per corner
        for i, line in enumerate(self.lines):
            kind, _, rest = line.partition(" ")
            if kind == "v":
                self.points.append([float(x) for x in rest.split()[:3]])
            elif kind == "vt":
                try:
                    uv = [float(x) for x in rest.split()[:2]]
                except ValueError:  # "-nan(ind)"
                    uv = [math.nan, math.nan]
                self.rows.append(i)
                self.uvs.append(uv)
            elif kind == "f":
                corners = [token.split("/") for token in rest.split()]
                if all(len(c) > 1 and c[1] for c in corners):
                    self.faces.append((i, *([int(c[k]) - 1 for c in corners] for k in (0, 1))))

    def mend(self) -> str:
        """Put right what is wrong and write the file if anything was. Returns what was done."""
        lost, laid = self._place_lost(), 0
        try:
            laid = self._lay_squashed()
        except ImportError:  # no numpy: the layout stands as the engine made it
            pass
        if not lost and not laid:
            return ""
        with open(self.path, "w", encoding="utf-8", newline="\n") as f:
            f.writelines(self.lines)
        return f"{lost} corners placed, {laid} squashed islands laid out again"

    def _place_lost(self) -> int:
        lost = {n for n, uv in enumerate(self.uvs) if not all(map(math.isfinite, uv))}
        beside: Dict[int, List[List[float]]] = {n: [] for n in lost}
        for _line, _v, corners in self.faces if lost else ():
            for n in lost.intersection(corners):
                beside[n] += [self.uvs[c] for c in corners if c not in lost]
        for n in lost:
            near = beside[n] or [[0.0, 0.0]]
            self.uvs[n] = [sum(axis) / len(near) for axis in zip(*near)]
            self.lines[self.rows[n]] = self._row(self.uvs[n])
        return len(lost)

    @staticmethod
    def _row(uv) -> str:
        return f"vt {uv[0]:.6f} {uv[1]:.6f}\n"

    def _lay_squashed(self) -> int:
        import numpy as np

        from pythontk.math_utils._math_utils import MathUtils

        if not self.faces:
            return 0
        points, uvs = np.asarray(self.points), np.asarray(self.uvs)
        fans = [(f, 0, k, k + 1) for f, (_l, v, _t) in enumerate(self.faces) for k in range(1, len(v) - 1)]
        owner = np.array([f for f, *_ in fans])
        at = np.array([[self.faces[f][1][c] for c in cs] for f, *cs in fans])
        on = np.array([[self.faces[f][2][c] for c in cs] for f, *cs in fans])
        p, t = points[at], uvs[on]
        surface = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2
        e, d = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        mapped = np.abs(e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / 2
        # An island: faces that share a vertex at one place on the map.
        low, span = uvs[np.unique(on)].min(0), float(np.ptp(uvs[np.unique(on)], axis=0).max()) or 1.0
        place = np.column_stack([at.reshape(-1), np.round((uvs[on.reshape(-1)] - low) / span * 1e6).astype(np.int64)])
        _, key = np.unique(place, axis=0, return_inverse=True)
        key = key.reshape(-1, 3)
        island = np.asarray(MathUtils.connected_components(int(key.max()) + 1, key))[key[:, 0]]
        count = int(island.max()) + 1
        real, has = np.bincount(island, surface, count), np.bincount(island, mapped, count)
        scale = np.sqrt(has / np.maximum(real, 1e-300)) * (real > 0)
        order = np.argsort(scale)
        half = np.searchsorted(np.cumsum(real[order]), real.sum() / 2)
        usual = float(scale[order][min(half, count - 1)])  # what half the surface has, or less
        # A face with no size holds nothing wherever it lies.
        squashed = np.flatnonzero((scale < self.SQUASHED * usual) & (real > 1e-9 * real.sum()))
        if not usual or not len(squashed):
            return 0
        self._shelve(self._flat(squashed, island, owner, points, usual), low, uvs[np.unique(on)].max(0))
        return len(squashed)

    def _flat(self, squashed, island, owner, points, usual):
        """Each squashed island's pieces, ``(faces, their corners)``, at the scale *usual*, long side level."""
        import numpy as np

        from pythontk.geo_utils.uv._unfold import FlatFaces

        flat = []
        for which in squashed:
            faces = np.unique(owner[island == which]).tolist()
            for piece in FlatFaces.unfold(points, [self.faces[f][1] for f in faces]):
                held = [(f, corners * usual) for f, corners in zip(faces, piece) if corners is not None]
                every = np.vstack([corners for _f, corners in held])
                middle = every.mean(0)
                axis = np.linalg.svd(every - middle, full_matrices=False)[2][0]
                turn = np.array([[axis[0], -axis[1]], [axis[1], axis[0]]])
                level = (every - middle) @ turn
                flat.append((np.ptp(level, axis=0), [(f, (c - middle) @ turn - level.min(0)) for f, c in held]))
        return flat

    def _shelve(self, flat, low, high) -> None:
        """Lay the pieces in rows above the layout (*low* to *high*), tallest first, and name their
        corners' new places in their faces' lines."""
        gap = self.GAP * float(max(high - low))
        width = max([float(high[0] - low[0])] + [float(size[0]) for size, _ in flat])
        x, y, tall, added = 0.0, float(high[1]) + gap, 0.0, []
        for size, held in sorted(flat, key=lambda piece: -piece[0][1]):
            if x and x + size[0] > width:
                x, y, tall = 0.0, y + tall + gap, 0.0
            for f, corners in held:
                line, _v, _t = self.faces[f]
                tokens = [token.split("/") for token in self.lines[line].split()[1:]]
                for token, corner in zip(tokens, corners + [low[0] + x, y]):
                    added.append(self._row(corner))
                    token[1] = str(len(self.uvs) + len(added))
                self.lines[line] = "f " + " ".join("/".join(token) for token in tokens) + "\n"
            x, tall = x + float(size[0]) + gap, max(tall, float(size[1]))
        # Every corner ahead of every face, in the order the numbers count them: the engine writes a face
        # after its own corners, and a reader in one pass (Blender) drops one that names a later line.
        corners = [self.lines[row] for row in self.rows] + added
        first = self.faces[0][0]
        kept = set(self.rows)
        self.lines = (
            [line for i, line in enumerate(self.lines[:first]) if i not in kept]
            + corners
            + [line for i, line in enumerate(self.lines[first:], first) if i not in kept]
        )


@dataclass(frozen=True)
class EngineSpec:
    """Everything :class:`UvUnwrap` needs to drive one external unwrapper.

    Adding an engine is one entry in :data:`ENGINES` -- no edits to the
    resolve/run/validate logic.
    """

    name: str
    label: str
    exe_names: Tuple[str, ...]
    env_var: str
    build_args: Callable[[str, str, Dict[str, Any]], List[str]]
    allowed_params: FrozenSet[str]
    download_url: str
    scan_globs: Tuple[str, ...] = ()
    install: Optional[Dict[str, Any]] = None  # None -> never auto-downloaded
    failure_hint: str = ""
    install_note: str = ""
    # Whether the engine arranges its own islands. Consumers use this to decide
    # between re-packing the result and merely scaling the engine's layout.
    packs_own_layout: bool = False


ENGINES: Dict[str, EngineSpec] = {
    "mof": EngineSpec(
        name="mof",
        label="Ministry of Flat",
        exe_names=(MOF_EXE,),
        env_var="PYTHONTK_MOF_EXE",
        build_args=_UvUnwrapInternal._build_mof_args,
        allowed_params=frozenset(
            {
                "resolution",
                "aspect",
                "udims",
                "density",
                "separate_hard_edges",
                "use_normals",
                "overlap_identical",
                "overlap_mirrored",
                "world_scale",
            }
        ),
        download_url=MOF_DOWNLOAD_URL,
        scan_globs=_UvUnwrapInternal._mof_scan_globs(),
        install=None,
        failure_hint=(
            "Ministry of Flat requires good topology; degenerate or "
            "non-manifold geometry yields poor results."
        ),
        install_note=(
            "Ministry of Flat cannot be installed automatically -- its license "
            "forbids redistribution. Download it once, then either put "
            f"{MOF_EXE}.exe on PATH, set %s, or drop it in "
            "~/.pythontk/tools/mof/."
        ),
        packs_own_layout=True,  # returns a packed atlas (in a rectangle, not 0-1)
    ),
    "bff": EngineSpec(
        name="bff",
        label="Boundary First Flattening",
        exe_names=("bff-command-line",),
        env_var="PYTHONTK_BFF_EXE",
        build_args=_UvUnwrapInternal._build_bff_args,
        allowed_params=frozenset({"n_cones", "normalize_uvs"}),
        download_url=BFF_DOWNLOAD_URL,
        install={
            "tool_name": "bff",
            "version": BFF_VERSION,
            "platforms": BFF_PLATFORMS,
            "sha256": BFF_SHA256,
            "executable": "bff-command-line",
        },
        failure_hint=(
            "BFF flattens one connected surface at a time; check the mesh for "
            "degenerate faces."
        ),
        install_note="Pass auto_install=True to download it (MIT licensed).",
    ),
}


class UvUnwrap(HelpMixin, _UvUnwrapInternal):
    """Automatic UV unwrapping via external CLI engines (OBJ in -> OBJ out).

    Engines:
        ``"mof"`` -- Ministry of Flat, the hard-surface path. Topology-aware
            segmentation; output arrives already packed. Discovery-only: the
            free license forbids redistribution, so the user installs it.
        ``"bff"`` -- Boundary First Flattening, the organic path. Conformal
            flattening with automatic cone singularities (MIT). Auto-installable
            from a pinned GitHub release. Output is flattened but not packed --
            the caller lays it out.

    Both engines accept n-gons and return the input topology unchanged (same
    vertex count, face count and winding), so a caller can map UVs back by
    component index rather than by spatial sampling.

    They differ in how they index the UVs they write. BFF deduplicates its
    ``vt`` table, sharing an index wherever two faces meet inside an island.
    Ministry of Flat does not: it emits one ``vt`` per face corner even where
    the coordinates are bit-identical. A consumer whose UVs are indexed rather
    than per-corner (Maya, not Blender) therefore sees every edge as a UV
    border and must weld coincident UVs after reading the file.

    Success is judged by the *output file*, not the exit code: Ministry of Flat
    returns 1 even on a completely successful run, so a returncode check would
    reject every result it produces.
    """

    ENGINES = ENGINES
    DEFAULT_TIMEOUT = DEFAULT_TIMEOUT
    TEMP_PREFIX = "ptk_uvunwrap"

    # Product-facing names for the two paths, mapped to engine keys. Consumers
    # resolve through :meth:`resolve_method` rather than keeping their own copy,
    # so adding an engine is still a single-table change.
    METHODS = {"hard": "mof", "organic": "bff"}

    @classmethod
    def resolve_method(cls, method: str) -> str:
        """Map ``"hard"`` / ``"organic"`` to an engine key (keys pass through).

        Raises:
            ValueError: *method* names neither a method nor an engine.
        """
        engine = cls.METHODS.get(method, method)
        if engine not in cls.ENGINES:
            raise ValueError(
                f"Unknown unwrap method {method!r}. Expected one of "
                f"{sorted(cls.METHODS)} (or an engine key: {sorted(cls.ENGINES)})."
            )
        return engine

    # ------------------------------------------------------------- discovery

    @classmethod
    def available_engines(cls) -> Dict[str, Optional[str]]:
        """Map each engine name to its resolved executable path, or None.

        Never installs, never prompts, never raises -- safe to poll for UI
        state.
        """
        found = {}
        for name in cls.ENGINES:
            try:
                found[name] = cls.resolve_engine(name, required=False)
            except Exception as exc:  # noqa: BLE001 - polling must never raise
                logger.debug("engine probe failed for %r: %s", name, exc)
                found[name] = None
        return found

    @classmethod
    def resolve_engine(
        cls,
        engine: str,
        required: bool = True,
        auto_install: bool = False,
        prompt: Union[bool, Callable[[str], bool]] = True,
    ) -> Optional[str]:
        """Resolve one engine's executable.

        Order: the engine's env-var override, then PATH / Windows App Paths,
        then its install-dir globs, then the pythontk-managed tool catalog, and
        finally -- for installable engines only, with *auto_install* -- a
        download.

        Parameters:
            engine:       Engine key (``"mof"`` / ``"bff"``).
            required:     Raise FileNotFoundError when unresolved.
            auto_install: Permit downloading an installable engine.
            prompt:       Consent policy for the download -- ``True`` asks on
                          the console (a GUI host with no console refuses
                          rather than downloading silently), ``False`` needs
                          none, a callable ``(question) -> bool`` is asked
                          instead (a GUI's dialog). See
                          :meth:`AppInstaller.consent`.

        Returns:
            Absolute path to the executable, or None.
        """
        spec = cls._spec(engine)

        explicit = os.environ.get(spec.env_var)
        if explicit and os.path.isfile(explicit):
            return explicit

        found = AppLauncher.resolve_app_path(
            app_names=spec.exe_names, scan_globs=spec.scan_globs
        )
        if found:
            return found

        from pythontk.core_utils.app_installer import AppInstaller

        if spec.install:
            managed = AppInstaller.get_path(
                spec.install["tool_name"],
                executable=spec.install["executable"],
                add_to_path=True,
                version=spec.install["version"],
            )
            if managed:
                return managed

        installable = bool(spec.install)
        if installable:
            # A platform with no download (BFF ships Windows builds only) is
            # "not installed", never a consent prompt that then cannot install.
            try:
                AppInstaller._platform_entry(spec.install["platforms"], spec.label)
            except LookupError:
                installable = False
        if not installable or not auto_install:
            if required:
                raise FileNotFoundError(cls._not_found_message(spec))
            return None

        answer = AppInstaller.consent(
            prompt,
            f"{spec.label} v{spec.install['version']} is not installed. "
            "Download to ~/.pythontk/tools/ now?",
        )
        if answer is None:
            # GUI host / CI: refuse rather than silently pulling a binary.
            if required:
                raise FileNotFoundError(
                    f"{spec.label} is not installed and no interactive "
                    "console is available to confirm the download. Pass "
                    "prompt=False to install non-interactively."
                )
            return None
        if not answer:
            if required:
                raise FileNotFoundError(f"User declined {spec.label} installation.")
            return None

        try:
            return AppInstaller.ensure(
                spec.install["tool_name"],
                platforms=spec.install["platforms"],
                executable=spec.install["executable"],
                version=spec.install["version"],
                sha256=spec.install["sha256"],
                progress_callback=AppInstaller.progress_of(prompt),
            )
        except (RuntimeError, OSError, LookupError) as exc:
            if required:
                raise
            logger.warning("%s install failed: %s", spec.label, exc)
            return None

    # ------------------------------------------------------------- execution

    @classmethod
    def unwrap(
        cls,
        obj_in: str,
        obj_out: Optional[str] = None,
        *,
        engine: str = "mof",
        overwrite: bool = False,
        auto_install: bool = True,
        prompt: Union[bool, Callable[[str], bool]] = True,
        timeout: Optional[float] = DEFAULT_TIMEOUT,
        **params,
    ) -> str:
        """Unwrap *obj_in* with *engine*; return the output OBJ path.

        Parameters:
            obj_in:       Input Wavefront OBJ path.
            obj_out:      Output path. None allocates a temp path that outlives
                          this call (the caller reads it afterwards).
            engine:       ``"mof"`` (hard surface) or ``"bff"`` (organic).
            overwrite:    Replace an existing *obj_out*.
            auto_install: Permit downloading an installable engine.
            prompt:       Consent policy for that download (see
                          :meth:`resolve_engine`).
            timeout:      Seconds before the engine is killed. None disables.
            params:       Engine-specific settings; see the engine's
                          ``allowed_params``. Unknown names raise TypeError.

        Returns:
            Absolute path to the written OBJ.
        """
        spec = cls._spec(engine)
        src = cls._preflight(obj_in)
        cls._check_params(spec, params)

        if obj_out is None:
            dst = cls._temp_output()
        else:
            dst = os.path.abspath(obj_out)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)

        if os.path.exists(dst):
            if not overwrite:
                raise FileExistsError(
                    f"UV unwrap output already exists: {dst}. "
                    "Pass overwrite=True to replace."
                )
            os.remove(dst)  # Delete-first: existence alone then proves the run.

        exe = cls.resolve_engine(
            engine, required=True, auto_install=auto_install, prompt=prompt
        )
        argv = spec.build_args(src, dst, params)
        logger.debug("%s: %s %s", spec.label, exe, " ".join(argv))

        try:
            result = AppLauncher.run(exe, args=argv, timeout=timeout, hide_window=True)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(
                f"{spec.label} did not finish within {timeout}s and was killed. "
                "Pass a larger timeout= for dense meshes."
            ) from exc

        cls._postflight(spec, dst, result)
        return dst

    @classmethod
    def hard_surface(cls, obj_in: str, obj_out: Optional[str] = None, **kwargs) -> str:
        """Unwrap with Ministry of Flat -- the hard-surface path."""
        kwargs["engine"] = cls.METHODS["hard"]
        return cls.unwrap(obj_in, obj_out, **kwargs)

    @classmethod
    def organic(cls, obj_in: str, obj_out: Optional[str] = None, **kwargs) -> str:
        """Unwrap with Boundary First Flattening -- the organic path."""
        kwargs["engine"] = cls.METHODS["organic"]
        return cls.unwrap(obj_in, obj_out, **kwargs)

    # -------------------------------------------------------------- internal

    @classmethod
    def _spec(cls, engine: str) -> EngineSpec:
        try:
            return cls.ENGINES[engine]
        except KeyError:
            raise ValueError(
                f"Unknown unwrap engine {engine!r}. Available: {sorted(cls.ENGINES)}"
            ) from None

    @staticmethod
    def _not_found_message(spec: EngineSpec) -> str:
        note = spec.install_note
        if "%s" in note:
            note = note % spec.env_var
        return (
            f"{spec.label} executable not found (searched "
            f"{', '.join(spec.exe_names)} on PATH and the usual install "
            f"locations).\n{note}\nDownload: {spec.download_url}"
        )

    @staticmethod
    def _preflight(obj_in: str) -> str:
        src = os.path.abspath(obj_in)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"OBJ source not found: {src}")
        if os.path.splitext(src)[1].lower() != ".obj":
            raise ValueError(f"Expected a .obj input, got: {src}")
        if os.path.getsize(src) == 0:
            raise RuntimeError(f"OBJ source is empty: {src}")
        return src

    @staticmethod
    def _check_params(spec: EngineSpec, params: Dict[str, Any]) -> None:
        unknown = set(params) - spec.allowed_params
        if unknown:
            raise TypeError(
                f"{spec.label}: unsupported parameter(s) {sorted(unknown)}. "
                f"Supported: {sorted(spec.allowed_params)}"
            )

    _temp_artifacts = None

    @classmethod
    def _temp_output(cls) -> str:
        """A temp OBJ path that outlives this call.

        ``"detached"`` is the only sound policy here: the caller reads the file
        after ``unwrap`` returns, so nothing can signal completion -- stale
        files are reclaimed by the prefix sweep on a later allocation instead.
        The allocator is kept because that sweep runs once per *instance*: a
        fresh one per call would rescan the temp directory on every unwrap.
        """
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        if cls._temp_artifacts is None:
            cls._temp_artifacts = TempArtifacts(cls.TEMP_PREFIX, policy="detached")
        return cls._temp_artifacts.path(extension=".obj")

    @staticmethod
    def _has_uvs(obj_path: str) -> bool:
        """True when the OBJ carries at least one texture coordinate."""
        with open(obj_path, "r", encoding="utf-8", errors="replace") as f:
            return any(line.startswith("vt ") for line in f)

    @staticmethod
    def _tail(text: Optional[str], limit: int = 2048) -> str:
        if not text:
            return ""
        text = text.strip()
        return text if len(text) <= limit else "..." + text[-limit:]

    @classmethod
    def _postflight(cls, spec: EngineSpec, dst: str, result) -> None:
        """Validate the engine's output; raise with diagnostics on failure.

        The output file -- not ``returncode`` -- is the success gate. Ministry
        of Flat exits 1 after writing a perfectly good result, so the exit code
        is only ever reported as context for a failure detected here.
        """
        if os.path.isfile(dst) and os.path.getsize(dst) > 0 and cls._has_uvs(dst):
            if getattr(result, "returncode", 0) != 0:
                logger.debug(
                    "%s exited %s but produced valid UVs.",
                    spec.label,
                    result.returncode,
                )
            mended = _UnwrappedObj(dst).mend()
            if mended:
                logger.debug("%s: %s", spec.label, mended)
            return

        if not os.path.isfile(dst):
            problem = "wrote no output file"
        elif os.path.getsize(dst) == 0:
            problem = "wrote an empty output file"
        else:
            problem = "produced an output file containing no UVs"

        detail = [
            f"{spec.label} {problem}.",
            f"  exit code: {getattr(result, 'returncode', '?')}",
            f"  output:    {dst}",
        ]
        out, err = (
            cls._tail(getattr(result, "stdout", "")),
            cls._tail(getattr(result, "stderr", "")),
        )
        if out:
            detail.append(f"  stdout: {out}")
        if err:
            detail.append(f"  stderr: {err}")
        if not out and not err:
            detail.append("  (no captured output)")
        if spec.failure_hint:
            detail.append(f"  hint: {spec.failure_hint}")
        raise RuntimeError("\n".join(detail))
