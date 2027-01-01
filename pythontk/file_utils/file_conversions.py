# !/usr/bin/python
# coding=utf-8
"""File conversions as data: the formats there are, each conversion made in one
call, and any other planned as the shortest chain of those and run.

A :class:`ConversionTable` states a library's formats and steps, and
:class:`FileConversions` joins any number of them into one planner. A package
adds its own by an entry point (:attr:`FileConversions.GROUP`), so a front end
that lists what it offers from the planner offers it with no change, and
nothing here names an application.
"""

import os
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Set, Tuple

from pythontk.core_utils.logging_mixin import LoggingMixin


class FileFormat(NamedTuple):
    """A format a conversion reads or writes: its name as shown, and the
    extensions it comes in, the first the one a step writes."""

    label: str
    extensions: Tuple[str, ...]


class ConversionStep(NamedTuple):
    """A conversion made in one call, ``call(src, dst=None, **options)``,
    returning the path written.

    ``method`` is its name, which its options are given under. The call is the
    planner's owner's method of that name, or ``run``, which a package that adds
    a step gives: ``run`` is also handed ``progress`` (``progress(current,
    total, message) -> bool``, or None; False stops it, by raising
    :class:`~pythontk.OperationCancelled`).

    A ``folder`` step writes a folder of its own (its second parameter is
    that folder, and what it writes there is its product, kept), never one
    file at a ``dst``.

    What it needs first is one of two things. ``requires`` names the pythontk
    class of the Python package it imports (``available()``, ``MODULE``,
    ``requirement()``). ``lacks`` is called for what else this computer is
    missing and could download: each part's ``package``, ``SIZE``,
    ``fetchable``, ``agreed`` and ``fetch()`` are
    :class:`~pythontk.ChildPackages`'.

    ``settings`` are what a person chooses for it, one plain dict each, in the
    names a widget factory reads: ``key`` (the option's), ``kind``
    (:attr:`FileConversions.SETTING_KINDS`), ``label``, ``default``,
    ``tooltip``, and a choice's ``choices`` as ``[(label, value, tooltip), ...]``.
    """

    source: str
    target: str
    method: str
    folder: bool = False
    requires: Optional[str] = None
    run: Optional[Callable[..., str]] = None
    settings: Tuple[Mapping[str, Any], ...] = ()
    lacks: Optional[Callable[[], List[Any]]] = None


class ConversionTable(NamedTuple):
    """The conversions one library makes: every format its steps read or write,
    by name, and the steps, in the order they are offered."""

    formats: Mapping[str, FileFormat]
    steps: Tuple[ConversionStep, ...]


class FileConversions(LoggingMixin):
    """What converts to what, over one or more tables, and the conversion run.

    Tables join in the order given. A format two of them know keeps its first
    label and reads the extensions of both. An extension keeps the first format
    that has it, and a pair of formats, or a step's name, the first step: the
    other is left out, with a warning.

    Example:
        >>> planner = ptk.FileConversions(ptk.ConversionTable(
        ...     {"obj": ptk.FileFormat("OBJ", (".obj",)), "stl": ptk.FileFormat("STL", (".stl",))},
        ...     (ptk.ConversionStep("obj", "stl", "obj_to_stl", run=write_stl),)))
        >>> planner.convert("C:/parts/pump.obj", "stl")
        'C:/parts/pump.stl'
    """

    #: The entry-point group a package adds its conversions in. An entry names
    #: a callable that returns a :class:`ConversionTable`
    #: (``my_package = "my_package:MyFormat.file_conversions"``).
    GROUP = "pythontk.file_conversions"
    #: The entries of :attr:`GROUP`, by name, that this process never loads: what
    #: assembles a host's session adds to it a package that may not run there, as
    #: one whose license does not combine with the host's.
    WITHHELD: Set[str] = set()
    #: What a step's setting may be: on or off, or one of its ``choices``.
    SETTING_KINDS = ("bool", "choice")

    def __init__(self, *tables: ConversionTable, owner: Any = None) -> None:
        """
        Parameters:
            *tables: What each library converts.
            owner: What holds the call of a step with no ``run``: its method of
                the step's name, looked up when the step runs.
        """
        self._owner = owner
        self.formats: Dict[str, FileFormat] = {}
        self.steps: Tuple[ConversionStep, ...] = ()
        for table in tables:
            self._join(table)

    def _join(self, table: ConversionTable) -> None:
        for name, fmt in table.formats.items():
            known = self.formats.get(name, FileFormat(fmt.label, ()))
            extensions = dict.fromkeys(known.extensions)
            for extension in map(str.lower, fmt.extensions):
                has = self.format_of(f"file{extension}")
                if has in (None, name):
                    extensions[extension] = None
                else:
                    self.logger.warning(f"{extension} is {self.formats[has].label}'s: {fmt.label} does not read it.")
            if extensions:
                self.formats[name] = FileFormat(known.label, tuple(extensions))
        for step in table.steps:
            unknown = [name for name in (step.source, step.target) if name not in self.formats]
            taken = next(
                (s for s in self.steps if s.method == step.method or s[:2] == step[:2]), None
            )
            if unknown or taken:
                why = f"no format {', '.join(unknown)}" if unknown else f"{taken.method} is used"
                self.logger.warning(f"Conversion {step.method} left out: {why}.")
                continue
            self.steps += (step,)

    @classmethod
    def installed(cls) -> List[ConversionTable]:
        """The tables installed packages add (:attr:`GROUP`), by entry name, but
        for those :attr:`WITHHELD`. One that does not load, or is no such table,
        is left out, with a warning: it takes nothing else with it."""
        from pythontk.core_utils.package_manager import PackageManager

        # By name: a package on the path twice (a checkout and its install) is one.
        points: Dict[str, Any] = {}
        for point in PackageManager.entry_points(cls.GROUP):
            points.setdefault(point.name, point)
        tables = []
        for name in sorted(set(points) - cls.WITHHELD):
            try:
                tables.append(cls._checked(points[name].load()()))
            except Exception as error:  # another package's code: whatever it raises
                cls.logger.warning(
                    f"The conversions of {name!r} are left out: {type(error).__name__}: {error}"
                )
        return tables

    @classmethod
    def _checked(cls, table: Any) -> ConversionTable:
        """*table* where it is one a planner and a front end can read as it
        stands; what is wrong with it raised otherwise."""
        formats, steps = table
        for name, fmt in formats.items():
            if not isinstance(fmt, FileFormat) or isinstance(fmt.extensions, str):
                raise TypeError(f"format {name!r} is no FileFormat with a tuple of extensions")
        if isinstance(steps, ConversionStep) or not all(isinstance(step, ConversionStep) for step in steps):
            raise TypeError("its steps are no tuple of ConversionStep")
        for step in steps:
            if not callable(step.run):
                raise TypeError(f"step {step.method} has no run")
            for setting in step.settings:
                missing = {"key", "kind", "label", "default"} - set(setting)
                if missing:
                    raise ValueError(f"a setting of {step.method} has no {', '.join(sorted(missing))}")
                if setting["kind"] not in cls.SETTING_KINDS:
                    kinds = ", ".join(cls.SETTING_KINDS)
                    raise ValueError(f"setting {setting['key']} of {step.method} is a {setting['kind']!r}, not one of {kinds}")
                if setting["kind"] == "choice" and setting["default"] not in [value for _, value, _ in setting["choices"]]:
                    raise ValueError(f"setting {setting['key']} of {step.method} does not offer its default")
        return ConversionTable(formats, tuple(steps))

    # ------------------------------------------------------------ planning
    def _known(self, name: str) -> FileFormat:
        if name not in self.formats:
            raise ValueError(f"No format {name!r}: there are {', '.join(self.formats)}.")
        return self.formats[name]

    def format_of(self, path: str) -> Optional[str]:
        """The name of the format of the file at *path*, read off its extension
        (any case), or None for a file of no format known."""
        extension = os.path.splitext(str(path))[1].lower()
        return next((name for name, fmt in self.formats.items() if extension in fmt.extensions), None)

    def sources(self) -> Tuple[str, ...]:
        """The formats converted from, in the steps' order."""
        return tuple(dict.fromkeys(step.source for step in self.steps))

    def targets(self, source: Optional[str] = None) -> Tuple[str, ...]:
        """The formats converted to, in the steps' order.

        Parameters:
            source: A format name: only those a :meth:`route` reaches from it
                (never *source* itself). None: every format a step writes.

        Raises:
            ValueError: *source* is no format known.
        """
        written = tuple(dict.fromkeys(step.target for step in self.steps))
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
                for step in self.steps:
                    if step.source == name and step.target not in chains:
                        chains[step.target] = chains[name] + (step,)
                        following.append(step.target)
            frontier = following
        return chains

    def route(self, source: str, target: str) -> Tuple[ConversionStep, ...]:
        """The shortest chain of steps from *source* to *target*.

        Raises:
            ValueError: Either is no format known, or no chain joins them
                (*source* is *target*, or nothing reads what it writes), saying
                what *source* converts to.
        """
        self._known(target)
        chain = self._reached(source).get(target) if source != target else None
        if not chain:
            writes = [self.formats[name].label for name in self.targets(source)]
            raise ValueError(
                f"There is no {self.formats[source].label} to {self.formats[target].label}: "
                f"{self.formats[source].label} converts to {', '.join(writes) or 'nothing'}."
            )
        return chain

    # ------------------------------------------------------------- running
    def convert(
        self,
        src: str,
        to: str,
        *,
        progress: Optional[Callable[..., Optional[bool]]] = None,
        **options: Mapping[str, Any],
    ) -> str:
        """Convert the file at *src* to the format *to*, by the :meth:`route`
        from its own (:meth:`format_of`).

        Where a step writes:

        * a file between two steps goes to a scratch folder
          (``TempArtifacts.scoped``), removed once the route is done: written
          beside the source, it could replace a file of the person's;
        * a step that writes a folder of its own writes it where it always does,
          and the next step writes beside what it made;
        * the last step writes where it writes by default, beside its input
          and named after it, or, after a scratch file, beside *src* and named
          after it. A ``dst`` in its options wins.

        Parameters:
            src: The source file.
            to: The name of the format to write.
            progress: Handed to each step that has a ``run``.
            **options: ``{step method: its keyword arguments}``. A step the
                route does not take ignores its own.

        Returns:
            The path written.

        Raises:
            TypeError: An option names no step.
            ValueError: *src* is of no format known, or no route reaches *to*
                from it.
            Whatever a step raises.
        """
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        unknown = sorted(set(options) - {step.method for step in self.steps})
        if unknown:
            steps = ", ".join(step.method for step in self.steps)
            raise TypeError(f"convert: no step {', '.join(unknown)}; the steps are {steps}.")
        source = self.format_of(src)
        if source is None:
            readable = ", ".join(ext for name in self.sources() for ext in self.formats[name].extensions)
            raise ValueError(f"No conversion reads {src} ({readable}).")
        chain = self.route(source, to)
        folder, stem = os.path.split(os.path.splitext(str(src))[0])
        path = str(src)
        # Whether *path* is scratch this route handed out: known, never read
        # off where it lies (a person's own file may sit under the temp root).
        scratched = False
        with TempArtifacts.scoped("file_conversions") as scratch:
            work = None
            for number, step in enumerate(chain):
                call = dict(options.get(step.method) or {})
                last = number == len(chain) - 1
                placed = not step.folder and "dst" not in call
                if placed:
                    extension = self.formats[step.target].extensions[0]
                    if not last:
                        # A file between two steps is scratch: written beside
                        # the source it could replace a file of the person's.
                        work = work or scratch.dir_path()
                        call["dst"] = os.path.join(work, stem + extension)
                    elif scratched:
                        call["dst"] = os.path.join(folder, stem + extension)
                    # Else the step's own default: beside its input, named
                    # after it (a CAD folder's FBX beside its GLB).
                if step.run:
                    path = step.run(path, progress=progress, **call)
                else:
                    path = getattr(self._owner, step.method)(path, **call)
                scratched = placed and not last
        return path
