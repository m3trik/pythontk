# !/usr/bin/python
# coding=utf-8
"""A script's tool: what a script a bridge runs asks of the host around its run.

A bridge is a vehicle: it writes a payload, runs a script in the other app and
hands back what the run wrote. A script that needs more of the host (a payload
shaped its way, what came back taken into the scene) names a tool in its header
(``# Tool: <name>``, :class:`~pythontk.ScriptDeclaration`), and the bridge finds
it by that name in its one table (``ScriptLaunchBridge.TOOLS``). So a bridge
holds no word of any tool, and a tool is added as a row of the table and a line
of its script::

    class MyBridge(ptk.ScriptLaunchBridge):
        TOOLS = {"polish": "mypackage.polish:Polish"}   # or the class itself

    class Polish:
        def __init__(self, bridge): ...
        def produce(self, objects, request): ...          # the payload it is handed
        def land(self, result, objects, payload, request): ...   # what came back

A script that names none runs as the bridge alone (:class:`PureScriptTool`).

A tool's settings are the tool's too. Its class may state any of::

    DEFAULTS = {"PASSES": 4}                  # each setting its script reads, with its value
    def rows(cls): ...                        # {key: the row a panel shows for it}
    def tokens(cls, values): ...              # {token: text} it works out for its script

and a bridge gathers them from its table (:meth:`ScriptTools.defaults`,
:meth:`~ScriptTools.rows`, :meth:`~ScriptTools.tokens`) beside its own, so the
settings of a tool are declared nowhere in the bridge.
"""

from pkgutil import resolve_name
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Union, runtime_checkable

__all__ = ["ScriptTool", "PureScriptTool", "ScriptTools"]


@runtime_checkable
class ScriptTool(Protocol):
    """What a script's tool does on the host: before the run, and after it.

    Made for the bridge that runs its script (``factory(bridge)``), whose own
    writer and logger it works through.
    """

    def produce(self, objects: List[Any], request: Any) -> Optional[Any]:
        """The payload the script is handed (a :class:`~pythontk.Payload`), or
        ``None`` for a refusal it has already said."""

    def land(
        self, result: Dict[str, Any], objects: List[Any], payload: Any, request: Any
    ) -> Optional[Dict[str, Any]]:
        """Take what the run brought back into the host; the result, with what
        was done added, or ``None`` for a failure it has already said."""


class PureScriptTool:
    """The tool of a script that names none: the bridge's own payload, and the
    run's result as the bridge takes it."""

    def __init__(self, bridge: Any):
        self.bridge = bridge

    def produce(self, objects: List[Any], request: Any) -> Optional[Any]:
        return self.bridge._produce(objects, request)

    def land(
        self, result: Dict[str, Any], objects: List[Any], payload: Any, request: Any
    ) -> Optional[Dict[str, Any]]:
        return self.bridge._ingest(result, objects, payload, request)


class ScriptTools:
    """A bridge's table of tools, read: ``{name: factory}``, a factory the class
    (or any callable taking the bridge) or its ``"module:Class"``, imported when
    a script asks for it or the bridge gathers its tools' settings. A row that
    does not import is the bridge's own declaration broken, and raises as any
    import does."""

    @staticmethod
    def made(
        table: Mapping[str, Union[str, Callable[[Any], Any]]], name: str, bridge: Any, script: str = ""
    ) -> ScriptTool:
        """The tool *name* of *table*, made for *bridge*; the one that does
        nothing more than the bridge where *name* is empty.

        Parameters:
            table: The bridge's tools, by name.
            name: What the script asks for (its header's ``Tool``).
            bridge: The bridge that runs the script.
            script: The script's name, for the refusal.

        Raises:
            ValueError: The table has no tool of that name; the message names
                the script, the tool and the tools there are.
            TypeError: What the factory made is no :class:`ScriptTool`.
        """
        if not name:
            return PureScriptTool(bridge)
        factory = ScriptTools._kind((table or {}).get(name))
        if factory is None:
            known = ", ".join(sorted(table or {})) or "none"
            raise ValueError(
                f"The script {script!r} asks for the tool {name!r}, which {type(bridge).__name__} "
                f"does not have (it has: {known}). Correct its '# Tool:' line, or add the tool to "
                f"{type(bridge).__name__}.TOOLS."
            )
        tool = factory(bridge)
        if not isinstance(tool, ScriptTool):
            raise TypeError(f"The tool {name!r} is no ScriptTool: {type(tool).__name__} has no produce and land.")
        return tool

    @staticmethod
    def kinds(table: Mapping[str, Union[str, Callable[[Any], Any]]]) -> Dict[str, Any]:
        """Each tool of *table* by its name: the class (or callable) itself,
        imported where the table names it by its ``"module:Class"``."""
        return {name: ScriptTools._kind(factory) for name, factory in (table or {}).items()}

    @classmethod
    def defaults(cls, table: Mapping[str, Any], beside: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """The settings the tools of *table* bring, each with its value (a
        tool's ``DEFAULTS``), after the bridge's own where *beside* gives them.

        Raises:
            ValueError: Two tools declare one setting, or a tool one of *beside*.
        """
        return cls._gathered(table, lambda kind: getattr(kind, "DEFAULTS", None), "setting", beside)

    @classmethod
    def rows(cls, table: Mapping[str, Any], beside: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """The rows a panel shows for those settings, by key and in the table's
        order (a tool's ``rows()``), after the bridge's own where *beside* gives
        them; what a row is, is the panel's.

        Raises:
            ValueError: Two tools declare one row, or a tool one of *beside*.
        """
        return cls._gathered(table, lambda kind: kind.rows() if hasattr(kind, "rows") else None, "row", beside)

    @classmethod
    def tokens(cls, table: Mapping[str, Any], values: Mapping[str, Any]) -> Dict[str, str]:
        """The tokens the tools of *table* work out of *values* for their
        scripts, each as the text that replaces it (a tool's ``tokens(values)``).

        Raises:
            ValueError: Two tools declare one token.
        """
        return cls._gathered(table, lambda kind: kind.tokens(values) if hasattr(kind, "tokens") else None, "token")

    @staticmethod
    def _kind(factory: Any) -> Any:
        """*factory* itself, imported where it is a ``"module:Class"`` (the
        standard library's spelling and its reader, ``pkgutil.resolve_name``)."""
        return resolve_name(factory) if isinstance(factory, str) else factory

    @classmethod
    def _gathered(
        cls,
        table: Mapping[str, Any],
        read: Callable[[Any], Optional[Mapping[str, Any]]],
        what: str,
        beside: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """What *read* gives of each tool of *table*, as one mapping after
        *beside*; a key stated twice is refused, since one would silently win."""
        found: Dict[str, Any] = dict(beside or {})
        owner: Dict[str, str] = {key: "the bridge" for key in found}
        for name, kind in cls.kinds(table).items():
            for key, value in dict(read(kind) or {}).items():
                if key in owner:
                    first = owner[key] if owner[key] == "the bridge" else f"the tool {owner[key]!r}"
                    raise ValueError(
                        f"{first[0].upper()}{first[1:]} and the tool {name!r} both declare the {what} {key!r}: "
                        f"a {what} has one owner."
                    )
                owner[key] = name
                found[key] = value
        return found
