# !/usr/bin/python
# coding=utf-8
"""What a script says of itself: the words of its header, declared once.

A script a bridge runs states what it is in comment lines at its top, one word a line::

    # Mode: round_trip
    # Timeout: 10800
    # Tool: lightmap
    # Row: __SAMPLES__ int 256 "Samples" min=1

:class:`ScriptDeclaration` has a field for each word. The reader is
:meth:`~pythontk.ScriptTemplate.declared`; nothing lies beside a script, so nothing of it
falls out of step with it.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec

__all__ = ["ScriptDeclaration"]

_field = SchemaSpec.spec_field


@dataclass
class ScriptDeclaration(SchemaSpec):
    """What one script says of itself. A field's key is its word in the header; a word a
    script leaves out is ``None`` (no rows: an empty list), and the bridge's own answer
    stands.

    Example:
        >>> ScriptDeclaration.words()
        ('Mode', 'Output', 'Extension', 'Timeout', 'Tool', 'Rows', 'Row')
    """

    TYPED = True

    #: ``{word: the tuple a script written before the header states it by}``, which the
    #: reader still reads. No script of the packages' own is written so.
    OLD = {"Mode": "BRIDGE_MODES", "Output": "BRIDGE_OUTPUT", "Extension": "BRIDGE_OUTPUT_EXT", "Timeout": "BRIDGE_TIMEOUT"}
    #: The words that read wherever they are in a script, as scripts written before the
    #: header have them; the others are read from the header alone.
    ANYWHERE = ("Rows", "Row")
    #: How the path of what a blocking script writes is chosen: a person names the file,
    #: or the bridge does, for one it reads back and nobody opens.
    OUTPUTS = ("prompt", "auto")

    modes: List[str] = _field(key="Mode", help="The hand-off shapes it serves (``send_to``, ``save_as``, ``round_trip``), the first its usual.")
    output: str = _field(key="Output", choices=OUTPUTS, help="How the path of what it writes is chosen.")
    extension: str = _field(key="Extension", help="The extension of what it writes, with its period.")
    timeout: float = _field(key="Timeout", help="The seconds it may take, where it outlasts the bridge's own.")
    tool: str = _field(key="Tool", help="The tool that fills what it is sent and lands what it brings back, by name.")
    uses: List[str] = _field(key="Rows", default_factory=list, help="The panel's own rows it reads, each by its key.")
    rows: List[Dict[str, Any]] = _field(key="Row", default_factory=list, help="The rows it declares for itself, a line each.")
    #: Each line that could not be read, a sentence each. No part of the shape.
    problems: List[str] = field(default_factory=list)

    @classmethod
    def words(cls) -> Tuple[str, ...]:
        """The words a header has, in the order they are declared."""
        return tuple(cls._keyed())

    def state(self, word: str, value: Any) -> None:
        """Have *word* say *value*."""
        setattr(self, self._keyed()[word][0], value)

    def stated(self, word: str) -> Any:
        """What *word* says, ``None`` where the script leaves it out."""
        return getattr(self, self._keyed()[word][0])
