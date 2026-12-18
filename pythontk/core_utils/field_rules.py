# !/usr/bin/python
# coding=utf-8
"""Named values checked alone and against each other.

A form's fields often depend on each other: a list of limits holds one value
per level that another field states, a target must sit below a ceiling typed
beside it. Each field's own check is not enough, and a check that reads
several fields has to say which of them is wrong. :class:`FieldRules` holds
both as data: a field's *read* (its value as the rules see it, or the reason
it is refused) and *rules* over several values, each naming the fields its
failure marks. It knows nothing of widgets: a form marks the fields
:meth:`FieldRules.problems` names, and the code that acts on the values
reads them through :meth:`FieldRules.read`, so the two never disagree.

Weighed: a JSON Schema states one value's shape but not a rule across
fields with a sentence for the person who typed it; a form library brings
its own widgets. Neither fits a check the panel and the library share.
"""

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

Names = Union[str, Sequence[str]]


class FieldRules:
    """Fields, each with its own read, and rules over several of them.

    A check says a value is wrong by raising ``ValueError`` with the sentence
    to show; any other exception is a bug and propagates. Rules run in the
    order they were added, after every field's read. A rule that reads a
    field already refused is skipped, so a field shows its own root cause,
    not what follows from it; the first reason given for a field is the one
    it keeps.

    A value no field declares is read as it is: an expectation passed in
    beside the fields (the levels a group holds, a host's limit) that rules
    can read and never blame.

    Example::

        rules = (
            FieldRules()
            .field("low", float)
            .field("high", float)
            .rule(("low", "high"), check_below, blames="low")
        )
        rules.problems({"low": "3", "high": "2"})  # {"low": "..."}
        rules.read({"low": "1", "high": "2"})      # {"low": 1.0, "high": 2.0}
    """

    def __init__(self) -> None:
        self._reads: Dict[str, Optional[Callable[[Any], Any]]] = {}
        self._rules: List[Tuple[Tuple[str, ...], Callable[..., Any], Tuple[str, ...]]] = []

    @staticmethod
    def _names(names: Names) -> Tuple[str, ...]:
        return (names,) if isinstance(names, str) else tuple(names)

    def field(self, name: str, read: Optional[Callable[[Any], Any]] = None) -> "FieldRules":
        """Declare the field *name*.

        Parameters:
            name: The field's name, as the values passed to :meth:`problems`
                and :meth:`read` key it.
            read: ``read(value) -> value``: the field's value as the rules
                see it (a typed list parsed), raising ``ValueError`` for one
                it refuses. ``None``: the value as it is.

        Returns:
            This set, to chain.

        Raises:
            ValueError: *name* is declared already.
        """
        if name in self._reads:
            raise ValueError(f"The field {name!r} is declared already.")
        self._reads[name] = read
        return self

    def rule(self, reads: Names, check: Callable[..., Any], blames: Optional[Names] = None) -> "FieldRules":
        """Add a check over the values *reads* names.

        Parameters:
            reads: The values it reads, a name or several: fields, or values
                passed in beside them.
            check: ``check(*values)``, one per name in *reads*, in order,
                each as its field read it; raises ``ValueError`` saying what
                is wrong. Its return is ignored.
            blames: The fields its failure marks; all the fields of *reads*
                when ``None``.

        Returns:
            This set, to chain.

        Raises:
            ValueError: *blames* names a value that is no field.
        """
        names = self._names(reads)
        blamed = tuple(name for name in names if name in self._reads) if blames is None else self._names(blames)
        strangers = [name for name in blamed if name not in self._reads]
        if strangers:
            raise ValueError(f"A rule blames fields only, not {', '.join(map(repr, strangers))}.")
        self._rules.append((names, check, blamed))
        return self

    @property
    def fields(self) -> Tuple[str, ...]:
        """The fields' names, in the order they were declared."""
        return tuple(self._reads)

    def _run(self, values: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, str]]:
        """``(read, problems)``: every value as the rules see it, and each
        refused field's reason, in the order the fields were declared."""
        read: Dict[str, Any] = dict(values)
        found: Dict[str, str] = {}
        for name, reader in self._reads.items():
            value = values.get(name)
            if reader is None:
                read[name] = value
                continue
            try:
                read[name] = reader(value)
            except ValueError as error:
                found[name] = str(error)
        for names, check, blamed in self._rules:
            if any(name in found for name in names):
                continue
            try:
                check(*(read.get(name) for name in names))
            except ValueError as error:
                for name in blamed:
                    found.setdefault(name, str(error))
        problems = {name: found[name] for name in self._reads if name in found}
        return read, problems

    def problems(self, values: Mapping[str, Any]) -> Dict[str, str]:
        """Each field *values* get wrong, with the reason: empty when every
        field and rule takes them.

        Parameters:
            values: ``{name: value}``; a field missing from it is ``None``.
        """
        return self._run(values)[1]

    def read(self, values: Mapping[str, Any]) -> Dict[str, Any]:
        """Each field's value as its read gives it.

        Parameters:
            values: ``{name: value}``; a field missing from it is ``None``.

        Raises:
            ValueError: The first refused field's reason (:meth:`problems`).
        """
        read, problems = self._run(values)
        if problems:
            raise ValueError(next(iter(problems.values())))
        return {name: read[name] for name in self._reads}
