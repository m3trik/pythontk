# !/usr/bin/python
# coding=utf-8
"""What a person may choose of a scene that crosses to another application, said once:
:class:`TransferOptions`."""

from __future__ import annotations

import argparse
from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Tuple

from pythontk.core_utils.handoff.app_handoff import REDUCE_KEYS_PARAM, RIG_MODE_PARAM, RIG_MODES


class TransferOption(NamedTuple):
    """One choice: the *name* a call takes it by, the *param* a bridge's parameters and its
    templates do, its *default*, and what it says, as a person reads it. *made* is what the
    application a file is for alone makes of it, as a log says it: a file written with none
    of that application at hand has that part as the scene has it."""

    name: str
    param: str
    default: Any
    note: str
    choices: Tuple[str, ...] = ()
    made: str = ""


class TransferOptions:
    """Every choice a transfer offers, whichever door it goes through: a send, a save as, an
    import, a file converted, the command line. A door states no default and no name of its
    own; it says which it takes, and refuses a name that is none.

    Example:
        >>> TransferOptions.read({"lights": False})["rig_mode"]
        'rig'
        >>> TransferOptions.params({"lights": False})
        {'INCLUDE_LIGHTS': False}
    """

    #: Each at what a whole scene crosses with: a bridge that sends a selection says where it
    #: starts otherwise (its ``DEFAULTS``).
    ALL: Tuple[TransferOption, ...] = (
        TransferOption("rig_mode", RIG_MODE_PARAM, RIG_MODES[0], "how its rigs travel", RIG_MODES),
        TransferOption("include_animation", "INCLUDE_ANIMATION", True, "its motion"),
        TransferOption("materials", "INCLUDE_MATERIALS", True, "its materials"),
        TransferOption("lights", "INCLUDE_LIGHTS", True, "its lights"),
        TransferOption("scene_data", "INCLUDE_SCENE_DATA", True, "its shots, sounds and other records"),
        TransferOption("unit_scale", "APPLY_UNIT_SCALE", True, "its sizes turned into the other application's unit"),
        TransferOption("triangulate", "TRIANGULATE", False, "its faces cut into triangles"),
        TransferOption("reduce_keys", REDUCE_KEYS_PARAM, None, "how the keys baked are thinned (default: none is)", made="fewer of its baked keys"),
        TransferOption(
            "shader_type", "SHADER_TYPE", "auto", "the shader its materials become (default: each its own)", made="another shader of its materials"
        ),
    )

    @classmethod
    def names(cls) -> Tuple[str, ...]:
        """The name of each."""
        return tuple(option.name for option in cls.ALL)

    @classmethod
    def taken(cls, names: Optional[Iterable[str]] = None) -> List[TransferOption]:
        """The options called *names* (all by default), in the order declared."""
        wanted = cls.names() if names is None else set(names)
        return [option for option in cls.ALL if option.name in wanted]

    @classmethod
    def read(cls, asked: Mapping[str, Any] = (), names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """Each of the options *names* a door takes, as *asked*, else at its default.

        Raises:
            TypeError: *asked* names none of them.
            ValueError: A choice there is not.
        """
        options, asked = {option.name: option for option in cls.taken(names)}, dict(asked)
        for name in asked:
            if name not in options:
                raise TypeError(f"No option {name!r} here: {', '.join(options)}")
        for name, option in options.items():
            value = asked.setdefault(name, option.default)
            if option.choices and value not in option.choices:
                raise ValueError(f"{name} must be one of {option.choices}, not {value!r}")
        return {name: asked[name] for name in options}

    @classmethod
    def params(cls, values: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """*values* (each at its default, by default), as a bridge's parameters name them."""
        named = {option.name: option for option in cls.ALL}
        return {named[name].param: value for name, value in (cls.read() if values is None else values).items()}

    @classmethod
    def made(cls, values: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
        """``{name: what it is of a scene}`` of each option that the application a file is for
        alone acts on; with *values*, of those set there otherwise than by default."""
        return {o.name: o.made for o in cls.ALL if o.made and (values is None or values.get(o.name, o.default) != o.default)}

    @staticmethod
    def unmade(app: str, words: Iterable[str], file: str) -> str:
        """What is said of *file*, written with no *app* here to make *words* (:meth:`made`)."""
        return f"No {app} on this machine to make {' or '.join(words)} in {file}: each is as the scene has it."

    # ------------------------------------------------------- the command line
    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser, names: Optional[Iterable[str]] = None) -> None:
        """Give *parser* the options *names* (all by default): ``--rig-mode bake``,
        ``--no-lights``, ``--triangulate``. What it reads is :meth:`given`'s."""
        for option in cls.taken(names):
            word = option.name.replace("_", "-")
            if isinstance(option.default, bool):
                flag, act, note = (f"--no-{word}", "store_false", f"leave out {option.note}") if option.default else (f"--{word}", "store_true", option.note)
                parser.add_argument(flag, dest=option.name, action=act, help=note)
            else:
                said = f"{option.note} (default: {option.default})" if option.choices else option.note
                parser.add_argument(f"--{word}", choices=option.choices or None, default=option.default, help=said)

    @classmethod
    def given(cls, args: argparse.Namespace, names: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        """The options *names* as :meth:`add_arguments`' parser read them."""
        return {option.name: getattr(args, option.name) for option in cls.taken(names)}


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
