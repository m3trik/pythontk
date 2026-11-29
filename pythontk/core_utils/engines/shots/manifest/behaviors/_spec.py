# coding=utf-8
"""Schema for a *behavior* template file, defined as a dataclass.

:class:`BehaviorSpec` is the single source of truth for the shape of a behavior
``.json`` (the keying recipes applied to shot objects — fades, audio clips, …).
Like the CSV :class:`~...mapping._spec.MappingSpec`, it validates a loaded file,
generates a copy-me skeleton, and powers the generated ``BEHAVIOR_FORMAT.md`` —
all from one definition.  This is the second consumer of the shared
:class:`~pythontk.TemplateSet` machinery, so behavior and mapping templates are
discovered, validated, and documented the *same* way instead of via two
parallel loaders.

This module is DCC-free (pure schema), so it imports and validates without any
DCC runtime even though the DCC toolkits' sibling appliers key values via their
own scene API.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from pythontk import SchemaSpec

# Verification strategies understood by the DCC appliers' ``verify_behavior``.
KNOWN_VERIFY_MODES = ("exact", "values_in_range", "audio_clip")


class _BehaviorSpecInternal(object):
    """Internal helpers for BehaviorSpec (field validators)."""

    @staticmethod
    def validate_duration(value: Any) -> List[str]:
        """``duration`` is a frame count or the literal ``"from_source"``."""
        if value is None or value == "from_source":
            return []
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return []
        return [f'must be a number or "from_source", got {value!r}']

    @staticmethod
    def validate_verify(value: Any) -> List[str]:
        if not isinstance(value, dict):
            return ["expected a mapping with a 'mode' key"]
        mode = value.get("mode")
        if mode is not None and mode not in KNOWN_VERIFY_MODES:
            return [f"mode {mode!r} is not one of {list(KNOWN_VERIFY_MODES)}"]
        return []

    @staticmethod
    def validate_effect(value: Any) -> List[str]:
        """``effect`` names one of the scene recipe's effects."""
        from pythontk.core_utils.engines.shots.effect_recipe import EffectRecipe

        if value is None or value in EffectRecipe.EFFECTS:
            return []
        return [f"{value!r} is not one of {EffectRecipe.effect_names()}"]

    @staticmethod
    def validate_place(value: Any) -> List[str]:
        """``place`` = ``start`` | ``end`` | ``span`` | a fraction 0-1."""
        from pythontk.core_utils.engines.shots.effect_recipe import EffectRecipe

        if value is None or value in EffectRecipe.PLACES:
            return []
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return [] if 0.0 <= float(value) <= 1.0 else ["a fraction must be 0-1"]
        return [f"expected one of {list(EffectRecipe.PLACES)} or a fraction 0-1"]

    @staticmethod
    def validate_detect(value: Any) -> List[str]:
        """``detect`` = a list of regexes (matched case-insensitively)."""
        import re

        if isinstance(value, str) or not isinstance(value, list):
            return ["expected a list of regular expressions"]
        errs: List[str] = []
        for pattern in value:
            try:
                re.compile(pattern)
            except (re.error, TypeError) as exc:
                errs.append(f"{pattern!r} is not a valid regular expression: {exc}")
        return errs

    @staticmethod
    def validate_word(value: Any) -> List[str]:
        """``family`` / ``variant`` = a short non-empty string."""
        if value is None or (isinstance(value, str) and value.strip()):
            return []
        return [f"expected a non-empty string, got {value!r}"]

    @staticmethod
    def validate_attributes(value: Any) -> List[str]:
        """``attributes`` = {attr: {in?/out?: {offset,duration,values,anchor,tangent}}}."""
        if not isinstance(value, dict):
            return ["expected a mapping of {attribute: {in/out: key-block}}"]
        errs: List[str] = []
        for attr, phases in value.items():
            if not isinstance(phases, dict):
                errs.append(f"{attr!r} must map phase ('in'/'out') to a key block")
                continue
            for phase, block in phases.items():
                if phase not in ("in", "out"):
                    errs.append(f"{attr}.{phase}: phase must be 'in' or 'out'")
                if not isinstance(block, dict):
                    errs.append(f"{attr}.{phase}: must be a mapping")
                    continue
                vals = block.get("values")
                if vals is not None and not isinstance(vals, list):
                    errs.append(f"{attr}.{phase}.values: must be a list of numbers")
        return errs


@dataclass
class BehaviorSpec(SchemaSpec, _BehaviorSpecInternal):
    """Schema for one behavior template (see ``BEHAVIOR_FORMAT.md``)."""

    description: str = SchemaSpec.spec_field(
        help="One-line description of what the behavior does.",
        example="Fade objects in at shot start via visibility.",
        default="",
    )
    kind: List[str] = SchemaSpec.spec_field(
        help='Object kinds this applies to (e.g. ["scene"] or ["audio"]).',
        example=["scene"],
        default_factory=lambda: ["scene"],
    )
    effect: str = SchemaSpec.spec_field(
        help=(
            "The scene recipe's effect this behavior keys -- `fade_in`, "
            "`fade_out`, `pulse`, `ghost` or `clip`. The recipe (Render Effects / "
            "Audio Clips) says HOW it is keyed, the same way a hand-keyed one "
            "is; the template says only where it goes (`place`). A template "
            "with an `effect` keys no `attributes` of its own."
        ),
        validate=_BehaviorSpecInternal.validate_effect,
        example="fade_in",
        default=None,
    )
    place: Any = SchemaSpec.spec_field(
        help=(
            "Where the `effect` goes in the shot: `start`, `end`, `span` "
            "(across it) or a fraction 0-1 between the start and end "
            "placements. An object's several fades are spread in doc order "
            "whatever their own placement."
        ),
        validate=_BehaviorSpecInternal.validate_place,
        example="start",
        default=None,
    )
    duration: Any = SchemaSpec.spec_field(
        help='Length in frames, or "from_source" to size to an audio clip.',
        validate=_BehaviorSpecInternal.validate_duration,
        default=None,
    )
    attributes: Dict[str, Any] = SchemaSpec.spec_field(
        help=(
            "Keyframe blocks per attribute, split into in/out phases -- a "
            "custom template keying its own channels (an `effect` template "
            "has none)."
        ),
        validate=_BehaviorSpecInternal.validate_attributes,
        default=None,
    )
    verify: Dict[str, Any] = SchemaSpec.spec_field(
        help="How verification checks the authored keys.",
        validate=_BehaviorSpecInternal.validate_verify,
        example={"mode": "values_in_range"},
        default=None,
    )
    detect: List[str] = SchemaSpec.spec_field(
        help=(
            "Phrases (regexes, case-insensitive, `^`/`$` per line) that name "
            "this behavior in a doc's text or behaviors column -- how a sheet's "
            "prose finds it.  A phrase with a named group `object` also names "
            "the object the behavior is for, so a step whose asset cells are "
            "empty can list it (`ColumnMap.object_source`)."
        ),
        validate=_BehaviorSpecInternal.validate_detect,
        example=[r"\bfades?\s+in\b"],
        default=None,
    )
    family: str = SchemaSpec.spec_field(
        help=(
            "The behavior this template is a way of setting, when several "
            "are: `fade_in` and `fade_out` are both `fade`. A panel reads a "
            "family as one behavior -- one Key / Marker / Off choice, its "
            "name led by the family's and followed by the `variant` "
            "(*Fade · in*) -- while each template keeps its own name in "
            "saved data and deliveries."
        ),
        validate=_BehaviorSpecInternal.validate_word,
        default=None,
    )
    variant: str = SchemaSpec.spec_field(
        help="How this template sets its `family`, as its suffix reads (`in`, `out`).",
        validate=_BehaviorSpecInternal.validate_word,
        default=None,
    )

    #: A template keying channels of its own, for the reference (the skeleton
    #: is the recipe-driven form).
    CUSTOM_EXAMPLE = {
        "description": "Scale objects up at shot start.",
        "kind": ["scene"],
        "attributes": {
            "scaleY": {
                "in": {
                    "anchor": "start",
                    "offset": 0,
                    "duration": 15,
                    "values": [0.0, 1.0],
                    "tangent": "linear",
                }
            }
        },
        "verify": {"mode": "values_in_range"},
    }

    @classmethod
    def format_markdown(cls) -> str:
        """Generate the full ``BEHAVIOR_FORMAT.md`` reference from the schema SSoT."""
        skeleton = json.dumps(cls.skeleton(), indent=2)
        custom = json.dumps(cls.CUSTOM_EXAMPLE, indent=2)
        modes = ", ".join(f"`{m}`" for m in KNOWN_VERIFY_MODES)
        return f"""<!-- GENERATED by behaviors/_spec.py:format_markdown() — do not edit by hand. -->
# Shot Manifest — Behavior Template Format

A *behavior* is a `.json` file describing a keying recipe (a fade, an audio
clip, …) that the Shot Manifest applies to objects over a shot's time range.
Behavior names are referenced from a mapping's `default_behaviors` and from a
step's detected behaviors.

## Adding your own

Built-in behaviors ship read-only. **Your own** live in your writable templates
folder under `user_config_root()/shots/manifest_behaviors/`; a user file
shadows a built-in of the same name. They are discovered automatically and
available everywhere a behavior name is accepted. JSON is used (stdlib,
zero-dependency, and loadable in every DCC's bundled Python — the same format as
the CSV mapping templates).

{cls.to_markdown(title="Top-level keys")}

The built-in fades, highlight and clip name an `effect`: the scene's effect
recipe -- what Render Effects and Audio Clips edit -- says how it is keyed,
so a Build keys the same fade or pulse an artist keys by hand. A template that
keys channels of its own gives `attributes` instead.

Each `attributes.<attr>.<phase>` block holds: `anchor` (`start` | `end` | a
float 0–1), `offset` (frames), `duration` (frames), `values` (list keyframed
across the block), and `tangent` (e.g. `linear`, `step`).

Verification (`verify.mode`) is one of: {modes}.

## Skeleton (a scene fade)

```json
{skeleton}
```

## A template keying its own channels

```json
{custom}
```
"""
