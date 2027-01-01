# !/usr/bin/python
# coding=utf-8
"""The ``render_effects`` record's payload, declared once.

:attr:`pythontk.SceneRecords.VISIBILITY` names :class:`RenderEffectsRecord` as
its shape: what both DCCs' render effects publish through
``MeshConvert.build_visibility_tracks`` -- each channel's curve per take, and
the settings those curves scale (a highlight's color stops, a material's
emission color, strength, tint and states) -- and what every reader plays.

The curves ride the record, in every format alike, one per channel per take:
``keys`` ``[[seconds from the take's start, value, "step" | "linear"], ...]``,
each key's word the segment that follows it (glTF's ``STEP`` and ``LINEAR``,
OpenUSD's held and linear spline knots), two keys at one time a jump. That is
the curve form the hosts' effect producers, the per-take cutter
(``MeshConvert.clip_effect_curves``) and the GLB pointer writer share. Each
format's own form (a GLB's ``KHR_animation_pointer`` channels, a USD's time
samples) is written FROM the record for tools that are not ours, never read
back. No frame number or rate leaves the DCC: every time is relative to its
take.

Version 3 (2026-12-06): the curves moved from the file's curve proxies into the
record, and the ``channels`` lists went (the curves name them). Version 2 (the
curves on proxies) and 1 (ramps in frames) are refused: re-export.
"""

from dataclasses import dataclass
from typing import Any, List, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field

#: A color: linear ``[r, g, b]``.
_Colour = Tuple[float, float, float]


def _names_in(allowed: Tuple[str, ...]):
    """A ``validate`` callable: every name in the list is one of *allowed*,
    and none is repeated."""

    def check(value) -> List[str]:
        if not isinstance(value, list):
            return ["expected a list of channel names"]
        errors = [
            f"unknown channel {name!r}; expected one of {', '.join(allowed)}"
            for name in value
            if name not in allowed
        ]
        if len(set(map(str, value))) != len(value):
            errors.append("a channel is named twice")
        return errors

    return check


def _keys_problems(value) -> List[str]:
    """A curve's ``keys``: ``[time, value, "step" | "linear"]`` each, times
    from 0 and never going back."""
    if not isinstance(value, list) or not value:
        return ["expected a list of keys"]
    errors: List[str] = []
    last = 0.0
    for index, key in enumerate(value):
        if (
            not isinstance(key, (list, tuple))
            or len(key) != 3
            or not all(isinstance(n, (int, float)) and not isinstance(n, bool) for n in key[:2])
            or key[2] not in ("step", "linear")
        ):
            errors.append(f"key {index}: expected [seconds, value, 'step' or 'linear']")
            continue
        if key[0] < last:
            errors.append(f"key {index} at {key[0]} s is before the key ahead of it, or before 0")
        last = max(last, float(key[0]))
    return errors


def _transport():
    """The transport declaration, whose channel tables the names are held to
    (read at validation: ``scene_records`` resolves this module lazily)."""
    from pythontk.core_utils.engines.scene_export.scene_records import Transport

    return Transport()


@dataclass
class RenderEffectsTrack(SchemaSpec):
    """One node's effect settings: the highlight's color stops. A node whose
    curves need no setting has no entry."""

    TYPED = True

    node: str = _field(
        help="The node's name as its host names it: a label.",
        required=True,
        example="SIGN",
    )
    node_id: str = _field(help="The id the node carries in the file; absent: the file does not hold it.")
    highlight_color: _Colour = _field(
        help="The highlight's color at 1.0, linear RGB; absent for the default (white).",
        example=[0.1, 0.4, 1.0],
    )
    highlight_color_dim: _Colour = _field(
        help="The highlight's color at 0.0, linear RGB; absent for the default (black).",
        example=[0.0, 0.0, 0.0],
    )


@dataclass
class RenderEffectsState(SchemaSpec):
    """One named state of a material's emission: the tint and the weight a
    runtime sets when it switches to it."""

    TYPED = True

    name: str = _field(
        help="The state's name, as a runtime switches to it.",
        required=True,
        example="green",
    )
    tint: _Colour = _field(
        help=(
            "The color the material's emission color (or map) is multiplied "
            "by in this state, linear RGB; white keeps the material's own."
        ),
        required=True,
        example=[0.0, 1.0, 0.0],
    )
    weight: float = _field(
        help="The emission's weight in this state, 0..1 (0: off).",
        required=True,
        example=1.0,
    )


@dataclass
class RenderEffectsMaterial(SchemaSpec):
    """One material's emission settings: what its curves (a weight 0..1; a
    tint channel 0 or more) and its named states scale."""

    TYPED = True

    material: str = _field(
        help=(
            "The material's name, as the delivered material is named (the "
            "'materials' record's entry); where an import drops the namespace, "
            "the name after the last ':' joins."
        ),
        required=True,
        example="screen_mat",
    )
    states: List[RenderEffectsState] = _field(
        help=(
            "The emission's named states (a tint and a weight each), for a "
            "runtime that switches them by name; absent when it has none."
        ),
        nested=[RenderEffectsState],
    )
    emission_color: _Colour = _field(
        help=(
            "The emission's color at weight 1, linear RGB; absent: the "
            "material's own emissive color."
        ),
        example=[1.0, 0.5, 0.0],
    )
    emission_strength: float = _field(
        help=(
            "The emission's strength at weight 1 (a multiplier of the color, "
            "above 1 for a glow brighter than white); absent: the material's own."
        ),
        example=4.0,
    )
    tint: _Colour = _field(
        help=(
            "The tint the delivered material shows, linear RGB: its emission is "
            "color x strength x tint x weight, so a runtime reads its resting "
            "weight off the material over that; absent: white (no tint)."
        ),
        example=[0.0, 1.0, 0.0],
    )


@dataclass
class RenderEffectsCurve(SchemaSpec):
    """One channel's curve in one take: its keys in seconds from the take's
    start, pinned at both of the take's ends."""

    TYPED = True

    clip: str = _field(
        help=(
            "The take that plays it, as an audio cue names its clip: the "
            "file's take of that name, matched ignoring case; '' in a file "
            "with no shots, whose one take is the clip."
        ),
        required=True,
        example="A01",
    )
    target: str = _field(
        help=(
            "What it animates: a node, as its host names it, for a node "
            "channel; a material, as the delivered material is named, for a "
            "material channel. A material joins by its name (exactly, else the "
            "one of its leaf after the last ':', a tie never guessed); a node by "
            "'target_id', its name a label."
        ),
        required=True,
        example="DOOR",
    )
    target_id: str = _field(
        help=(
            "The id the node carries in the file, stated for a node channel "
            "alone; absent: the file does not hold it."
        ),
    )
    channel: str = _field(
        help=(
            "The channel: a node's 'visibility' (shown at 1, hidden at 0), "
            "'opacity' (its subtree's materials' alpha, 0..1) or 'highlight' "
            "(an added glow, 0..1); a material's 'emission' (its emission's "
            "weight, 0..1) or 'tint_r', 'tint_g', 'tint_b' (the tint its "
            "emission color is multiplied by, linear RGB)."
        ),
        required=True,
        example="opacity",
        validate=lambda value: _names_in(_transport().channels)([value]),
    )
    keys: List[List[Any]] = _field(
        help=(
            "[seconds from the take's start, value, interpolation] per key, "
            "in time order from 0: the interpolation, 'step' or 'linear', is "
            "the segment's after the key (the value held, or met linearly at "
            "the next key); two keys at one time are a jump. The first key "
            "is at 0 and the last at the take's end."
        ),
        required=True,
        example=[[0.0, 1.0, "linear"], [0.5, 0.0, "step"], [2.0, 0.0, "linear"]],
        default_factory=list,
        validate=lambda value: _keys_problems(value),
    )


@dataclass
class RenderEffectsRecord(SchemaSpec):
    """The ``render_effects`` record's payload: each channel's curve per take,
    and the settings those curves scale."""

    TYPED = True

    version: int = _field(
        help="The record's schema version (SceneRecords.VISIBILITY.version).",
        required=True,
        example=3,
    )
    tracks: List[RenderEffectsTrack] = _field(
        help="One per node whose effects have settings (a highlight's color stops).",
        required=True,
        nested=[RenderEffectsTrack],
        default_factory=list,
    )
    materials: List[RenderEffectsMaterial] = _field(
        help="One per material whose emission has settings; absent when none has.",
        nested=[RenderEffectsMaterial],
    )
    curves: List[RenderEffectsCurve] = _field(
        help=(
            "Each channel's curve, take by take in the order of the takes: a "
            "channel no take in play states is at rest (visibility 1, opacity "
            "1, highlight 0, emission and tint the material's own)."
        ),
        nested=[RenderEffectsCurve],
    )
