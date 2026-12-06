# !/usr/bin/python
# coding=utf-8
"""The ``animation`` record's payload, declared once.

:attr:`pythontk.SceneRecords.SHOTS` names :class:`AnimationRecord` as its
shape: what the shot store publishes on the ``data_export`` carrier
(``ShotStore.export_records``: mayatk's and blendertk's stores publish through
it, overriding scene lookups only) -- per shot what a clip cannot hold, its
description and the metadata its author wrote for it
(``ShotStore.shipped_metadata``), joined to the file's take of the same name,
and the scene's frame rate. The file carries one take per shot, named after
it and spanning its range; the takes are the timing.

One layout, two containers: a GLB carries this record as it stands, on its
``data_export`` node as the FBX does (``MeshConvert.apply_glb_animations``), each take
the glTF animation of its name -- so the rate rides it for the reader of a
format that holds none (glTF is in seconds), and a reader of one that states
its own (an FBX's time mode) uses that.

A USD holds one timeline and no takes, and OpenUSD has no form for them yet,
so a USD's record states each shot's ``start`` and ``end`` itself
(:meth:`AnimationRecord.ranged`): a stand-in, declared as
``pythontk.core_utils.upstream_patches.OPENUSD_TAKES``, for the day OpenUSD
states takes.

A typed :class:`~pythontk.SchemaSpec` declaration, so this one definition
validates a payload (``AnimationRecord.validate(payload)``), publishes its
JSON Schema, and is what ``m3trik/scripts/sync_scene_records.py`` generates the
WebXR runtime's JSDoc typedefs and unitytk's C# record types from -- a field
renamed here fails their checks until they are regenerated. Change a field
together with its producer, and bump the declared version
(``SceneRecords.SHOTS.version``).
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional

from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field


@dataclass
class AnimationShot(SchemaSpec):
    """One take of a shot, by name, and what a clip cannot hold: a shot's own
    takes each have an entry, a shot that holds none is its one take."""

    TYPED = True

    clip: str = _field(
        help=(
            "The take's clip name, unique ignoring case: the name of the "
            "file's take for it (one of the shot's own takes, else the shot's "
            "one take, spanning its range) and the join key to the imported "
            "animation clip."
        ),
        required=True,
        example="Intro",
    )
    description: str = _field(
        help="What the shot shows, as free text; absent when it has none.",
        example="The door swings open.",
    )
    metadata: Dict[str, Any] = _field(
        help=(
            "What the shot's author wrote for it, every value JSON: the keys "
            "the scene's Shot Manifest writes from what its sheet says "
            "(ShotManifest.MANIFEST_METADATA and the sheet's pass-through "
            "columns); absent when it has none. The tools' own bookkeeping on "
            "a shot stays in the scene."
        ),
        example={"section": "A"},
    )
    start: float = _field(
        help=(
            "Where the take starts, in seconds on the scene's timeline (its "
            "frame over 'fps': frame 1 is 1/fps), stated only in a file that "
            "holds no takes: a USD, whose one timeline a reader cuts here, at "
            "the time code seconds times the stage's timeCodesPerSecond. Absent wherever the "
            "file's take is the timing. A stand-in until OpenUSD states takes "
            "(pythontk's upstream patch 'OpenUSD: no takes')."
        ),
        example=0.0,
        readers=("usd", "unity"),
    )
    end: float = _field(
        help="Where the take ends, in seconds on the scene's timeline; stated with 'start'.",
        example=4.0,
        readers=("usd", "unity"),
    )


@dataclass
class AnimationRecord(SchemaSpec):
    """The ``animation`` record's payload: per shot its description and its
    metadata, each joined by name to the take the file carries for it, and
    the scene's frame rate."""

    TYPED = True

    version: int = _field(
        help=(
            "The record's schema version (SceneRecords.SHOTS.version): 3. A "
            "GLB carries the record under the key its retired GLB block rode "
            "at version 2, so 2 is skipped -- two shapes under one key and "
            "version would be read half-way; a reader refuses 1 (the FBX "
            "record before one take per shot) and 2 (that GLB block) alike, "
            "and the cure is a re-export."
        ),
        required=True,
        example=3,
    )
    shots: List[AnimationShot] = _field(
        help=(
            "One entry a take of the scene's shots, in timeline order, the "
            "order of the file's takes -- a stale shot's (every object it "
            "names gone and nothing keyed in its frames) too, unless the scene "
            "leaves stale shots out. Empty in a scene that animates and "
            "declares no shot: the "
            "record then states the rate alone."
        ),
        required=True,
        nested=[AnimationShot],
        default_factory=list,
    )
    fps: float = _field(
        help=(
            "The scene's frame rate, the rate its takes were cut at: for a "
            "reader of a format that states none (a glTF's animations are in "
            "seconds), so a GLB, which carries this record as it stands, can "
            "be stepped frame by frame. A reader of a format that states its "
            "own (an FBX's time mode) uses that; the two agree "
            "(ExportVerifier.check_animation_rate)."
        ),
        required=True,
        example=30.0,
    )

    @staticmethod
    def rate(payload: Mapping[str, Any]) -> Optional[float]:
        """*payload*'s ``fps``, or ``None`` where it states none a reader can
        turn frames into seconds with (absent, not a number, not positive)."""
        fps = payload.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or fps <= 0:
            return None
        return float(fps)

    @staticmethod
    def ranged(
        payload: Dict[str, Any], takes: Iterable[Mapping[str, Any]]
    ) -> Dict[str, Any]:
        """*payload* as a file that holds no takes states it (a USD): each
        shot's ``start`` and ``end`` in seconds, from the take of its clip's
        name, ignoring case.

        Parameters:
            payload: The record, as the shot store publishes it; left as it is.
            takes: ``[{"name", "start", "end"}]``, frames at the payload's
                ``fps``: the takes an FBX of the scene splits
                (``ShotStore.declared_takes``).

        Returns:
            A new payload, a shot no take names without a range; *payload*
            itself when it states no shots, or no rate to turn frames into
            seconds.
        """
        fps = AnimationRecord.rate(payload)
        if fps is None or not payload.get("shots"):
            return payload
        spans = {str(take["name"]).casefold(): take for take in takes}
        shots = []
        for shot in payload.get("shots") or []:
            take = spans.get(str(shot.get("clip", "")).casefold())
            shots.append(
                dict(shot, start=take["start"] / fps, end=take["end"] / fps) if take else shot
            )
        return dict(payload, shots=shots)
