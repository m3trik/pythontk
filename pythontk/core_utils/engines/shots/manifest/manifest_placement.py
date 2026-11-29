# !/usr/bin/python
# coding=utf-8
"""ManifestPlacement -- the first pose of a helper a placing row is given where the scene has none.

A word that places something (a build sheet's ``travel``, ``indicate``, ``picture``: its ``places``)
happens at an object, named in the row's ``where``: a viewpoint the user stands on, the spot a
pointer's tip rests at, a picture's camera. That object is the truth, and a person moves it; where a scene has none
yet, a tool makes it once and this says where: a plain first pose, read from bounds alone, with
no line of sight and no guess at what a part is. Declared once here, host-free; each host measures
its scene (:class:`PlacementScene`, :class:`PlacementTarget`), and makes or moves the object a
:class:`HelperPlan` describes -- the pose, its axes and what it rides are worked out here, once.
"""

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from pythontk.geo_utils.spot_placement import SpotPlacement
from pythontk.math_utils.quaternion import Quaternion

Vector = Tuple[float, float, float]
Bounds = Tuple[Sequence[float], Sequence[float]]


class PlacementScene(NamedTuple):
    """What a host measured of its scene at one frame, for every helper placed there
    (:meth:`ManifestPlacement.plan`).

    Attributes:
        up: The up axis's index (1: ``Y``; 2: ``Z``).
        unit: The placement's units in a metre: the units the bounds, the floor and the rays are
            given in.
        scale: The scene's units in one of the placement's (a host may place in an internal
            unit, its rays', while its scene is in another); 1 where they are one.
        floor: The floor's height on the up axis, in the placement's units; ``None``: the
            delivery's lowest point.
        rays: What the scene casts rays through (``ptk.ProbeRays``); ``None``: bounds alone.
    """

    up: int = 1
    unit: float = 1.0
    scale: float = 1.0
    floor: Optional[float] = None
    rays: Any = None


class PlacementTarget(NamedTuple):
    """What a row is about, as the host found it at the row's frame.

    Attributes:
        node: Its node, as the host names it: what an arrow or a picture's camera rides.
        delivery: Its delivery's root (its topmost parent): what a viewpoint rides.
        box: Its bounds ``(low, high)`` in the placement's units; a node with no shape under it
            a point where it stands.
        whole: The delivery's bounds: its middle says which side is outer.
        owners: The ray set's owners that are it (a line that reaches them sees it).
    """

    node: str
    delivery: str
    box: Bounds
    whole: Bounds
    owners: Sequence[Any] = ()


class HelperPlan(NamedTuple):
    """A helper as a host makes it, or moves one Placement made, in the scene's units.

    Attributes:
        purpose: What it is placed for (``stand``, ``point``, ``view``).
        kind: What it is (:attr:`ManifestPlacement.KINDS`: ``camera``, ``locator``).
        position: Where it stands, in world space.
        axes: The world directions of its own ``X``, ``Y`` and ``Z``, each of length 1
            (:meth:`ManifestPlacement.axes`): its forward along its aim, its up kept level.
        rides: The node it is made a child of (:attr:`ManifestPlacement.RIDES`).
        size: A locator's size (:attr:`ManifestPlacement.LOCATOR_SIZE`).
    """

    purpose: str
    kind: str
    position: Vector
    axes: Tuple[Vector, Vector, Vector]
    rides: str
    size: float

    @property
    def matrix(self) -> List[float]:
        """Its world matrix: 16 floats, an axis a row and the position last (row vectors); a host
        whose matrices hold an axis a column reads it transposed."""
        rows = [list(axis) + [0.0] for axis in self.axes]
        return [c for row in rows for c in row] + list(self.position) + [1.0]


@dataclass
class HelperRow:
    """One placing row of a step and the object it happens at, as a manifest shows it
    (``ShotManifest.helper_rows``).

    Attributes:
        step_id: Its step.
        word: Its word (``travel``, ``indicate``, ``picture``).
        purpose: What its word places for (``stand``, ``point``, ``view``).
        target: Its first Target, as the sheet writes it (``""``: none).
        name: Its object's name (``""``: it has none): the ``where`` it names, else its own
            helper's (:meth:`ManifestPlacement.helper_name`).
        own: Whether that is its own helper: the row names none.
        sheet_where: Where a Local Edit swapped its object, the ``where`` the sheet's row has
            (``""``: none, its own helper); ``None`` where nothing swapped it.
        state: A ``StepStatus.CHIP_STATES`` key: ``to_place`` (Build makes it), ``to_check``
            (a build placed it and nobody has looked), ``placed``, ``unplaceable`` (*why*)
            (``StepStatus.HELPER_STATES``), or ``off`` (its word turned off).
        why: Its state in a person's words, where the state alone does not say it.
        frame: Where in the timeline its row's step starts (its shot's first frame), as the
            scene is placed by; ``None`` before its step has a shot.
        made: Whether Placement made it (the scene's record of it): Place Again's to move.
        index: Its row's place in its step's ``rows``: what a swap of it edits.
    """

    step_id: str
    word: str
    purpose: str
    target: str
    name: str
    own: bool = False
    sheet_where: Optional[str] = None
    state: str = ""
    why: str = ""
    frame: Optional[float] = None
    made: bool = False
    index: int = -1

    @property
    def swapped(self) -> bool:
        """Whether a Local Edit chose its object (:attr:`sheet_where` says what the sheet has)."""
        return self.sheet_where is not None

    @property
    def placeable(self) -> bool:
        """Whether Place Again may move its object: one Placement made, or the row's own helper
        (named by the rule only Placement names by), standing in the scene."""
        return self.state in ("placed", "to_check") and (self.made or self.own)


class ManifestPlacement:
    """The plain first pose of a placing row's helper, by what it is placed for."""

    #: What a helper is, by the purpose it is placed for (``ManifestActions.PURPOSES``): a
    #: picture is taken from a camera; a viewpoint and a pointer's tip are plain locators.
    #: A held part's place (``hold``) is its own pose in its take, so none is made for it.
    KINDS: Dict[str, str] = {"stand": "locator", "point": "locator", "view": "camera"}
    #: What a helper rides, by its purpose: a pointer and a camera are children of what
    #: they are for (a door swung open carries them); a viewpoint stands under the delivery.
    RIDES: Dict[str, str] = {"stand": "delivery", "point": "target", "view": "target"}
    #: The first word of a helper's own name, by its purpose (:meth:`helper_name`).
    PREFIXES: Dict[str, str] = {"stand": "VIEW", "point": "POINT", "view": "CAM"}

    @staticmethod
    def _parts(name: Any) -> list:
        """*name*'s path, its names in order (``|`` or ``\\`` between them)."""
        return [
            part.strip()
            for part in str(name or "").replace("\\", "|").split("|")
            if part.strip()
        ]

    @staticmethod
    def _clean(text: str) -> str:
        return re.sub(r"[^0-9A-Za-z_]+", "_", text).strip("_")

    @classmethod
    def helper_name(
        cls, purpose: str, step: str, target: str, among: Sequence[str] = ()
    ) -> str:
        """The name of the helper a placing row has when it names none (its ``where`` empty):
        ``<KIND>_<step>_<target>`` (``CAM_B02_LCKR_DOOR_GRP``), *target* by its node's own name (a
        path's last part) -- or, where another target *among* the step's ends with that name, by
        the fewest trailing names of its path no other's ends with (``PANEL|LATCH`` beside
        ``DOOR|LATCH``: ``CAM_A01_PANEL_LATCH``) -- anything but a letter, a digit or ``_`` an ``_``.

        One name per row, derived from what the step says, so every tool that reads the sheet
        names the same object (:meth:`helper_names` reads a step's rows so): two pictures in a step
        have two targets and two names; two rows of one purpose and one target in a step are told
        apart only by a ``where`` (the sheet's check says so). Rename it, or use another object, by
        writing its name in ``where``.

        Parameters:
            purpose: What the helper is placed for (:attr:`PREFIXES`).
            step: The row's step's ID.
            target: The row's Target, as the sheet writes it.
            among: The Targets of the step's other rows naming a helper of *purpose*
                (:meth:`helper_names`); empty, the target's own name.

        Raises:
            ValueError: *purpose* places no helper, or *step* or *target* is empty.
        """
        prefix = cls.PREFIXES.get(purpose)
        if prefix is None:
            raise ValueError(
                "no helper is named for %r: one of %s" % (purpose, sorted(cls.PREFIXES))
            )
        parts = cls._parts(target)
        if not step or not parts:
            raise ValueError("a helper's name needs its step and its target")
        others = [path for path in map(cls._parts, among) if path != parts]
        count = 1
        while count < len(parts) and any(
            path[-count:] == parts[-count:] for path in others
        ):
            count += 1
        return "%s_%s_%s" % (
            prefix,
            cls._clean(step),
            cls._clean("_".join(parts[-count:])),
        )

    @classmethod
    def helper_names(
        cls, step: str, rows: Sequence[Mapping[str, Any]]
    ) -> List[Optional[str]]:
        """The name of each of a step's *rows*' own helper (:meth:`helper_name`), ``None`` for a row
        that has none: one that names its object (its ``where``), places nothing a helper is named
        for, or has no Target. Each row's first Target is told apart from the Targets of the step's
        other rows of its purpose that have one.

        Parameters:
            step: The step's ID.
            rows: The step's rows, as the reader made them (``places``, ``assets``, ``settings``).
        """
        from pythontk.core_utils.engines.shots.manifest.manifest_actions import (
            ManifestActions,
        )

        def own(row: Mapping[str, Any]) -> bool:
            named = str(
                (row.get("settings") or {}).get(ManifestActions.WHERE) or ""
            ).strip()
            return (
                row.get("places") in cls.PREFIXES
                and bool(cls._parts((row.get("assets") or [""])[0]))
                and not named
            )

        placing = [row for row in rows if own(row)]
        return [
            cls.helper_name(
                row["places"],
                step,
                row["assets"][0],
                [
                    target
                    for other in placing
                    if other["places"] == row["places"]
                    for target in other["assets"]
                ],
            )
            if own(row)
            else None
            for row in rows
        ]

    #: The placement's own measures (``ptk.SpotPlacement``), named here for what a helper is made with.
    STAND_OFF = SpotPlacement.STAND_OFF
    GAP = SpotPlacement.GAP
    POINTER = SpotPlacement.POINTER
    VIEW_ANGLE = SpotPlacement.VIEW_ANGLE
    MARGIN = SpotPlacement.MARGIN
    LEAST_FRAMED = SpotPlacement.LEAST_FRAMED

    @classmethod
    def outer(cls, target: Bounds, delivery: Optional[Bounds], up: int = 1) -> Vector:
        """The level way out of the delivery at *target* (``ptk.SpotPlacement.outer``)."""
        return SpotPlacement(up=up).outer(target, delivery)

    @classmethod
    def first_pose(
        cls,
        purpose: str,
        target: Bounds,
        delivery: Optional[Bounds] = None,
        up: int = 1,
        unit: float = 1.0,
        floor: Optional[float] = None,
        rays: Any = None,
        owners: Sequence[Any] = (),
    ) -> Tuple[Vector, Vector]:
        """Where a helper placed for *purpose* first stands, and what it faces: ``ptk.SpotPlacement``, the one
        placement every tool uses (``stand``: on the floor outside the target, facing it level; ``point``: a
        pointer's tip by it, above where free; ``view``: a camera that frames it, seeing the most of it).

        Parameters:
            purpose: ``stand``, ``point`` or ``view``.
            target: What the row is about: its bounds ``(low, high)``, in the scene's units, as the scene stands at
                the row's step.
            delivery: The whole delivery's bounds: its middle says which side is outer. ``None``: the target's own.
            up: The up axis's index (1: ``Y``; 2: ``Z``).
            unit: The scene's units in a metre (100 in a centimetre scene).
            floor: The floor's height on the up axis, where a host knows it. ``None``: the delivery's lowest point.
            rays: What the host casts rays through (``ptk.ProbeRays``): what is seen decides among spots. ``None``:
                bounds alone.
            owners: The ray set's owners that are the target (a line that reaches them sees it).

        Returns:
            ``(position, aim)``: where the helper stands and the point it faces, in the scene's units.

        Raises:
            ValueError: *purpose* places no helper (:attr:`KINDS`).
        """
        if purpose not in cls.KINDS:
            raise ValueError(
                "no helper is placed for %r: one of %s" % (purpose, sorted(cls.KINDS))
            )
        place = SpotPlacement(rays=rays, up=up, unit=unit)
        if purpose == "stand":
            return place.stand(target, delivery, floor=floor, owners=owners)
        # Placed for the eyes of the viewpoint this build makes: on the host's floor, never a guessed one.
        eyes = place.eyes(target, delivery, floor=floor, owners=owners)
        if purpose == "view":
            return place.view(target, delivery, eyes=eyes, owners=owners)
        return place.point(target, delivery, eyes=eyes, owners=owners)

    #: Which way a helper faces, along its own ``Z``, by what it is: a camera looks down its
    #: ``-Z`` (as the hosts' cameras do), a locator faces its ``+Z``.
    FORWARD: Dict[str, float] = {"camera": -1.0, "locator": 1.0}
    #: A locator helper's size, in metres.
    LOCATOR_SIZE = 0.1

    @staticmethod
    def axes(
        position: Sequence[float],
        aim: Sequence[float],
        up: int = 1,
        forward: float = 1.0,
        level: Optional[Sequence[float]] = None,
    ) -> Tuple[Vector, Vector, Vector]:
        """The world directions of the own ``X``, ``Y`` and ``Z`` of a helper standing at
        *position* and facing *aim* (``ptk.Quaternion.look_rotation``, its matrix's columns):
        its forward (``Z`` times *forward*: -1 for a camera) along the way to *aim*, its ``Y``
        as near the up axis as that leaves it -- *level* where the way is straight up or down
        (an arrow over its part), so it never spins about it.

        Parameters:
            position: Where it stands.
            aim: The point it faces.
            up: The up axis's index (1: ``Y``; 2: ``Z``).
            forward: Along which way of its ``Z`` it faces (:attr:`FORWARD`).
            level: A level direction for a way straight up or down; ``None``: the world axis
                least along it.

        Raises:
            ValueError: *aim* is where it stands.
        """
        way = [forward * (a - p) for a, p in zip(aim, position)]
        upward = [1.0 if i == up else 0.0 for i in range(3)]
        try:
            m = Quaternion.to_matrix(Quaternion.look_rotation(way, upward, fallback_up=level))
        except ValueError:
            raise ValueError("a helper faces a point other than where it stands") from None
        return tuple(tuple(m[r][c] for r in range(3)) for c in range(3))

    @classmethod
    def plan(cls, purpose: str, target: PlacementTarget, scene: PlacementScene) -> HelperPlan:
        """The helper a row placing for *purpose* is given, by *target* in *scene*: its first pose
        (:meth:`first_pose`), the axes that face it there (:meth:`axes`; level where it looks
        straight down, the delivery's outer way), what it rides (:attr:`RIDES`) and its size, in
        the scene's units -- what each host makes (or Place Again moves), never works out.

        Parameters:
            purpose: ``stand``, ``point`` or ``view``.
            target: What the row is about, as the host found it (:class:`PlacementTarget`).
            scene: The scene at the row's frame (:class:`PlacementScene`).

        Raises:
            ValueError: *purpose* places no helper (:attr:`KINDS`).
        """
        position, aim = cls.first_pose(
            purpose,
            target.box,
            target.whole,
            up=scene.up,
            unit=scene.unit,
            floor=scene.floor,
            rays=scene.rays,
            owners=target.owners,
        )
        kind = cls.KINDS[purpose]
        axes = cls.axes(position, aim, scene.up, cls.FORWARD[kind], cls.outer(target.box, target.whole, scene.up))
        return HelperPlan(
            purpose=purpose,
            kind=kind,
            position=tuple(c * scene.scale for c in position),
            axes=axes,
            rides=target.node if cls.RIDES[purpose] == "target" else target.delivery,
            size=cls.LOCATOR_SIZE * scene.unit * scene.scale,
        )

    @classmethod
    def focal_length(cls, aperture_height: float) -> float:
        """The focal length that gives a camera :attr:`VIEW_ANGLE` over a film (or sensor)
        *aperture_height* high, in the aperture's own unit."""
        return aperture_height * 0.5 / math.tan(math.radians(cls.VIEW_ANGLE) * 0.5)
