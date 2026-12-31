# !/usr/bin/python
# coding=utf-8
"""One scene's world told in another's, where the two differ in the axis that is up and in the
length a unit is.

Plain tuples in :class:`~pythontk.Quaternion`'s convention: a matrix is rows for column
vectors, an angle is in degrees, a rotate order names the axis turned about first first.
"""

from typing import Sequence, Tuple, Union

from pythontk.math_utils._math_utils import MathUtils

Vec = Tuple[float, float, float]
Unit = Union[str, float]


class SceneCrossing:
    """What takes a scene's world to another's: by default a Y-up one in centimeters to a
    Z-up one in meters.

    Both ways are one rule: :attr:`back` is this one with its ends traded, so the half of a
    trip that writes and the half that reads cannot differ. The turn only trades axes: each
    number of it is 0, 1 or -1, and nothing is rounded by it.

    A node at the scene's root holds the change beside its own turn ``R``, in either of two
    ways (``T`` being :attr:`turn`, ``T R = R' T``):

    - after its own (``T R``): ``T`` a turn of its own (:attr:`stand`), its angles as they were;
    - before it (``R' T``): each angle about the axis its own lands on (:meth:`way`), in the
      order those come in (:meth:`order`).

    What hangs under a node is told in that node's axes, which do not change.

    Example:
        >>> crossing = SceneCrossing("y", "cm")
        >>> crossing.point((100.0, 200.0, 300.0))
        (1.0, -3.0, 2.0)
        >>> crossing.back.point((1.0, -3.0, 2.0))
        (100.0, 200.0, 300.0)
        >>> crossing.order("xyz"), crossing.axis("z"), crossing.back.stand
        ('xzy', ('y', -1.0), (-90.0, 0.0, 0.0))
    """

    def __init__(self, up: str = "y", unit: Unit = "cm", to_up: str = "z", to_unit: Unit = "m"):
        """
        Parameters:
            up: The axis that is up in the scene, ``"y"`` or ``"z"``; *to_up* in the other.
            unit: The length its numbers count: a word of ``MathUtils.LENGTH_UNIT_FACTORS``,
                or the meters in one; *to_unit* the other's.

        Raises:
            ValueError: Another axis, or a word the length table does not hold.
        """
        self.up, self.to_up = (str(axis).lower() for axis in (up, to_up))
        if not {self.up, self.to_up} <= {"y", "z"}:
            raise ValueError(f"a scene stands up on y or z, not {up!r} or {to_up!r}")
        self.unit, self.to_unit = unit, to_unit
        #: What a length is multiplied by.
        self.scale: float = self._meters(unit) / self._meters(to_unit)

    @staticmethod
    def _meters(unit: Unit) -> float:
        meters = MathUtils.metres_per_unit(unit)
        if not meters:
            raise ValueError(f"no length is {unit!r}")
        return meters

    @property
    def back(self) -> "SceneCrossing":
        """What takes the other scene's world to this one's."""
        return SceneCrossing(self.to_up, self.to_unit, self.up, self.unit)

    # ------------------------------------------------------------------ the rule
    def way(self, vector: Sequence[float]) -> Vec:
        """A direction; and a root's three angles, each about the axis its own lands on."""
        x, y, z = map(float, vector)
        if self.up == self.to_up:
            return x, y, z
        return (x, -z, y) if self.up == "y" else (x, z, -y)

    @property
    def stand(self) -> Vec:
        """The turn alone, as the angles of a turn in the order ``xyz``."""
        return 0.0 if self.up == self.to_up else 90.0 if self.up == "y" else -90.0, 0.0, 0.0

    # ------------------------------------------------------------------ told by it
    def point(self, place: Sequence[float]) -> Vec:
        """A place, or a move."""
        return self.way([float(v) * self.scale for v in place])

    def axis(self, letter: str) -> Tuple[str, float]:
        """``(axis, sign)``: the axis the scene's axis *letter* lands on, and which way along it."""
        lands = self.way([float(a == letter.lower()) for a in "xyz"])
        at = max(range(3), key=lambda i: abs(lands[i]))
        return "xyz"[at], 1.0 if lands[at] > 0.0 else -1.0

    def order(self, order: str) -> str:
        """The rotate *order* of a root, about the axes its own land on."""
        return "".join(self.axis(letter)[0] for letter in order)

    @property
    def turn(self) -> Tuple[Vec, Vec, Vec]:
        """The turn as a 3 x 3."""
        columns = [self.way(axis) for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))]
        return tuple(tuple(v + 0.0 for v in row) for row in zip(*columns))  # no zero below zero

    @property
    def matrix(self) -> Tuple[Tuple[float, ...], ...]:
        """The turn and the size as a 4 x 4: a place of the scene's times this is the other's."""
        return tuple((*(v * self.scale + 0.0 for v in row), 0.0) for row in self.turn) + ((0.0, 0.0, 0.0, 1.0),)
