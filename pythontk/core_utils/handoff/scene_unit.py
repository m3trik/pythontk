# !/usr/bin/python
# coding=utf-8
"""The unit a scene is worked in, the size of its image and how its colors are managed, from one app's
scene to another's (:class:`SceneUnit`, :class:`SceneImage`, :class:`SceneColors`)."""

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Mapping, Optional, Tuple

__all__ = ["SceneUnit", "SceneImage", "SceneColors"]


@dataclass(frozen=True)
class SceneUnit:
    """The units an app shows the lengths of a scene in, or its angles: how its numbers read,
    never what they are. Each app states its own; what a scene says of its unit
    (``EnvUtils.scene_settings``) is the other's to take by the same rule.

    The unit an app starts a scene in was chosen by nobody, so a scene says nothing of it, and
    one told nothing has its own app's: where one app starts in meters and the other in
    centimeters, which its tools count on, each arrives as the other. A unit the receiving
    scene could not say back rides it by name (:meth:`rides`, under :attr:`KEPT`).

    Parameters:
        default: The one a new scene of the app has.
        has: Each it has, by the short name the apps share (``ptk.MathUtils.LENGTH_UNIT_FACTORS``);
            None for any.

    Example:
        >>> unit = SceneUnit("cm", frozenset(("cm", "m", "in")))
        >>> unit.given("in"), unit.says("in"), unit.says("cm")
        ('in', 'in', None)
        >>> unit.rides("cm"), unit.says("cm", "cm"), unit.says("in", "cm")
        ('cm', 'cm', 'in')
    """

    default: str
    has: Optional[FrozenSet[str]] = None

    #: What a scene keeps the name of a length unit it could not say back under.
    KEPT = "linearUnit"
    #: And the frames a second an app has no unit for, played at the nearest it has.
    KEPT_RATE = "frameRate"

    def given(self, said: Optional[str]) -> str:
        """The unit a scene here has where *said* is what was said of its."""
        return said if said and (self.has is None or said in self.has) else self.default

    def says(self, own: str, kept: Optional[str] = None) -> Optional[str]:
        """What a scene here in *own* says of its unit; None for one nobody chose. *kept* is
        the name that rides it, void once a person picked another unit."""
        if kept and self.given(kept) == own:
            return kept
        return None if own == self.default else own

    def rides(self, said: Optional[str]) -> Optional[str]:
        """*said*, where a scene here given it would say another; else None."""
        return said if said and self.says(self.given(said)) != said else None


class SceneImage(SceneUnit):
    """The size of the image a scene is rendered at, which frames each of its cameras: how wide,
    how high, and how wide a pixel of it is to its height. It crosses as a unit does, in one
    word (:meth:`word`): the size an app starts a scene with was chosen by nobody.

    Example:
        >>> image = SceneImage("960x540")
        >>> image.says("1080x1920"), image.says("960x540"), image.rides("960x540")
        ('1080x1920', None, '960x540')
        >>> SceneImage.word(720, 576, 16 / 15), SceneImage.sizes("1080x1920")
        ('720x576x1.06667', (1080, 1920, 1.0))
    """

    KEPT = "imageSize"

    @staticmethod
    def word(wide: float, high: float, pixel: float = 1.0) -> str:
        """An image's size in one word; its pixel is said where it is not square."""
        held = f"{pixel:.6g}"
        return f"{round(wide)}x{round(high)}" + (f"x{held}" if held != "1" else "")

    @staticmethod
    def sizes(word: str) -> Tuple[int, int, float]:
        """What :meth:`word` says."""
        wide, high, *pixel = word.split("x")
        return int(wide), int(high), float(pixel[0]) if pixel else 1.0


@dataclass(frozen=True)
class SceneColors:
    """How an app manages the colors of a scene, by its own names for it: whether it does, the space
    they are in, the view they are seen through. A number of a color says nothing without them, so
    they cross with the scene; and as another app manages colors its own way, one it has no place for
    rides that scene whole, under :attr:`KEPT`. What a new scene of the app holds was chosen by nobody:
    a scene says only what it holds otherwise.

    Parameters:
        default: What a new scene of the app holds, each setting by its name.

    Example:
        >>> colors = SceneColors({"managed": True, "view": "Film"})
        >>> colors.says({"managed": False, "view": "Film"}), colors.says({"managed": True, "view": "Film"})
        ({'managed': False}, None)
        >>> colors.given({"managed": False})
        {'managed': False, 'view': 'Film'}
    """

    default: Mapping[str, Any]

    #: What a scene of another app keeps it all under.
    KEPT = "colorManagement"

    def given(self, said: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        """What a scene here holds where *said* is what was said of its."""
        return {**self.default, **(said or {})}

    def says(self, own: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """What a scene here that holds *own* says; None for one that holds what a new one does."""
        return {name: own[name] for name, value in self.default.items() if name in own and own[name] != value} or None


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
