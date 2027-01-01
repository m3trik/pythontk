# !/usr/bin/python
# coding=utf-8
"""What a screen shows of scene light through the ACES 1.0 SDR view, and back (:class:`AcesView`).

Standard library only.
"""

import math
from typing import List, Sequence, Tuple

from pythontk.core_utils.color import Color

Vector = Sequence[float]
Matrix = Sequence[Vector]


class AcesView:
    """The ACES 1.0 output transform for an SDR video screen in a dim room (100 nits, Rec.709), the view
    most applications with an ACES configuration start with: a scene color as the numbers a screen is
    sent, and the scene color that shows as such numbers.

    It is the reference transform (RRT) and the screen's own (ODT) of the Academy's CTL, by their published
    constants, as OpenColorIO's *ACES-OUTPUT - SDR-VIDEO_1.0* has them: within 0.02 of 255 of it, everywhere.
    ``ImgUtils.tonemap``'s ``aces_filmic`` is a fit of the same, for whole images.

    Example:
        >>> [round(v * 255) for v in AcesView.shown((0.5, 0.5, 0.5))]
        [165, 165, 165]
        >>> [round(v, 3) for v in AcesView.scene((0.5, 0.5, 0.5))]
        [0.303, 0.303, 0.303]
    """

    #: ACEScg's primaries (AP1) from ACES2065-1's (AP0), and to CIE XYZ (D60); XYZ (D65) to Rec.709's.
    _AP0_TO_AP1 = (
        (1.4514393161, -0.2365107469, -0.2149285693),
        (-0.0765537734, 1.1762296998, -0.0996759264),
        (0.0083161484, -0.0060324498, 0.9977163014),
    )
    _AP1_TO_XYZ = (
        (0.6624541811, 0.1340042065, 0.1561876870),
        (0.2722287168, 0.6740817658, 0.0536895174),
        (-0.0055746495, 0.0040607335, 1.0103391003),
    )
    _D60_TO_D65 = (
        (0.9872240087, -0.0061132286, 0.0159532883),
        (-0.0075983718, 1.0018614847, 0.0053300358),
        (0.0030725771, -0.0050959615, 1.0816806031),
    )
    _XYZ_TO_REC709 = (
        (3.2409699419, -1.5373831776, -0.4986107603),
        (-0.9692436363, 1.8759675015, 0.0415550574),
        (0.0556300797, -0.2039769589, 1.0569715142),
    )
    #: How much of a color's saturation the reference transform keeps, and the screen's; and the power of
    #: its luminance that stands for a dim room.
    _KEEPS, _SCREEN_KEEPS, _DIM = 0.96, 0.93, 0.9811
    #: The glow of dark saturated colors, how much and up to where; and the reds it takes back: how much of
    #: them it leaves, about which level, how wide a hue.
    _GLOW, _GLOWS_TO = 0.05, 0.08
    _RED, _RED_PIVOT, _RED_WIDTH = 0.82, 0.03, 135.0
    #: The screen's black and white, in nits.
    _BLACK, _WHITE = 0.02, 48.0

    # ------------------------------------------------------------------ there
    @classmethod
    def shown(cls, color: Vector) -> List[float]:
        """The sRGB numbers, 0 to 1, a screen shows the *color* of a scene in ACEScg as."""
        aces = [max(v, 0.0) for v in cls._sweetened(cls._mul(cls._inverse(cls._AP0_TO_AP1), color))]
        light = [max(v, 0.0) for v in cls._mul(cls._AP0_TO_AP1, aces)]
        light = [cls._along(cls._SCREEN, cls._along(cls._FILM, v)) for v in cls._toned(light, cls._KEEPS)]
        light = cls._dimmed([(v - cls._BLACK) / (cls._WHITE - cls._BLACK) for v in light], cls._DIM)
        light = cls._mul(cls._screen(), cls._toned(light, cls._SCREEN_KEEPS))
        return list(Color.srgb_from_linear([min(v, 1.0) for v in light]))

    # ------------------------------------------------------------------ back
    @classmethod
    def scene(cls, shown: Vector) -> List[float]:
        """The color of a scene, in ACEScg, that a screen shows as the sRGB numbers *shown*
        (:meth:`shown`). It shows a few of the brightest greens and yellows as none: of those, the one a
        shade darker that it does (pure yellow as 244, 244, 0)."""
        shown = [min(max(float(v), 0.0), 1.0) for v in shown]

        def shows(part: float) -> bool:
            return all(abs(a - part * b) < 1e-6 for a, b in zip(cls.shown(cls._scene([part * v for v in shown])), shown))

        if shows(1.0):
            return cls._scene(shown)
        least, most = 0.9, 1.0
        for _half in range(20):
            part = (least + most) / 2.0
            least, most = (part, most) if shows(part) else (least, part)
        return cls._scene([least * v for v in shown])

    @classmethod
    def _scene(cls, shown: Vector) -> List[float]:
        """:meth:`scene` of the numbers it shows some color as."""
        light = cls._mul(cls._inverse(cls._screen()), Color.linear_from_srgb(shown))
        light = cls._dimmed(cls._toned(light, 1.0 / cls._SCREEN_KEEPS), 1.0 / cls._DIM)
        light = [cls._back(cls._FILM, cls._back(cls._SCREEN, v * (cls._WHITE - cls._BLACK) + cls._BLACK)) for v in light]
        light = [max(v, 0.0) for v in cls._toned(light, 1.0 / cls._KEEPS)]
        wanted = cls._mul(cls._inverse(cls._AP0_TO_AP1), light)
        aces = list(wanted)
        for _again in range(60):  # what it is sweetened by moves little with it
            aces = [a * w / s if s > 0.0 else w for a, w, s in zip(aces, wanted, cls._sweetened(aces))]
        return [max(v, 0.0) for v in cls._mul(cls._AP0_TO_AP1, aces)]

    # ------------------------------------------------------------------ its parts
    @classmethod
    def _sweetened(cls, aces: Vector) -> List[float]:
        """*aces* (AP0) with the glow, and its reds taken back."""
        r, g, b = aces
        most, least = max(aces), min(aces)
        saturation = (max(most, 1e-10) - max(least, 1e-10)) / max(most, 1e-2)
        chroma = math.sqrt(max(b * (b - g) + g * (g - r) + r * (r - b), 0.0))
        level = (r + g + b + 1.75 * chroma) / 3.0
        at = (saturation - 0.4) / 0.2
        gain = cls._GLOW * (1.0 + math.copysign(1.0 - max(1.0 - abs(at / 2.0), 0.0) ** 2, at)) / 2.0
        glow = gain if level <= 2.0 / 3.0 * cls._GLOWS_TO else 0.0 if level >= 2.0 * cls._GLOWS_TO else gain * (cls._GLOWS_TO / level - 0.5)
        r, g, b = (v * (1.0 + glow) for v in aces)
        most, least = max(r, g, b), min(r, g, b)
        saturation = (max(most, 1e-10) - max(least, 1e-10)) / max(most, 1e-2)
        hue = 0.0 if r == g == b else math.degrees(math.atan2(math.sqrt(3.0) * (g - b), 2.0 * r - g - b))
        at = abs(hue) / (cls._RED_WIDTH / 4.0)  # a cubic B-spline over the reds
        weight = (3.0 * at**3 - 6.0 * at**2 + 4.0) / 4.0 if at < 1.0 else (2.0 - at) ** 3 / 4.0 if at < 2.0 else 0.0
        return [r + weight * saturation * (cls._RED_PIVOT - r) * (1.0 - cls._RED), g, b]

    @classmethod
    def _toned(cls, light: Vector, keeps: float) -> List[float]:
        """*light* (AP1) with *keeps* of its saturation."""
        level = sum(a * b for a, b in zip(cls._AP1_TO_XYZ[1], light))
        return [level + (v - level) * keeps for v in light]

    @classmethod
    def _dimmed(cls, light: Vector, power: float) -> List[float]:
        """*light* (AP1), its luminance raised to *power*."""
        level = sum(a * b for a, b in zip(cls._AP1_TO_XYZ[1], light))
        return [v * level ** (power - 1.0) for v in light] if level > 1e-10 else list(light)

    @classmethod
    def _screen(cls) -> Matrix:
        """AP1's light as Rec.709's, white kept white."""
        return [cls._mul(tuple(zip(*cls._AP1_TO_XYZ)), row) for row in (cls._mul(tuple(zip(*cls._D60_TO_D65)), row) for row in cls._XYZ_TO_REC709)]

    @staticmethod
    def _mul(matrix: Matrix, vector: Vector) -> List[float]:
        return [sum(a * b for a, b in zip(row, vector)) for row in matrix]

    @staticmethod
    def _inverse(m: Matrix) -> Matrix:
        cross = [[m[(j + 1) % 3][(i + 1) % 3] * m[(j + 2) % 3][(i + 2) % 3] - m[(j + 1) % 3][(i + 2) % 3] * m[(j + 2) % 3][(i + 1) % 3] for j in range(3)] for i in range(3)]
        by = sum(m[0][i] * cross[i][0] for i in range(3))
        return [[v / by for v in row] for row in cross]

    # Each tone curve: a quadratic B-spline of the logarithms, through a dark half and a bright one, straight
    # past its ends: ((the light at its least, its middle, its most), (what those become), (how steep it goes
    # on below, above), the dark half's points, the bright half's).
    _FILM = (
        (0.18 * 2.0**-15, 0.18, 0.18 * 2.0**18), (0.0001, 4.8, 10000.0), (0.0, 0.0),
        (-4.0, -4.0, -3.1573765773, -0.4852499958, 1.8477324706, 1.8477324706),
        (-0.7185482425, 2.0810307172, 3.6681241237, 4.0, 4.0, 4.0),
    )  # fmt: skip
    _SCREEN = (
        (0.0028798, 4.8, 1005.719), (0.02, 4.8, 48.0), (0.0, 0.04),
        (-1.6989700043, -1.6989700043, -1.4779, -1.2291, -0.8648, -0.448, 0.00518, 0.4511080334, 0.9113744414, 0.9113744414),
        (0.5154386965, 0.8470437783, 1.1358, 1.3802, 1.5197, 1.5985, 1.6467, 1.6746091357, 1.687873339, 1.687873339),
    )  # fmt: skip

    @classmethod
    def _halves(cls, curve: Tuple) -> List[Tuple[float, float, Vector]]:
        """``[(the logarithm it starts at, how far one piece goes, its points)]`` of the halves of *curve*."""
        least, middle, most = (math.log10(v) for v in curve[0])
        return [(start, (end - start) / (len(points) - 3), points) for start, end, points in ((least, middle, curve[3]), (middle, most, curve[4]))]

    @classmethod
    def _along(cls, curve: Tuple, light: float) -> float:
        """What the tone *curve* makes of *light*."""
        (least, _middle, most), (black, _gray, white), (under, over) = curve[:3]
        if light <= least:
            return black if light <= 0.0 else 10.0 ** (under * (math.log10(light) - math.log10(least)) + math.log10(black))
        if light >= most:
            return 10.0 ** (over * (math.log10(light) - math.log10(most)) + math.log10(white))
        at = math.log10(light)
        dark, bright = cls._halves(curve)
        start, piece, points = dark if at < bright[0] else bright
        where = (at - start) / piece
        nth = min(int(where), len(points) - 4)
        t, (a, b, c) = where - nth, points[nth : nth + 3]
        return 10.0 ** ((0.5 * a - b + 0.5 * c) * t * t + (b - a) * t + 0.5 * (a + b))

    @classmethod
    def _back(cls, curve: Tuple, made: float) -> float:
        """The light the tone *curve* makes *made* of (:meth:`_along`); the end of it for one it makes of none."""
        (least, _middle, most), (black, _gray, white), (_under, over) = curve[:3]
        if made <= black:
            return least if made > 0.0 and made == black else 0.0
        if made >= white:
            return 10.0 ** ((math.log10(made) - math.log10(white)) / over + math.log10(most)) if over else most
        wanted = math.log10(made)
        for start, piece, points in cls._halves(curve):
            for nth in range(len(points) - 3):
                a, b, c = points[nth : nth + 3]
                if wanted <= 0.5 * (b + c) or points is curve[4] and nth == len(points) - 4:
                    square, line, rest = 0.5 * a - b + 0.5 * c, b - a, 0.5 * (a + b) - wanted
                    root = math.sqrt(max(line * line - 4.0 * square * rest, 0.0))
                    t = -2.0 * rest / (line + root) if line + root else 0.0
                    return 10.0 ** (start + (nth + min(max(t, 0.0), 1.0)) * piece)
        return most


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
