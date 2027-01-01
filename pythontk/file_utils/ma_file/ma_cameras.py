# !/usr/bin/python
# coding=utf-8
"""What a Maya camera's numbers are, and in USD's words (:class:`MaCameras`)."""

from typing import Dict, Tuple

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_scene import MaTextScene, Node
from pythontk.file_utils.ma_file.ma_text import MaNodeTypes


class MaCameras:
    """Each number of a Maya camera's own, by the word ``UsdGeomCamera`` has for it: what a rig
    graph calls it (``RigNode.STATED``), so that whatever drives it drives the other app's.

    Example:
        >>> MaCameras.stated(scene, scene.named("camShape")[0])["horizontalFilmAperture"]
        ('horizontalAperture', 25.4)
    """

    #: Of an inch, which Maya tells a film in.
    MILLIMETERS = 25.4
    #: What a lens is worked out by.
    LENS: Tuple[str, ...] = (
        "horizontalFilmAperture", "verticalFilmAperture", "horizontalFilmOffset", "verticalFilmOffset",
        "focalLength", "nearClipPlane", "farClipPlane", "focusDistance", "depthOfField", "fStop",
        "orthographic", "orthographicWidth", "filmFit",
    )
    #: ``{an attribute: (its word, what its number is times there)}``.
    WORDS: Dict[str, Tuple[str, float]] = {"focalLength": ("focalLength", 1.0), "fStop": ("fStop", 1.0)}
    APERTURES: Dict[str, Tuple[str, float]] = {
        "horizontalFilmAperture": ("horizontalAperture", MILLIMETERS),
        "verticalFilmAperture": ("verticalAperture", MILLIMETERS),
    }
    #: And of each length, told in centimeters.
    METERS = 0.01
    LENGTHS: Dict[str, str] = {
        "focusDistance": "focusDistance",
        "nearClipPlane": "clippingRange.x",
        "farClipPlane": "clippingRange.y",
    }

    @classmethod
    def lens(cls, values: MaEval, shape: Node) -> Dict[str, float]:
        """What the lens of the camera *shape* is now, by the attributes that hold it
        (:attr:`LENS`): each as Maya makes it where the file is silent."""
        rows = MaNodeTypes.get().rows("camera")
        return {name: float(values.number(shape, name, rows[name][4])) for name in cls.LENS}

    @classmethod
    def stated(cls, scene: MaTextScene, shape: Node) -> Dict[str, Tuple[str, float]]:
        """``{an attribute of the camera *shape*: (its word, what its number is times there)}``
        of each that is that word's alone: an aperture is not where the film is moved, a
        part of the aperture in another app; the width of an orthographic view is one's only."""
        held = {**cls.WORDS, **{attr: (word, cls.METERS) for attr, word in cls.LENGTHS.items()}}
        if not any(scene.get(shape, f"{side}FilmOffset") for side in ("horizontal", "vertical")):
            held.update(cls.APERTURES)
        if scene.get(shape, "orthographic"):
            held["orthographicWidth"] = "orthographicWidth", cls.METERS
        return held
