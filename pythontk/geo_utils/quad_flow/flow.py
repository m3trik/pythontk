# !/usr/bin/python
# coding=utf-8
"""``QuadFlow``: the edge lines of a mesh run straight, by the rule each part of it calls for."""

from typing import Iterable, List, NamedTuple

import numpy as np

from pythontk.geo_utils.quad_flow.mesh import QuadMesh, QuadTube
from pythontk.geo_utils.quad_flow.sheets import SheetRule
from pythontk.geo_utils.quad_flow.tubes import TubeRule


class StraightenResult(NamedTuple):
    """What :meth:`QuadFlow.straighten` did."""

    #: Every vertex's position, ``(n, 3)``.
    points: np.ndarray
    #: The vertices that moved.
    moved: List[int]
    tubes: int
    panels: int
    #: The faces asked for with no edge line to follow, left as they were.
    left: List[int]
    #: The most twist a tube held, in degrees.
    twist: float
    #: The vertices where two edge lines cross, taken one by one.
    crossings: int = 0

    @staticmethod
    def check_read(results: Iterable["StraightenResult"]) -> None:
        """Raise ``ValueError``, saying so, where no edge line was found in any of *results*."""
        results = list(results)
        if results and not any(r.tubes or r.panels or r.crossings for r in results):
            raise ValueError(
                "Nothing to straighten: no edge line runs on from quad to quad here, and only "
                "such a line can be run straight."
            )


class QuadFlow(QuadMesh):
    """The tubes, panels and crossings of a mesh, and their edges run straight.

    Parameters:
        points: Vertex positions, ``(n, 3)``.
        faces: Each face's vertex ids, in order.
        region: The faces to work on (default: every one). Their border with other faces stays.
        vertices: The vertices free to move, in place of *region*: what they touch is read, and
            every other vertex stays.

    Example:
        >>> result = QuadFlow(points, faces).straighten()
        >>> result.twist, len(result.moved)
    """

    #: Which end of a tube turns to let its twist out (:meth:`straighten`'s *turn*).
    TURNS = ("auto", "other", "both", "neither")

    def straighten(
        self, turn: str = "auto", circularize: float = 0.0, spacing: float = 0.0
    ) -> StraightenResult:
        """Run the edges of every tube and panel, and the lines through every crossing, straight.

        Parameters:
            turn: Which end of a tube turns about its own axis to let the twist out. ``"auto"``:
                the one fewer loops are in line with (of two as good, the end with the mesh's
                first vertex stays). ``"other"``: the opposite end. ``"both"``:
                each by half, to meet in the middle. ``"neither"``: both stay, and the twist is
                spread evenly along the tube. An end joined to other faces always stays.
            circularize: Make a true circle of each tube loop whose vertices are all within this
                share of its radius of one (0.1: a tenth). 0 leaves every loop its shape.
            spacing: How far to slide each tube's loops along its path to an even spacing, closer
                together where it bends (1: all the way). A loop that shapes the tube (an end, a
                step, a miter, one supporting any of them) stays. 0 leaves every loop its place.

        Returns:
            StraightenResult: The new positions, and what was read.

        Raises:
            ValueError: *turn* is none of :attr:`TURNS`.
        """
        if turn not in self.TURNS:
            raise ValueError(
                f"turn must be one of {', '.join(self.TURNS)}, not {turn!r}."
            )
        out = self.points.copy()
        twist = 0.0
        tube_rule, sheet_rule = TubeRule(self), SheetRule(self)
        tubes, panels = self._shapes()
        stood: List[QuadTube] = []
        for tube in tubes:
            held = tube_rule.run(out, tube, turn, circularize or 0.0, spacing or 0.0)
            if held is not None:
                stood.append(tube)
                twist = max(twist, held)
        taken = set().union(*(tube.faces for tube in stood)) if stood else set()
        if len(stood) < len(tubes):  # what turned out to be no tube may be panels
            panels = self._find_panels(self._quads - taken)
        crossings = sheet_rule.run_crossings(out, stood)
        for panel in panels:
            sheet_rule.run_panel(out, panel)
        shift = np.linalg.norm(out - self.points, axis=1)
        size = float(np.ptp(self.points, axis=0).max()) if len(self.points) else 0.0
        still = shift <= 1e-7 * size
        out[still] = self.points[still]
        known = taken.union(*(panel.faces for panel in panels))
        known.update(cell for v in crossings for cell in self._at_vertex[v])
        return StraightenResult(
            points=out,
            moved=np.flatnonzero(~still).tolist(),
            tubes=len(stood),
            panels=len(panels),
            left=sorted(self._given(self._asked - known)),
            twist=twist,
            crossings=len(crossings),
        )
