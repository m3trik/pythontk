# !/usr/bin/python
# coding=utf-8
"""Edge flow: read a mesh's tubes, panels and crossings, and run their edges straight.

:class:`~pythontk.geo_utils.quad_flow.flow.QuadFlow` works on plain arrays (vertex positions and face vertex lists), so a host reads
its mesh into those and writes the returned positions back. No vertex, edge or face is added,
removed or reordered: UVs, materials and hard edges stay on the components they are on.

What each part of a mesh is, is read from its connections alone, and each kind has its own rule:

- A **tube** is a run of closed edge loops joined one to one (a pipe, a hose, a sleeve, a limb).
  Each loop moves as a whole, about its own center: turned square to the path the loop centers
  draw, then spun until no twist is left between it and the next. The path, so the bend, stays.
  A loop tilted off the path is what pinches a tube, so squaring it gives the tube its width back.
  A loop cut on a slant (or in a wave) through a wall that already runs straight pinches nothing,
  and turning it would bulge the tube: its vertices slide along the wall instead. A limb, whose
  loops do not lie flat, has no shape but its surface: its vertices end on that, and it stays as
  it was where its lines would run worse. A vertex pushed round a flat loop goes back to its line.
- A **panel** is a grid of open rows and columns. Its outline stays, and each vertex inside slides
  along its own row and column, on the surface, until both run straight between their ends.
- A **crossing** is any vertex four edges meet at, wherever it is: the two lines through it run
  straight as far as they turn one way and then back. So a pole, or a triangle, holds only itself.

A tube's loops can also be spaced evenly along that path, closer together where it bends. Two
triangles that one quad was cut into are read as that quad; where quads lean far enough for their
cuts to stand straighter than their edges, the cuts are what runs straight.

What is in order stays: an end cut on a slant (with the loops that support the cut), a miter, a
loop that lies flat, a panel whose lines keep within what its outline does, a line that curves one
way, and all that stands on a hard fold. The twist is taken out, and a panel run straight, only
where that makes the edges shorter in all. Loops that would cross on the inside of a tight bend
share the bend between them, and no step turns a face over.

What it cannot tell: a bend of two or three loops that all lean the same way may be meant, so they
stay; and a mesh made of triangles (a scan, a reduction) has no lines to follow, so its faces are
named in the result.

Neither host has this: their edge-flow, relax and spacing tools take the loops they are handed and
follow the curve those already draw, which on a twisted tube is the twist.

Beside :class:`~pythontk.geo_utils.uv.cylinder_seams.CylinderSeams`, which reads rings by the
angles they stand at to place UV seams: here a loop is a loop by its connections alone, since the
angles are what is wrong.

The root registers the public names (``from pythontk import QuadFlow``); importing this package
loads none of its modules, each of which imports only those above it:

- :mod:`~pythontk.geo_utils.quad_flow.loops`: loops of vertices as shapes, and rotations.
- :mod:`~pythontk.geo_utils.quad_flow.mesh`: what a mesh is made of (tubes, panels, crossings).
- :mod:`~pythontk.geo_utils.quad_flow.tubes`: the rule for a tube.
- :mod:`~pythontk.geo_utils.quad_flow.sheets`: the rules for a panel and for a crossing.
- :mod:`~pythontk.geo_utils.quad_flow.flow`: ``QuadFlow``, which runs them.
- :mod:`~pythontk.geo_utils.quad_flow.thin`: ``QuadThin``, a mesh's tubes with fewer loops and sides
  (this one does take edges out: which, it names, and a host dissolves them).
"""
