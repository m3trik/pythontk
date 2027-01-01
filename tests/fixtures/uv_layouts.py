# !/usr/bin/python
# coding=utf-8
"""UV layouts whose verdict as a lightmap of 1024 pixels is known, as meshes any host can make.

``cases()`` yields :class:`Layout` rows, for ``test_uv_check.py`` here and for the test of the same
name beside each host's own rule, so all hold the same answers.
"""

from typing import NamedTuple

import numpy as np

#: A pixel of the map, in UV units.
TEXEL = 1 / 1024
#: Where the two islands most of these are made of lie: (left, bottom, right, top).
LEFT, RIGHT = (0.05, 0.05, 0.45, 0.95), (0.55, 0.05, 0.95, 0.95)


class Layout(NamedTuple):
    name: str
    #: What a check must say of it: ``""`` where it bakes, else the code of its one fault.
    fault: str
    #: Vertices ``(n, 3)``, quads ``(m, 4)`` of them, the UV of each corner ``(m, 4, 2)``
    #: (``nan`` where the face has none).
    points: np.ndarray
    faces: np.ndarray
    uvs: np.ndarray


def sheet(across, box, flip=False):
    """A flat sheet of quads laid over *box* of the map: ``(points, faces, uvs a vertex)``."""
    x, y = np.meshgrid(*[np.linspace(0, 1, across + 1)] * 2)
    flat = np.stack([x, y], axis=-1).reshape(-1, 2)
    first = (np.arange(across)[:, None] * (across + 1) + np.arange(across)).reshape(-1)
    faces = np.stack([first, first + 1, first + across + 2, first + across + 1], axis=1)
    uvs = flat * [box[2] - box[0], box[3] - box[1]] + box[:2]
    return flat, faces[:, ::-1] if flip else faces, uvs


def joined(*sheets):
    """Sheets side by side in one mesh: ``(points, faces, uvs a corner)``."""
    points, faces, uvs, count = [], [], [], 0
    for place, (flat, rows, laid) in enumerate(sheets):
        points.append(np.c_[flat * 4 + [6 * place, 0], np.zeros(len(flat))])
        faces.append(rows + count)
        uvs.append(laid[rows])
        count += len(flat)
    return np.concatenate(points), np.concatenate(faces), np.concatenate(uvs)


def triangles(layout):
    """*layout* as ``UvCheck`` takes one: ``(uvs, points, of_face)``, in the single precision an
    application holds UVs in."""
    cut = np.array([(0, 1, 2), (0, 2, 3)])
    uvs = layout.uvs.astype(np.float32).astype(float)[:, cut].reshape(-1, 3, 2)
    points = layout.points[layout.faces][:, cut].reshape(-1, 3, 3)
    return uvs, points, np.repeat(np.arange(len(layout.faces)), 2)


def cases():
    left, right = sheet(8, LEFT), sheet(8, RIGHT)

    def beside(over):
        """The left island and one that starts *over* texels inside it."""
        return joined(left, sheet(8, (0.45 - over * TEXEL, 0.05, 0.9, 0.95)))

    def on_a_point(part, spot):
        return part[0], part[1], part[2] * 0 + spot

    yield Layout("two islands apart", "", *joined(left, right))
    yield Layout("two islands that touch, cut unlike each other", "", *joined(left, sheet(5, (0.45, 0.05, 0.9, 0.95))))
    yield Layout("over by a hundredth of a texel", "", *beside(0.01))
    yield Layout("over by half a texel", "", *beside(0.5))
    yield Layout("over by three texels", "uvs.overlap", *beside(3))
    yield Layout("one island on another", "uvs.overlap", *joined(left, left))
    yield Layout("a mirrored half on the other", "uvs.overlap", *joined(left, sheet(8, LEFT, flip=True)))
    small = sheet(4, (0.2, 0.2, 0.2 + 20 * TEXEL, 0.2 + 20 * TEXEL))
    yield Layout("a part 20 texels wide on a large one", "uvs.overlap", *joined(left, right, small))
    corners = np.array([(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)], dtype=float)
    folded = np.array([(0.1, 0.1), (0.5, 0.1), (0.2, 0.1), (0.1, 0.5), (0.5, 0.5), (0.2, 0.5)])
    yield Layout(
        "a face folded over its neighbor",
        "uvs.overlap",
        *joined((corners, np.array([(0, 1, 4, 3), (1, 2, 5, 4)]), folded)),
    )
    points, faces, uvs = joined(left)
    both = np.r_[points, points], np.r_[faces, faces[:, ::-1] + len(points)], np.r_[uvs, uvs[:, ::-1]]
    yield Layout("the front and the back of a sheet in one place", "uvs.overlap", *both)
    yield Layout("every corner on one point", "uvs.collapsed", *joined(on_a_point(left, 0.25)))
    yield Layout("one island of two on one point", "uvs.collapsed", *joined(left, on_a_point(right, 0.7)))
    yield Layout("small, and wholly outside the square", "uvs.outside", *joined(sheet(4, (3, 3, 3.03, 3.03))))
    yield Layout("out of the square by a texel", "uvs.outside", *joined(sheet(8, (0, 0, 1 + 0.95 * TEXEL, 1))))
    yield Layout("out of the square by a rounding", "", *joined(sheet(8, (0, 0, 1 + 5e-7, 1))))
    points, faces, uvs = joined(left, right)
    uvs[3] = np.nan
    yield Layout("a face with no UVs", "uvs.unmapped", points, faces, uvs)
    hair = sheet(1, (0.5, 0.1, 0.5 + 6e-7, 0.5))
    hair = hair[0] * [1.5e-6, 1], hair[1], hair[2]
    yield Layout("a face as thin as a hair, on the surface too", "", *joined(left, hair))
