# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.geo_utils.uv._combine_map (CombineMap -- what each spot of a combine's
pictures was painted from, read forward and backward).

The law, measured on real pictures: **no face shows anything else after a restore**. Each
case edits a combined mesh as a person or a modeling tool would, reads it back, and samples
what every face shows before and after.
"""

import json
import os
import tempfile
import unittest

import numpy as np
import pythontk as ptk
from PIL import Image

from pythontk.geo_utils.uv._combine_map import CombineMap

SIZE = 256
SETTINGS = {"map_size": SIZE, "padding": 4}
#: Where a face is looked at: its middle, near its corners and its edges.
SPOTS = np.array([[1, 1, 1], [8, 1, 1], [1, 8, 1], [1, 1, 8], [9, 9, 2], [2, 9, 9], [9, 2, 9]], float)
SPOTS /= SPOTS.sum(axis=1, keepdims=True)


def _wave(k, x, phase=0.0):
    return 0.5 + 0.45 * np.cos(2 * np.pi * (k * x + phase))


def _paint(folder):
    """Three smooth pictures that repeat, no two alike anywhere; ``{material: path}``."""
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    u, v = (u + 0.5) / SIZE, 1 - (v + 0.5) / SIZE
    pictures = {
        "A": (_wave(1, u), _wave(1, u, 0.25), _wave(1, v)),
        "B": (_wave(1, v, 0.1), _wave(2, u), 0 * u + 0.1),
        "C": (0 * u + 0.95, _wave(1, v, 0.4), _wave(1, u, 0.6)),
    }
    paths = {}
    for name, channels in pictures.items():
        paths[name] = os.path.join(folder, f"{name}_BaseColor.png").replace("\\", "/")
        Image.fromarray((np.stack(channels, 2) * 255).astype(np.uint8)).save(paths[name])
    return paths


def _look(picture, uv):
    """The colors a repeating *picture* shows at *uv*, bilinear."""
    h, w = picture.shape[:2]
    x, y = (uv[:, 0] % 1) * w - 0.5, (1 - uv[:, 1] % 1) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]

    def at(i, j):
        return picture[j % h, i % w]

    top = at(x0, y0) * (1 - fx) + at(x0 + 1, y0) * fx
    return top * (1 - fy) + (at(x0, y0 + 1) * (1 - fx) + at(x0 + 1, y0 + 1) * fx) * fy


def _grid(place, faces=(3, 2), worn="A", turn=0.0, size=0.3):
    """A mesh of one island, a grid of quads whose UVs start at *place*, turned; *worn* a
    material, or one a face."""
    wide, high = faces
    x, y = np.meshgrid(np.arange(wide + 1), np.arange(high + 1))
    at = np.column_stack([x.ravel(), y.ravel()]) * size / max(faces)
    cos, sin = np.cos(turn), np.sin(turn)
    uvs = (at @ np.array([[cos, sin], [-sin, cos]]) + place).astype(np.float32)
    first = (np.arange(high)[:, None] * (wide + 1) + np.arange(wide)).ravel()
    quads = np.stack([first, first + 1, first + wide + 2, first + wide + 1], axis=1)
    worn = [worn] * len(quads) if isinstance(worn, (str, type(None))) else list(worn)
    return _read(uvs, list(quads), worn)


def _read(uvs, polygons, worn, transform="mesh"):
    """A host's read of *polygons* over the points *uvs*, each wearing one of *worn*."""
    counts = np.array([len(p) for p in polygons])
    ids = np.concatenate(polygons)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    tris = [(s, s + i, s + i + 1) for s, n in zip(starts, counts) for i in range(1, n - 1)]
    materials = [m for m in dict.fromkeys(worn) if m]
    return {
        "transforms": [transform],
        "uv_set": "map1",
        "uvs": np.asarray(uvs, dtype=np.float64),
        "uv_ids": ids,
        "shell_ids": ptk.UvCombine.islands(ids, counts, len(uvs)),
        "tri_corners": np.array(tris),
        "tri_face": np.repeat(np.arange(len(counts)), counts - 2),
        "materials": materials,
        "face_material": np.array([materials.index(m) if m else -1 for m in worn]),
        "polygons": [np.asarray(p) for p in polygons],
    }


def _join(*reads):
    """One mesh of several, as a host joins them."""
    uvs, polygons, worn = [], [], []
    for read in reads:
        start = sum(map(len, uvs))
        uvs.append(read["uvs"])
        polygons += [p + start for p in read["polygons"]]
        worn += [read["materials"][i] if i >= 0 else None for i in read["face_material"]]
    return _read(np.concatenate(uvs), polygons, worn)


def _worn(read, who=None):
    materials, faces = CombineMap.looks(read)[who or read["transforms"][0]]
    return [materials[i] if i >= 0 else None for i in np.asarray(faces).tolist()]


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.maps = _paint(self.folder)

    def _combine(self, *reads, own=None):
        """*reads* combined as the tool does it, the packer aside: each island, turned and
        scaled, in a cell of its own. The map, and the meshes as they are after."""
        reads = {f"mesh{i}": {**read, "own": {}} for i, read in enumerate(reads)}
        if own:
            reads["mesh0"]["own"] = own
        pieces, moves = {}, []
        side = int(np.ceil(np.sqrt(sum(r["shell_ids"].max() + 1 for r in reads.values()))))
        for key, read in reads.items():
            read["packed"] = read["uvs"].copy()
            for island in range(read["shell_ids"].max() + 1):
                at = read["shell_ids"] == island
                n = len(moves)
                cell = (np.array(divmod(n, side)) + 0.5) / side
                center = read["uvs"][at].mean(axis=0)
                radius = np.linalg.norm(read["uvs"][at] - center, axis=1).max() or 1.0
                moves.append((0.42 / side / radius, 25.0 * n, bool(n % 2), center, cell, 0.0))
                pieces[key, island] = n
                read["packed"][at] = ptk.UvPack.apply_similarity(read["uvs"][at], moves[-1])
        sources = [
            {"name": m, "maps": {"baseColor": path}, "constants": {}} for m, path in self.maps.items()
        ]
        made = CombineMap.of(reads, pieces, moves, sources, SETTINGS)
        self._run(made)
        after = []
        for read in reads.values():
            looks = {}
            for who, (materials, faces) in CombineMap.looks(read).items():
                names = [self._picture_of(made, m) for m in materials]
                looks[who] = CombineMap.worn(names, faces)
            first = looks.pop(read["transforms"][0])
            uvs = read["packed"].astype(np.float32).astype(np.float64)
            after.append({**read, "uvs": uvs, "materials": first[0], "face_material": first[1], "own": looks})
        return made, after

    @staticmethod
    def _picture_of(made, material):
        source = [spec["name"] for spec in made.sources].index(material)
        return next(p["material"] for p in made.pictures if source in p["sources"])

    def _run(self, made):
        jobs = {f"kit{k}": job for k, job in enumerate(made.jobs())}
        written = ptk.UvTransfer.transfer_materials(jobs, output_dir=self.folder, size=SIZE)
        for picture, (name, maps) in zip(made.pictures, written.items()):
            picture.update(material=name, maps=maps)
        self.painted = {name: maps["baseColor"] for name, maps in written.items()}

    def _back(self, made, read, there=lambda spec: spec["name"], **shown):
        shown = {**{p["material"]: (made, k) for k, p in enumerate(made.pictures)}, **shown}
        return CombineMap.back(read, shown, there)

    def _assert_law(self, before, after):
        """No face of *before* shows anything else in *after*."""
        files = {**self.maps, **self.painted}
        pictures = {n: np.asarray(Image.open(p).convert("RGB")).astype(float) for n, p in files.items()}
        tri, face, _island = CombineMap.triangles(before)
        for who in CombineMap.looks(before):
            was, now = _worn(before, who), _worn(after, who)
            for at, f in zip(tri, face.tolist()):
                if was[f] not in pictures:
                    self.assertEqual(now[f], was[f])
                    continue
                spots = [_look(pictures[m], SPOTS @ r["uvs"][at]) for m, r in ((was[f], before), (now[f], after))]
                self.assertLess(np.abs(spots[0] - spots[1]).max(), 24, f"face {f} of {who}: {was[f]} -> {now[f]}")

    def _assert_back(self, now, was):
        self.assertEqual(_worn(now), _worn(was))
        np.testing.assert_allclose(now["uvs"], was["uvs"], atol=1e-6)


class TestTheWayBack(_Case):
    def test_every_mesh_of_a_combine_reads_back_as_it_was(self):
        folded = _join(_grid((0.1, 0.1)), _grid((0.5, 0.5), worn="B", turn=0.7), _grid((0.2, 0.6), worn="C"))
        two = _grid((0.4, 0.1), worn=["A", "A", "B", "B", "C", "C"])
        past = _grid((0.85, -0.2), worn="B")
        made, after = self._combine(folded, two, past)
        for was, read in zip((folded, two, past), after):
            now, left = self._back(made, read)
            self.assertFalse(left)
            self._assert_back(now, was)
            self._assert_law(read, now)

    def test_a_scene_keeps_the_list_as_plain_values(self):
        was = _grid((0.1, 0.1), worn=["A", "B", "A", "B", "A", "B"])
        made, (read,) = self._combine(was)
        kept = CombineMap(json.loads(json.dumps(made.data)))
        for held, given in zip(kept.geometry, made.geometry):
            np.testing.assert_array_equal(held, given)
        now, _left = self._back(kept, read)
        self._assert_back(now, was)

    def test_the_copies_of_a_stack_are_listed_once(self):
        one = _grid((0.1, 0.1))
        made, _after = self._combine(one)
        reads = {"a": {**one, "own": {}}, "b": {**one, "own": {}}}
        move = (0.5, 0.0, False, np.zeros(2), np.full(2, 0.2), 0.0)
        stack = CombineMap.of(reads, {("a", 0): 0, ("b", 0): 0}, [move], made.sources, SETTINGS)
        self.assertEqual(len(stack.geometry[0]), len(made.geometry[0]))

    def test_what_modeling_makes_of_a_mesh_reads_back_too(self):
        was = _join(_grid((0.1, 0.1)), _grid((0.5, 0.5), worn="B", turn=0.4))
        made, (read,) = self._combine(was)
        quads = read["polygons"]
        middle = read["uvs"][quads[0]].mean(axis=0)
        inset = np.concatenate([read["uvs"], (read["uvs"][quads[0]] + middle) / 2])
        n = len(read["uvs"])
        ring = [np.array([a, b, n + (i + 1) % 4, n + i]) for i, (a, b) in enumerate(zip(quads[0], np.roll(quads[0], -1)))]
        worn = _worn(read)
        edits = {
            "deleted": _read(read["uvs"], quads[1:], worn[1:]),
            "a part": _read(read["uvs"], quads[6:], worn[6:]),
            "joined with itself": _join(read, read),
            "inset": _read(inset, [np.arange(n, n + 4), *ring, *quads[1:]], [worn[0]] * 5 + worn[1:]),
            "turned round": _read(read["uvs"], [q[::-1] for q in quads], worn),
            "decimated": _read(read["uvs"], [q[[0, 1, 2]] for q in quads], worn),
        }
        for edit, each in edits.items():
            with self.subTest(edit=edit):
                now, left = self._back(made, each)
                self.assertFalse(left)
                self.assertEqual(set(_worn(now)), set(_worn(each)) - set(self.painted) | set(_worn(now)))
                self.assertFalse(set(_worn(now)) & set(self.painted))
                self._assert_law(each, now)

    def test_an_island_a_whole_tile_off_shows_the_same_and_goes_back(self):
        was = _grid((0.1, 0.1), worn="C")
        made, (read,) = self._combine(was)
        read["uvs"] = read["uvs"] + (2, -1)
        now, left = self._back(made, read)
        self.assertFalse(left)
        self._assert_back(now, was)

    def test_a_face_in_no_material_moves_along_with_its_island(self):
        was = _grid((0.1, 0.1), worn=["A", None, "A", "A", None, "A"])
        made, (read,) = self._combine(was)
        now, left = self._back(made, read)
        self.assertFalse(left)
        self._assert_back(now, was)

    def test_faces_that_lie_on_a_line_or_a_point_go_back(self):
        flat = _grid((0.3, 0.3), worn="B")
        flat["uvs"][:, 1] = np.float32(0.4)
        point = _grid((0.6, 0.2), worn="C")
        point["uvs"][:] = np.float32((0.6, 0.2))
        whole = _grid((0.1, 0.1))
        # The dots are packed beside an island, as a palette's are.
        reads = [_join(whole, flat), _join(whole, point)]
        for was in reads:
            made, (read,) = self._combine(was)
            now, left = self._back(made, read)
            self.assertFalse(left)
            self.assertEqual(_worn(now), _worn(was))


class TestWhatIsLeft(_Case):
    def _assert_left(self, made, read, why, faces, **shown):
        now, left = self._back(made, read, **shown)
        self.assertEqual(dict(left), {why: faces})
        return now

    def test_uvs_laid_out_anew_are_left_and_said(self):
        was = _join(_grid((0.1, 0.1)), _grid((0.5, 0.5), worn="B"))
        made, (read,) = self._combine(was)
        first = read["shell_ids"] == 0
        for name, change in {
            "moved": lambda uv: uv + 0.21,
            "scaled": lambda uv: (uv - uv.mean(axis=0)) * 2.5 + uv.mean(axis=0),
            "flipped": lambda uv: uv * (1, -1) + (0, 2 * uv[:, 1].mean() + 0.2),
        }.items():
            with self.subTest(name):
                edited = {**read, "uvs": read["uvs"].copy()}
                edited["uvs"][first] = change(read["uvs"][first])
                now = self._assert_left(made, edited, CombineMap.NO_PIECE, 6)
                np.testing.assert_array_equal(now["uvs"][first], edited["uvs"][first])
                self.assertEqual(_worn(now)[:6], _worn(read)[:6])
                self.assertEqual(_worn(now)[6:], ["B"] * 6)  # the other island goes back
                self._assert_law(edited, now)

    def test_a_face_over_two_islands_leaves_the_one_it_makes_of_them(self):
        was = _join(_grid((0.1, 0.1)), _grid((0.5, 0.5), worn="B"))
        made, (read,) = self._combine(was)
        a, b = read["polygons"][0], read["polygons"][6]
        bridged = _read(
            read["uvs"], [*read["polygons"], np.array([a[0], a[1], b[2], b[3]])], [*_worn(read), _worn(read)[0]]
        )
        now = self._assert_left(made, bridged, CombineMap.NO_PIECE, 13)
        np.testing.assert_array_equal(now["uvs"], bridged["uvs"])
        self._assert_law(bridged, now)

    def test_a_face_made_of_two_sources_is_left(self):
        """Dissolved into one, and reduced to large ones: the other source under a corner,
        an edge or the middle of a face, which its largest triangle's center does not see."""
        was = _join(_grid((0.1, 0.1), (4, 1), list("AABA")), _grid((0.5, 0.5), worn="C"))
        made, (read,) = self._combine(was)
        q, rest, kit = read["polygons"], read["polygons"][4:], _worn(read)[0]
        a, b, c, d = q[:4]
        merged = {
            "two": [np.array([b[0], c[1], c[2], b[3]]), a, d],
            "a strip in the middle": [np.array([a[0], d[1], d[2], a[3]])],
            "a corner": [np.array([a[0], a[1], b[1], c[1], c[2], a[3]]), d],
        }
        for how, faces in merged.items():
            with self.subTest(how):
                each = _read(read["uvs"], [*faces, *rest], [kit] * (len(faces) + len(rest)))
                now = self._assert_left(made, each, CombineMap.TWO, len(faces))
                self.assertEqual(_worn(now)[len(faces) :], ["C"] * 6)
                self._assert_law(each, now)

    def test_a_persons_material_on_part_of_an_island_leaves_all_of_it(self):
        # Its UVs are shared: moved, the painted face would show another place.
        was = _grid((0.1, 0.1))
        made, (read,) = self._combine(was)
        kit = _worn(read)[0]
        painted = _read(read["uvs"], read["polygons"], [kit] * 5 + ["mine"])
        now = self._assert_left(made, painted, CombineMap.OTHERS, 5)
        np.testing.assert_array_equal(now["uvs"], painted["uvs"])

    def test_a_material_with_no_map_shows_nothing_and_moves_along(self):
        was = _grid((0.1, 0.1))
        made, (read,) = self._combine(was)
        plain = _read(read["uvs"], read["polygons"], [_worn(read)[0]] * 5 + ["plain"])
        now, left = self._back(made, plain, plain=None)
        self.assertFalse(left)
        self.assertEqual(_worn(now), ["A"] * 5 + ["plain"])
        np.testing.assert_allclose(now["uvs"], was["uvs"], atol=1e-6)

    def test_an_island_whose_source_is_gone_is_left(self):
        was = _join(_grid((0.1, 0.1)), _grid((0.5, 0.5), worn="B"))
        made, (read,) = self._combine(was)
        now, left = self._back(made, read, there=lambda spec: spec["name"] if spec["name"] != "B" else None)
        self.assertEqual(dict(left), {CombineMap.GONE.format("B"): 6})
        self.assertEqual(_worn(now), ["A"] * 6 + _worn(read)[6:])

    def test_a_mesh_that_shows_none_of_it_is_not_spoken_of(self):
        made, _after = self._combine(_grid((0.1, 0.1)))
        other = _grid((0.1, 0.1), worn="mine")
        now, left = self._back(made, other)
        self.assertFalse(left)
        np.testing.assert_array_equal(now["uvs"], other["uvs"])
        self.assertEqual(now["pieces"], {})


class TestObjectsOfOneMesh(_Case):
    def _pair(self):
        """One mesh two objects show, the second in ``B`` where the first wears ``A``."""
        was = _grid((0.1, 0.1))
        return was, {"copy": (["B"], np.zeros(6, dtype=int))}

    def test_each_gets_what_it_wore_from_a_picture_of_its_own(self):
        was, own = self._pair()
        made, (read,) = self._combine(was, own=own)
        self.assertEqual(len(made.pictures), 2)
        now, left = self._back(made, read)
        self.assertFalse(left)
        self._assert_back(now, was)
        self.assertEqual(_worn(now, "copy"), ["B"] * 6)
        self._assert_law(read, now)

    def test_one_given_a_material_since_keeps_the_uvs_they_share(self):
        was, own = self._pair()
        made, (read,) = self._combine(was, own=own)
        read["own"] = {"copy": (["mine"], np.zeros(6, dtype=int))}
        now, left = self._back(made, read)
        self.assertEqual(dict(left), {CombineMap.OTHERS: 6})
        np.testing.assert_array_equal(now["uvs"], read["uvs"])


class TestTwoLayouts(_Case):
    def test_each_face_is_read_by_the_layout_whose_picture_it_shows(self):
        # As after an Update that left a mesh: both layouts have something at one place.
        old, (was,) = self._combine(_join(_grid((0.1, 0.1)), _grid((0.5, 0.5), worn="B")))
        for picture in old.pictures:
            picture["material"] = "old"
        new, (now,) = self._combine(_join(_grid((0.5, 0.2), worn="C"), _grid((0.3, 0.3), worn="A")))
        kit = new.pictures[0]["material"]
        both = _join({**was, "materials": ["old"]}, now)
        back, left = CombineMap.back(both, {"old": (old, 0), kit: (new, 0)}, lambda spec: spec["name"])
        self.assertFalse(left)
        self.assertEqual(_worn(back), ["A"] * 6 + ["B"] * 6 + ["C"] * 6 + ["A"] * 6)
        self.assertEqual({m.number for m, _p in back["pieces"].values()}, {old.number, new.number})


if __name__ == "__main__":
    unittest.main()
