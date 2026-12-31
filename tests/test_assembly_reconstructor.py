#!/usr/bin/python
# coding=utf-8
"""Combined meshes taken apart and repeated assemblies put together, over a plain scene.

A host library's ``AssemblyReconstructor`` is this class bound to its scene; how that host
separates, joins or turns a mesh is its own suite's. Added: 2026-12-24
"""

import unittest

import numpy as np

from pythontk.core_utils.engines.instancing.assembly_reconstructor import (
    AssemblyReconstructorBase,
    AssemblyReconstructorHost,
    PureAssemblyReconstructorHost,
)
from pythontk.core_utils.engines.instancing.auto_instancer import (
    AutoInstancerBase,
    PureAutoInstancerHost,
)
from pythontk.core_utils.engines.instancing.geometry_matcher import GeometryMatcherBase

from conftest import BaseTestCase
from test_auto_instancer import Scene
from test_geometry_matcher import ArrayHost, Mesh, Node, box, moved, turn


class Combined(Mesh):
    """One mesh of several: *shells* are ``(mesh, rows)``."""

    def __init__(self, *shells):
        points, faces = [], []
        for mesh, rows in shells:
            faces.append(np.asarray(mesh.faces) + sum(map(len, points)))
            points.append(moved(mesh.points, rows))
        super().__init__(np.concatenate(points), np.concatenate(faces))
        self.shells = [mesh.edited(p) for (mesh, _), p in zip(shells, points)]


class Bench(Scene):
    """The reconstructor's host over a tree of :class:`Node`."""

    #: Whether what is separated keeps a shell, or is left empty with the shells beneath.
    keeps_a_shell = False

    def __init__(self, *roots, **more):
        super().__init__(*roots, **more)
        self.made, self.asked = [], []

    def shell_count(self, node, mesh):
        return len(getattr(mesh, "shells", ())) or 1

    def separate(self, node):
        if node in self.fails:
            raise RuntimeError("it has history")
        shells = [
            Node(f"{node.name}_{at}", shell, materials=node.materials)
            for at, shell in enumerate(node.mesh.shells, 1)
        ]
        node.mesh = None
        if self.keeps_a_shell:
            node.mesh = shells.pop(0).mesh
            self.roots += shells
            return [node, *shells]
        for shell in shells:
            shell.parent = node
        node.children += shells
        return shells

    def measure(self, node, mesh):
        points = moved(mesh.points, node.rows)
        return [*points.min(0), *points.max(0)], float(np.ptp(points, 0).sum())

    def group(self, nodes, center):
        if self.fails.intersection(nodes):
            raise RuntimeError("held")
        group = Node(f"Assembly_{len(self.made) + 1}", rows=turn(0, at=center))
        for node in nodes:
            self.swap(node)
            node.parent = group
            group.children.append(node)
        self.roots.append(group)
        self.made.append(group)
        return group

    def assembly_groups(self):
        return self.live(self.made)

    def join(self, nodes, name):
        if "refused" in (node.materials[0] for node in nodes):
            raise RuntimeError("no union")
        node = Node(name, Combined(*((n.mesh, n.rows) for n in nodes)))
        for old in nodes:
            self.swap(old)
        self.roots.append(node)
        return node

    def center(self, node, mesh):
        self.asked.append(("center", node.name))

    def turn(self, node, mesh, basis):
        self.asked.append(("turn", node.name))

    def discard_empty(self, nodes):
        for node in nodes:
            if not node.children and node.mesh is None:
                self.swap(node)


class _BenchCase(BaseTestCase):
    def bench(self, *roots, host=Bench, **config):
        """A reconstructor over a scene of *roots* (``self.scene``)."""
        self.scene = host(*roots)

        class Matcher(GeometryMatcherBase):
            HOST = ArrayHost()

        class Reconstructor(AssemblyReconstructorBase):
            HOST = self.scene

        self.cls = Reconstructor
        self.matcher = Matcher(scale_tolerance=1.0)
        return Reconstructor(self.matcher, **config)

    @staticmethod
    def names(nodes):
        return [node.name for node in nodes]

    @staticmethod
    def assembly(at, lid=2.0):
        """A body and the lid on it, *at* along X, as ``(mesh, rows)`` pairs."""
        return [
            (box(4, 4, 4), turn(0, at=(at, 0, 0))),
            (box(4, lid, 1), turn(0, at=(at, 4, 0))),
        ]

    def loose(self, *copies):
        """The parts of *copies* as nodes of their own: ``a_body``, ``a_lid``, ..."""
        return [
            Node(f"{name}_{part}", mesh, rows)
            for name, copy in zip("abcdef", copies)
            for part, (mesh, rows) in zip(("body", "lid"), copy)
        ]


class TestApart(_BenchCase):
    def test_shells_take_the_place_of_what_held_them(self):
        plain, whole = Node("plain", box()), Node("whole", Combined(*self.assembly(0)))
        bench = self.bench(plain, whole, Node("empty"))
        found = bench.separate_combined_meshes([whole, plain])
        self.assertEqual(self.names(found), ["whole_1", "whole_2", "plain"])

        self.assertIn(whole, self.scene.roots)
        for shell in found[:2]:
            self.scene.swap(shell)
        bench.cleanup_empty_sources()
        self.assertEqual(self.names(self.scene.roots), ["plain", "empty"])

    def test_what_still_holds_something_is_no_leftover(self):
        whole = Node("whole", Combined(*self.assembly(0)))
        bench = self.bench(whole)
        bench.separate_combined_meshes([whole])
        bench.cleanup_empty_sources()
        self.assertEqual(self.names(self.scene.roots), ["whole"])

    def test_one_that_keeps_a_shell_is_read_again(self):
        class Keeps(Bench):
            keeps_a_shell = True

        whole = Node("whole", Combined(*self.assembly(0)))
        bench = self.bench(whole, host=Keeps)
        dropped = []
        self.matcher.invalidate = dropped.append
        mesh = whole.mesh
        found = bench.separate_combined_meshes([whole])
        self.assertEqual(self.names(found), ["whole", "whole_2"])
        self.assertEqual(dropped, [mesh])
        bench.cleanup_empty_sources()
        self.assertIn(whole, self.scene.roots)

    def test_an_instance_and_one_that_will_not_come_apart_stay_whole(self):
        mesh = Combined(*self.assembly(0))
        a, b = Node("a", mesh), Node("b", mesh)
        held = Node("held", Combined(*self.assembly(20)))
        bench = self.bench(a, b, held)
        self.scene.fails.add(held)
        with self.assertLogs(level="WARNING") as said:
            found = bench.separate_combined_meshes([a, b, held, Node("gone")])
        self.assertEqual(found, [a, b, held])
        self.assertIn("it has history", said.output[0])

    def test_one_that_would_lose_something_apart_stays_whole_and_is_named(self):
        """A keyed mesh, or a hidden one, came apart in shells that were neither. Fixed:
        2026-12-24"""
        nodes = [Node(n, Combined(*self.assembly(20 * i))) for i, n in enumerate("ab")]
        bench = self.bench(*nodes)
        self.scene.held.add(nodes[0])
        found = bench.separate_combined_meshes(nodes)
        self.assertEqual(self.names(found), ["a", "b_1", "b_2"])
        self.assertEqual(bench.left, {nodes[0]: "keyed"})


    def test_the_names_of_uv_sets_are_no_one_s_own(self):
        """3ds Max's FBX export notes them on every mesh, and none of a scene that came from
        there was taken apart or merged. Added: 2026-12-25"""
        given = {
            "UDP3DSMAX": "MapChannel:1 = map1&cr;&lf;MapChannel:2 = lightmap&cr;&lf;",
            "MapChannel:3 ": "detail",  # an importer that makes a property of each line
            "part": "A-17",
        }
        named = AssemblyReconstructorBase.map_channels
        self.assertEqual(named(given, given.get), {"UDP3DSMAX", "MapChannel:3 "})
        # Either half of the end of a line is one, escaped or not. Fixed: 2026-12-26
        for end in ("&cr;", "&lf;", "\r", "\n", "\r\n", "&cr;&lf;"):
            given["UDP3DSMAX"] = f"MapChannel:1 = map1{end}MapChannel:2 = lightmap{end}"
            self.assertEqual(named(given, given.get), {"UDP3DSMAX", "MapChannel:3 "}, end)
            given["UDP3DSMAX"] = f"MapChannel:1 = map1{end}grade = A"
            self.assertEqual(named(given, given.get), {"MapChannel:3 "}, end)


class TestTogether(_BenchCase):
    def test_the_parts_of_each_copy_get_a_group(self):
        parts = self.loose(*(self.assembly(x) for x in (0, 40, 80)))
        shared = box(1, 1, 9)
        pair = [Node("i1", shared, turn(0, at=(0, 90, 0))), Node("i2", shared)]
        bench = self.bench(*parts, *pair, Node("camera", kind="camera"))
        found = bench.reassemble_assemblies([*parts, *pair, *self.scene.roots[-1:]])
        self.assertEqual(
            self.names(found), ["Assembly_1", "Assembly_2", "Assembly_3", "i1", "i2"]
        )
        # The body is the larger, so it leads, whatever order the two came in.
        self.assertEqual(self.names(found[0].children), ["a_body", "a_lid"])
        self.assertEqual(bench.assembly_groups(), found[:3])

    def test_a_part_that_would_lose_something_in_a_group_is_none(self):
        """One that drove a constraint was put under a group. Fixed: 2026-12-24"""
        parts = self.loose(*(self.assembly(x) for x in (0, 40, 80)))
        bench = self.bench(*parts)
        self.scene.held.add(parts[5])
        found = bench.reassemble_assemblies(parts)
        self.assertEqual(self.names(found), ["Assembly_1", "Assembly_2", "c_body", "c_lid"])
        self.assertIsNone(parts[5].parent)

    def test_parts_that_belong_apart_get_no_group(self):
        """Joined, those of one collection went into another's mesh. Fixed: 2026-12-26"""
        parts = self.loose(*(self.assembly(x) for x in (0, 40, 80)))
        bench = self.bench(*parts)
        self.scene.places[parts[5]] = "lids"
        found = bench.reassemble_assemblies(parts)
        self.assertEqual(self.names(found), ["Assembly_1", "Assembly_2", "c_body", "c_lid"])
        self.assertIsNone(parts[5].parent)

    def test_the_largest_leads_and_the_group_stands_amid_the_boxes(self):
        parts = self.loose(self.assembly(0), self.assembly(40))
        parts = [parts[1], parts[0], parts[3], parts[2]]
        bench = self.bench(*parts)
        group = bench.reassemble_assemblies(parts)[0]
        self.assertEqual(self.names(group.children), ["a_body", "a_lid"])
        middles = []
        for part in group.children:
            least_and_greatest = np.reshape(self.scene.measure(part, part.mesh)[0], (2, 3))
            middles.append(least_and_greatest.mean(0))
        np.testing.assert_allclose(group.rows[3, :3], np.mean(middles, 0))

    def test_what_stands_alone_gets_none(self):
        parts = self.loose(self.assembly(0))
        found = self.bench(*parts).reassemble_assemblies(parts)
        self.assertEqual(found, parts)
        self.assertEqual(self.scene.made, [])

    def test_the_material_parts_what_touches(self):
        """Whatever the matcher requires: a bridge of another material fused clusters."""
        parts = self.loose(*(self.assembly(x) for x in (0, 40)))
        for part in parts:
            part.materials = ("steel",) if "lid" in part.name else ("gray",)
        bench = self.bench(*parts)
        self.matcher.require_same_material = False
        self.assertEqual(set(bench.reassemble_assemblies(parts)), set(parts))

    def test_with_no_mesh_of_its_own_nothing_is_dropped(self):
        shared = box()
        nodes = [Node("a", shared), Node("b", shared), Node("light", kind="light")]
        self.assertEqual(self.bench(*nodes).reassemble_assemblies(nodes), nodes)

    def test_a_group_that_cannot_be_made_leaves_its_parts(self):
        parts = self.loose(*(self.assembly(x) for x in (0, 40, 80)))
        bench = self.bench(*parts)
        self.scene.fails.add(parts[2])
        with self.assertLogs(level="ERROR"):
            found = bench.reassemble_assemblies(parts)
        self.assertEqual(
            self.names(found), ["Assembly_1", "b_body", "b_lid", "Assembly_2"]
        )


class TestOneMeshACopy(_BenchCase):
    def grouped(self, *copies, **config):
        parts = self.loose(*copies)
        bench = self.bench(*parts, **config)
        return bench, bench.reassemble_assemblies(parts)

    def test_a_kind_that_repeats_is_joined(self):
        bench, nodes = self.grouped(self.assembly(0), self.assembly(40))
        loose = Node("loose", box(9))
        self.scene.roots.append(loose)
        found = bench.combine_reassembled_assemblies([*nodes, loose])
        self.assertEqual(
            self.names(found), ["loose", "Assembly_1_combined", "Assembly_2_combined"]
        )
        self.assertEqual(bench.combined_assemblies, found[1:])
        self.assertEqual(self.scene.roots, [loose, *found[1:]])  # the groups are gone
        self.assertEqual(
            self.scene.asked[:2],
            [("center", "Assembly_1_combined"), ("turn", "Assembly_1_combined")],
        )

    def test_the_only_one_of_its_kind_is_given_as_its_parts(self):
        """Joined it would match nothing; its parts may still match one by one."""
        bench, nodes = self.grouped(self.assembly(0), self.assembly(40))
        self.scene.swap(nodes[1].children[1])
        found = bench.combine_reassembled_assemblies(nodes)
        self.assertEqual(self.names(found), ["a_body", "a_lid", "b_body"])
        self.assertEqual(self.scene.assembly_groups(), nodes)
        self.assertEqual(bench.combined_assemblies, [])

    def test_a_group_that_will_not_join_is_kept(self):
        bench, nodes = self.grouped(self.assembly(0), self.assembly(40))
        nodes[0].children[0].materials = ("refused",)
        with self.assertLogs(level="WARNING"):
            found = bench.combine_reassembled_assemblies(nodes)
        self.assertEqual(self.names(found), ["Assembly_1", "Assembly_2_combined"])
        self.assertEqual(bench.combined_assemblies, found[1:])

    def test_a_group_of_another_run_is_not_this_ones(self):
        bench, nodes = self.grouped(self.assembly(0), self.assembly(40))
        another = type(bench)(self.matcher)
        self.assertEqual(another.combine_reassembled_assemblies(nodes), nodes)

    def test_groups_that_emptied_go_and_the_rest_stay(self):
        bench, (a, b) = self.grouped(self.assembly(0), self.assembly(40))
        for part in list(a.children):
            self.scene.swap(part)
        bench.cleanup_empty_assembly_groups()
        self.assertEqual(self.scene.assembly_groups(), [b])


class TestFrames(_BenchCase):
    def test_every_mesh_and_a_groups_meshes_are_turned(self):
        group = Node("group", children=[
            Node("in", box(2)), Node("deep", children=[Node("deeper", box(3))])])
        nodes = [Node("a", box()), group, Node("gone", box(5))]
        bench = self.bench(*nodes[:2])
        self.assertEqual(bench.canonicalize_leaf_meshes(nodes), nodes)
        self.assertEqual(
            self.scene.asked,
            [("center", "a"), ("turn", "a"), ("center", "in"), ("turn", "in")],
        )

    def test_one_that_would_move_something_else_is_left(self):
        shared = box()
        nodes = [Node("a", shared), Node("b", shared), Node("stuck", box(2)),
                 Node("holds", box(3), children=[Node("child")]), Node("light", kind="light")]
        bench = self.bench(*nodes)
        self.scene.tied.add(nodes[2])
        bench.canonicalize_leaf_meshes(nodes)
        for node in nodes:
            bench.canonicalize_transform(node)
        self.assertEqual(self.scene.asked, [])

    def test_what_was_read_of_a_moved_mesh_is_read_again(self):
        node = Node("a", box())
        bench = self.bench(node)
        self.matcher.get_mesh_signature(node)
        reads = len(self.matcher.HOST.read)
        bench.canonicalize_transform(node)
        self.matcher.get_mesh_signature(node)
        self.assertGreater(len(self.matcher.HOST.read), reads)


class TestTheHost(_BenchCase):
    def test_the_pure_one_has_every_part_and_changes_nothing(self):
        self.assertIsInstance(PureAssemblyReconstructorHost(), AssemblyReconstructorHost)
        self.assertIsInstance(PureAutoInstancerHost(), AssemblyReconstructorHost)
        nodes = [Node("a", box()), Node("b", box())]
        run = AssemblyReconstructorBase(GeometryMatcherBase())
        for step in ("separate_combined_meshes", "reassemble_assemblies",
                     "combine_reassembled_assemblies", "canonicalize_leaf_meshes"):
            self.assertEqual(getattr(run, step)(nodes), nodes, step)
        self.assertEqual(run.assembly_groups(), [])
        run.cleanup_empty_sources()
        run.cleanup_empty_assembly_groups()

    def test_a_run_instances_the_assemblies_of_one_mesh(self):
        whole = Node("whole", Combined(*(s for x in (0, 40, 80) for s in self.assembly(x))))
        self.bench(whole)

        class Instancer(AutoInstancerBase):
            HOST = self.scene
            MATCHER = type(self.matcher)
            RECONSTRUCTOR = self.cls

        # The scene turns no mesh, so its copies must lie alike in their own space.
        made, summary = Instancer.run_once([whole], separate_combined=True,
                                           return_summary=True, verbose=False)
        self.assertEqual(
            self.names(made), [f"Assembly_{n}_combined" for n in (1, 2, 3)]
        )
        self.assertEqual(len({node.mesh for node in made}), 1)
        self.assertEqual(summary["instances_created"], 2)
        self.assertEqual(self.scene.roots, made)  # neither the husk nor a group is left


if __name__ == "__main__":
    unittest.main()
