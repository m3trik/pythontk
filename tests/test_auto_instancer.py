#!/usr/bin/python
# coding=utf-8
"""An auto-instancing run over a plain scene: what is grouped, in what order it is
instanced, what is left, merged and reported.

A host library's ``AutoInstancer`` is this class bound to its scene; how that host makes
an instance is its own suite's. Added: 2026-12-23
"""

import unittest

import numpy as np

from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled
from pythontk.core_utils.engines.instancing.assembly_reconstructor import (
    AssemblyReconstructorBase,
    PureAssemblyReconstructorHost,
)
from pythontk.core_utils.engines.instancing.auto_instancer import (
    AutoInstancerBase,
    AutoInstancerHost,
    PureAutoInstancerHost,
)
from pythontk.core_utils.engines.instancing.geometry_matcher import GeometryMatcherBase

from conftest import BaseTestCase
from test_geometry_matcher import ArrayHost, Node, box, moved, turn


class Scene(PureAutoInstancerHost):
    """The run's host over a tree of :class:`Node`: an instance is a node that holds the
    prototype's mesh."""

    def __init__(self, *roots, triangles=1000):
        self.roots = list(roots)
        self.triangles = triangles
        self.picked, self.locked, self.fails = [], set(), set()
        self.tied, self.held = set(), set()  # whose frame, whose whole must stay
        self.steps, self.revealed, self.selected, self.merged = [], [], [], []
        self.textured, self.places = set(), {}  # by its frame's axes; what each belongs to
        self._open = 0

    def scope(self):
        return self.picked or self.tree(self.roots)

    def live(self, nodes):
        def top(node):
            return node if node.parent is None else top(node.parent)

        return [node for node in nodes if top(node) in self.roots]

    def editable(self, nodes):
        return [n for n in dict.fromkeys(self.live(nodes)) if n not in self.locked]

    def tree(self, nodes):
        found = {}
        for node in self.live(nodes):
            found.update(dict.fromkeys([node, *self.tree(node.children)]))
        return list(found)

    def names(self, node):
        return node.name, "|".join([*(n.name for n in self.ancestors(node)), node.name])

    def ancestors(self, node):
        return [] if node.parent is None else [*self.ancestors(node.parent), node.parent]

    def instanced(self, nodes):
        meshes = [n.mesh for n in self.tree(self.roots) if n.mesh]
        return {n for n in nodes if n.mesh and meshes.count(n.mesh) > 1}

    def triangle_count(self, node):
        return self.triangles if node.mesh else self.triangles * len(node.children)

    def ties(self, nodes, parting=False, turned=True):
        held = self.tied | self.held if parting else self.tied
        held = held | self.textured if turned else held
        return {node: "keyed" for node in nodes if node in held}

    def belongs(self, node):
        return self.places.get(node)

    def share(self, node, prototype, transform):
        if node in self.fails:
            raise RuntimeError("scaled by its rig")
        node.mesh = prototype.mesh
        if transform is not None:
            node.rows = transform @ node.rows
            for child in node.children:
                child.rows = child.rows @ np.linalg.inv(transform)

    def swap(self, node, *new):
        """Put *new* where *node* stands; *node* and what is beneath it are gone."""
        beside = self.roots if node.parent is None else node.parent.children
        at = beside.index(node)
        beside[at : at + 1] = new
        node.parent = Node("gone")

    def unmergeable(self, nodes):
        return self.ties(nodes, parting=True)

    def combine(self, nodes, by_material, by_distance, threshold):
        self.merged.append(([n.name for n in nodes], by_material, by_distance, threshold))
        for node in nodes:
            self.swap(node)
        self.roots.append(Node("merged", box()))
        return [self.roots[-1]]

    def one_undo(self, name, edit):
        self._open += 1
        try:
            return edit()
        finally:
            self._open -= 1
            if not self._open:
                self.steps.append(name)

    def reveal(self, nodes):
        self.revealed.append(list(nodes))

    def select(self, nodes):
        self.selected = self.live(nodes)
        return self.selected


class _RunCase(BaseTestCase):
    def instancer(self, *roots, triangles=1000, reconstructor=None):
        """An instancer class bound to a scene of *roots* (``self.scene``)."""
        self.scene = Scene(*roots, triangles=triangles)

        class Matcher(GeometryMatcherBase):
            HOST = ArrayHost()

        class Instancer(AutoInstancerBase):
            HOST = self.scene
            MATCHER = Matcher
            RECONSTRUCTOR = reconstructor or AssemblyReconstructorBase

        return Instancer

    @staticmethod
    def names(nodes):
        return [node.name for node in nodes]

    @staticmethod
    def copies(name, count, mesh=box, **more):
        return [Node(f"{name}{i}", mesh(), **more) for i in range(1, count + 1)]


class TestTheSettings(_RunCase):
    def test_a_setting_is_the_parts_own_and_stays_one(self):
        run = self.instancer()(tolerance=0.5, check_uvs=True, search_radius_mult=2.0)
        self.assertEqual((run.matcher.tolerance, run.matcher.check_uvs), (0.5, True))
        self.assertEqual(run.reconstructor.search_radius_mult, 2.0)
        run.tolerance, run.verbose = 0.1, False
        self.assertEqual((run.tolerance, run.matcher.tolerance), (0.1, 0.1))
        self.assertEqual((run.matcher.verbose, run.reconstructor.verbose), (False, False))

    def test_copies_of_another_size_match_where_assemblies_are_sorted(self):
        cls = self.instancer()
        self.assertEqual(cls().scale_tolerance, 0.0)
        self.assertEqual(cls(separate_combined=True).scale_tolerance, 1.0)
        self.assertEqual(
            cls(separate_combined=True, scale_tolerance=0.0).scale_tolerance, 0.0
        )


    def test_uvs_are_compared_unless_told_not_to(self):
        """Off by default, copies that read other parts of a texture all showed the first
        one's. Fixed: 2026-12-25"""
        self.assertTrue(self.instancer()().check_uvs)
        self.assertTrue(GeometryMatcherBase().check_uvs)


class TestWhatIsInstanced(_RunCase):
    def test_copies_become_instances_of_the_first_by_name(self):
        ten, two, one = (Node(f"crate{i}", box()) for i in (10, 2, 1))
        other = Node("other", box(9))
        run = self.instancer(ten, two, one, other)(verbose=False)
        made = run.run()
        self.assertEqual(self.names(made), ["crate1", "crate2", "crate10"])
        self.assertIs(ten.mesh, one.mesh)
        self.assertIs(two.mesh, one.mesh)
        self.assertEqual(
            {k: v for k, v in run.last_run_summary.items() if v and k != "micro_threshold"},
            {"matched_groups": 1, "instanced_groups": 1, "instances_created": 2},
        )

    def test_a_set_of_instances_grows(self):
        first, *rest = self.copies("a", 3)
        rest[1].mesh = rest[0].mesh  # a2 and a3 are instances already
        made = self.instancer(first, *rest)().run()
        self.assertEqual(self.names(made), ["a2", "a3", "a1"])

    def test_only_what_a_run_made_is_counted(self):
        """A run over instances said it made them, each time. Fixed: 2026-12-26"""
        cls = self.instancer(*self.copies("a", 3), *self.copies("b", 2, lambda: box(5)))
        for made, shared, line in ((3, 0, "- Instanced 2 group(s) -> 3 new instance(s)."),
                                   (0, 2, "- 2 group(s) share their meshes already.")):
            found, summary = cls.run_once(return_summary=True)
            self.assertEqual(self.names(found), ["a1", "a2", "a3", "b1", "b2"])
            counted = [summary[k] for k in ("instances_created", "shared_groups", "matched_groups")]
            self.assertEqual(counted, [made, shared, 2])
            self.assertEqual(cls.format_summary(summary, 5).splitlines()[1:], [line])

    def test_nothing_picked_is_the_scene_and_what_is_locked_stays(self):
        a, b, c, d = self.copies("a", 4)
        cls = self.instancer(a, b, c, d)
        self.scene.locked.add(b)
        self.scene.picked = [a, b, c]
        self.assertEqual(self.names(cls().run()), ["a1", "a3"])
        self.assertEqual(self.names(cls().run([None, d, a])), ["a1", "a4"])
        self.assertNotIn(b.mesh, (a.mesh, d.mesh))

    def test_materials_part_copies_unless_told_not_to(self):
        def nodes():
            return Node("a", box()), Node("b", box(), materials=("red",))

        cls = self.instancer(*nodes())
        self.assertEqual(cls(combine_non_instanced=False).run(), [])
        self.assertEqual(
            self.names(self.instancer(*nodes())(require_same_material=False).run()),
            ["a", "b"],
        )

    def test_one_that_fails_is_left_and_the_rest_go_on(self):
        a, b, c = self.copies("a", 3)
        cls = self.instancer(a, b, c)
        self.scene.fails.add(b)
        own = b.mesh
        run = cls(combine_non_instanced=False, log_level="CRITICAL")
        self.assertEqual(self.names(run.run()), ["a1", "a3"])
        self.assertIs(b.mesh, own)
        self.assertEqual(run.last_run_summary["instances_created"], 1)
        self.assertEqual(
            run.last_run_summary["left"], [{"name": "a2", "reason": "scaled by its rig"}]
        )

    def test_a_part_that_fails_is_named_though_its_unit_went_on(self):
        units = [Node(f"unit{n}", box(), turn(0, at=(9 * n, 0, 0)), children=[Node(f"knob{n}", box(4))]) for n in (1, 2)]
        cls = self.instancer(*units)
        self.scene.fails.add(units[1].children[0])
        run = cls(check_hierarchy=True, combine_non_instanced=False, log_level="CRITICAL")
        run.run()
        self.assertEqual(run.last_run_summary["left"], [{"name": "knob2", "reason": "scaled by its rig"}])

    def test_an_interrupt_ends_the_run(self):
        a, b = self.copies("a", 2)
        cls = self.instancer(a, b)
        self.scene.share = lambda *_: (_ for _ in ()).throw(KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            cls().run()

    def test_an_instance_is_the_copy_itself(self):
        """It was a new node, with the prototype's children; or kept its own beside them.
        Fixed: 2026-12-24"""
        first = Node("a1", box(), children=[Node("tag", box(4))])
        second = Node("a2", box(), turn(0, at=(9, 0, 0)), children=[Node("lamp", kind="light")])
        inner = Node("inner", box())
        second.children[0].children.append(inner)
        inner.parent = second.children[0]
        made = self.instancer(first, second)(combine_non_instanced=False).run()
        self.assertEqual(made, [first, second, inner])
        self.assertEqual(len({node.mesh for node in made}), 1)
        self.assertEqual([self.names(n.children) for n in (first, second)], [["tag"], ["lamp"]])

    def test_nodes_needed_one_by_one_are_kept_apart_and_said(self):
        run = self.instancer(*self.copies("a", 3))(needs_individual=True, verbose=False)
        self.assertEqual(run.run(), [])
        self.assertEqual(run.last_run_summary["kept_separate_groups"], 1)
        self.assertEqual(
            run.last_run_summary["details"],
            [{"name": "a1", "reason": "kept_separate", "count": 3, "tris": 1000}],
        )
        self.assertEqual(self.scene.merged, [])


class TestWhatIsLeft(_RunCase):
    """A run draws and moves nothing otherwise: what would lose something stays, and is
    named. Fixed: 2026-12-24"""

    def turned(self, name, degrees=40):
        """A copy whose turn was baked into its points."""
        return Node(name, box().edited(moved(box().points, turn(degrees, (1, 2, 0)))))

    def test_a_copy_that_moves_is_shared_only_where_its_frame_stays(self):
        a, b = self.copies("a", 2)
        c, d, e = self.turned("c"), self.turned("d"), self.turned("e", 80)
        cls = self.instancer(a, b, c, d, e)
        self.scene.tied.update((b, c, d, e))
        run = cls(combine_non_instanced=False)
        with self.assertLogs(run.logger, "WARNING") as said:
            made = run.run()
        # As they lie, b on a; c and d, which do not lie on a, on each other.
        self.assertEqual(made, [a, b, c, d])
        self.assertIsNot(c.mesh, a.mesh)
        self.assertEqual(run.last_run_summary["left"], [{"name": "e", "reason": "keyed"}])
        self.assertEqual(len(said.output), 1)
        self.assertIn("e (keyed)", said.output[0])

    def test_a_texture_by_the_frame_s_axes_holds_a_turned_copy_alone(self):
        """One moved in its points alone wears it as before. Added: 2026-12-26"""
        a, b, c = self.copies("a", 3)
        b.mesh = box().edited(moved(box().points, turn(0, at=(4, 1, 0))))
        turned, twin = self.turned("c1"), self.turned("c2")
        cls = self.instancer(a, b, c, turned, twin)
        self.scene.textured.update((a, b, c, turned, twin))
        run = cls(combine_non_instanced=False, log_level="CRITICAL")
        self.assertEqual(run.run(), [a, b, c, turned, twin])
        self.assertEqual(len({node.mesh for node in (a, b, c)}), 1)
        self.assertEqual(run.last_run_summary["left"], [])
        # The scale one gets with it is no turn.
        small = Node("a4", box().edited(box().points * 0.5))
        run = self.instancer(a, small)(scale_tolerance=1.0, combine_non_instanced=False)
        self.scene.textured.add(small)
        self.assertEqual(run.run(), [a, small])

    def test_so_with_what_a_group_holds(self):
        turned, knob = turn(40, (1, 2, 0)), turn(0, at=(0, 4, 0))
        for held in (True, False):
            units = [Node("unit1", box(), children=[Node("knob", box(4), knob)]),
                     self.turned("unit2")]
            units[1].children = [Node("knob", box(4), knob @ turned)]
            units[1].children[0].parent = units[1]
            stood = units[1].mesh.points
            cls = self.instancer(*units)
            self.scene.tied.update(units[1:] if held else ())
            run = cls(check_hierarchy=True, combine_non_instanced=False,
                      log_level="CRITICAL")
            self.assertEqual(run.run(units), [] if held else units)
            self.assertEqual(run.last_run_summary["left"],
                             [{"name": "unit2", "reason": "keyed"}] if held else [])
        np.testing.assert_allclose(moved(units[1].mesh.points, units[1].rows), stood,
                                   atol=1e-6)
        self.assertIs(units[1].children[0].mesh, units[0].children[0].mesh)

    def test_a_difference_of_its_own_is_named(self):
        a, b, c = (Node(n, box(held=held)) for n, held in
                   (("a", {"weights": 1}), ("b", {}), ("c", {})))
        run = self.instancer(a, b, c)(combine_non_instanced=False, log_level="CRITICAL")
        self.assertEqual(run.run(), [b, c])
        self.assertEqual(run.last_run_summary["left"], [{"name": "a", "reason": "own weights"}])

    def test_what_would_lose_something_is_not_merged(self):
        nodes = [Node(n, box(width)) for width, n in enumerate("wxyz", 3)]
        cls = self.instancer(*nodes)
        self.scene.held.update(nodes[:2])
        run = cls(log_level="CRITICAL")
        self.assertEqual(self.names(run.run()), ["merged"])
        self.assertEqual(self.scene.merged[0][0], ["y", "z"])
        self.assertEqual([left["name"] for left in run.last_run_summary["left"]], ["w", "x"])
        said = cls.format_summary(run.last_run_summary, 1)
        self.assertIn("2 left as they were: keyed (w, x).", said)

    def test_a_mesh_that_carries_what_merging_loses_is_read_once_and_stays(self):
        """Its words were asked of the host again before the merge. Added: 2026-12-24"""
        nodes = [Node("w", box(3, held={"weights": 1})), Node("x", box(3)),
                 Node("y", box(4, held={"colors": 1})), Node("z", box(5))]
        cls = self.instancer(*nodes)
        host = cls.MATCHER.HOST
        host.KEPT_APART = ("colors",)
        run = cls(log_level="CRITICAL")
        run.run()
        self.assertEqual(self.scene.merged[0][0], ["x", "y", "z"])
        self.assertEqual(run.last_run_summary["left"], [{"name": "w", "reason": "own weights"}])
        read = [mesh for what, mesh in host.read if what == "carried"]
        self.assertEqual(len(read), len(set(map(id, read))))

    def test_what_is_locked_is_named_in_every_mode(self):
        for mode in ({}, {"check_hierarchy": True}, {"separate_combined": True}):
            nodes = [*self.copies("a", 3), Node("lamp", kind="light")]
            cls = self.instancer(*nodes)
            self.scene.locked.update((nodes[1], nodes[3]))
            run = cls(combine_non_instanced=False, log_level="CRITICAL", **mode)
            run.run()
            self.assertEqual(run.last_run_summary["left"],
                             [{"name": "a2", "reason": "locked or referenced"}], mode)


class TestWhatOneThingKeepsApart(_RunCase):
    """What would be an instance but for its UVs or its shading is said, each once.
    Added: 2026-12-25"""

    @staticmethod
    def crate(name, cell=0, normal=None, **more):
        uvs = {"map1": np.full((24, 2), float(cell))}
        return Node(name, box(uvs=uvs, normals=normal), **more)

    def apart(self, *roots, triangles=1000, **config):
        run = self.instancer(*roots, triangles=triangles)(verbose=False, **config)
        run.run()
        return run.last_run_summary["apart"]

    def test_each_that_would_be_an_instance_is_named(self):
        def crates():
            near = turn(11, axis=(1, 0, 0))[2, :3]
            up = (0, 0, 1)
            return [
                *(self.crate(f"crate{i}", i % 3, up) for i in (10, 1, 2, 3)),
                self.crate("bent", 1, near),
                Node("other", box(9)),
                self.crate("painted", 1, up, materials=("red",)),
            ]

        # crate10 is one with crate1, and crate3 (0) and crate2 are not.
        self.assertEqual(self.apart(*crates()), {"UVs": ["crate2", "crate3"], "shading": ["crate1"]})
        self.assertEqual(self.apart(*crates(), check_uvs=False), {"shading": ["crate1"]})
        # So few triangles are merged, whatever they read.
        self.assertEqual(self.apart(*crates(), triangles=12), {})
        self.assertEqual(self.apart(*crates(), needs_individual=True), {})

    def test_those_that_were_combined_after_are_counted(self):
        """The report named meshes that were gone, and told a person to turn Check UVs off,
        which finds one mesh then. Fixed: 2026-12-26"""
        said = ("- 2 more have the shape of another mesh and other UVs (crate2, crate3): with "
                "Check UVs off they could share it, and would show its part of the texture.")
        for merge, held, combined, more in (
            (True, False, {"UVs": 2}, " 2 of them were combined instead: undo this run first."),
            (True, True, {"UVs": 1}, " 1 of them was combined instead: undo this run first."),
            (False, False, {}, ""),
        ):
            crates = [self.crate(f"crate{i}", i) for i in (1, 2, 3)]
            cls = self.instancer(*crates, Node("other", box(9)))
            self.scene.held.update(crates[2:] if held else ())
            run = cls(combine_non_instanced=merge, log_level="CRITICAL")
            made, summary = run.run(), run.last_run_summary
            self.assertEqual(summary["apart"], {"UVs": ["crate2", "crate3"]})
            self.assertEqual(summary["apart_combined"], combined)
            self.assertEqual(cls.format_summary(summary, len(made)).splitlines()[1], said + more)

    def test_of_a_whole_group_the_group(self):
        groups = [
            Node(name, children=[self.crate(f"{name}_crate", cell), Node(f"{name}_lid", box(2))])
            for name, cell in (("a", 0), ("b", 0), ("c", 1))
        ]
        self.assertEqual(self.apart(*groups, check_hierarchy=True), {"UVs": ["c"]})


class TestARunInProgress(_RunCase):
    """Many meshes that are almost equal were compared for many minutes, with nothing said
    and no way to stop. Added: 2026-12-25"""

    def test_it_says_how_far_it_is(self):
        told = []
        cls = self.instancer(*self.copies("a", 250), Node("b", box(9)), Node("c", box(8)))
        cls.run_once(progress_callback=lambda *step: told.append(step))
        stages = dict.fromkeys(stage for _, _, stage in told)
        expected = ["Reading meshes", "Comparing meshes", "Making instances", "Merging the rest"]
        self.assertEqual([*stages], expected)
        for stage in expected[:2]:
            steps = [done for done, total, at in told if at == stage and total == 252]
            self.assertEqual((steps, steps[-1]), (sorted(set(steps)), 252))
            self.assertLess(len(steps), 110)  # a tick repaints a panel

    def test_a_person_stops_it_with_nothing_half_made(self):
        for stage in ("Reading meshes", "Comparing meshes", "Making instances"):
            with self.subTest(stage=stage):
                nodes = [*self.copies("a", 3), *self.copies("b", 3, lambda: box(5))]
                cls = self.instancer(*nodes)
                meshes = [node.mesh for node in nodes]
                with self.assertRaises(OperationCancelled) as stopped:
                    cls.run_once(
                        progress_callback=lambda done, total, at: at != stage or done < 2
                    )
                self.assertEqual(self.scene.steps, ["Auto Instance"])
                kept = [node.mesh for node in nodes] == meshes
                self.assertEqual(kept, stage != "Making instances")
                # An undo where nothing was made takes back what the person did before it.
                said = str(stopped.exception)
                self.assertEqual("one Undo takes it back" in said, not kept)
                self.assertEqual("before it changed anything" in said, kept)

    def test_what_taking_apart_changed_is_said_to_stay(self):
        """Added: 2026-12-26"""

        class Reconstructor(AssemblyReconstructorBase):
            HOST = type("Two", (PureAssemblyReconstructorHost,), {
                "live": lambda _, nodes: list(nodes),
                "shell_count": lambda _, node, mesh: 2 if node.name == "both" else 1,
                "separate": lambda _, node: [node],
            })()

        for name, changed in (("both", True), ("one", False)):
            cls = self.instancer(Node(name, box()), reconstructor=Reconstructor)
            with self.assertRaises(OperationCancelled) as stopped:
                cls.run_once(
                    separate_combined=True,
                    progress_callback=lambda *step: step[2] != "Finding assemblies",
                )
            self.assertEqual("one Undo takes it back" in str(stopped.exception), changed)

    def test_a_scope_stops_the_comparing_of_one_mesh(self):
        """Esc is asked for at every pair, not only once a mesh has its group."""
        nodes = self.copies("a", 40)
        for i, node in enumerate(nodes):  # one another's near copies
            node.mesh.points[7, 0] += 0.01 * i
        scope = CancelScope("run")
        cls = self.instancer(*nodes)
        compared = []

        class Matcher(cls.MATCHER):
            def are_meshes_identical(self, a, b):
                compared.append(b)
                if len(compared) == 5:
                    scope.cancel()
                return super().are_meshes_identical(a, b)

        cls.MATCHER = Matcher
        with scope.activate(), self.assertRaises(OperationCancelled):
            cls().run()
        self.assertEqual(len(compared), 5)

    def test_what_separating_left_behind_goes_too(self):
        cleaned = []

        class Reconstructor(AssemblyReconstructorBase):
            def cleanup_empty_sources(self):
                cleaned.append("sources")

            def cleanup_empty_assembly_groups(self):
                cleaned.append("groups")

        cls = self.instancer(*self.copies("a", 3), reconstructor=Reconstructor)
        with self.assertRaises(OperationCancelled):
            cls.run_once(
                separate_combined=True, progress_callback=lambda *step: step[2] != "Reading meshes"
            )
        self.assertEqual(cleaned, ["sources", "groups"])


class TestWholeGroups(_RunCase):
    def unit(self, name, at=0, children=("body", "knob")):
        return Node(name, rows=turn(20 * at, at=(at, 0, 0)), children=[
            Node(child, box(1 + i), turn(0, at=(0, 2 * i, 0)))
            for i, child in enumerate(children)])

    def test_a_group_goes_before_the_groups_of_its_parts(self):
        units = [self.unit(f"unit{i}", 9 * i) for i in (1, 2, 3)]
        run = self.instancer(*units)(check_hierarchy=True, verbose=False)
        made = run.run([child for unit in units for child in unit.children] + units)
        self.assertEqual(self.names(made), ["unit1", "unit2", "unit3"])
        self.assertIs(made[2].children[0].mesh, units[0].children[0].mesh)
        # The parts of the two went with them: one of each is left, no group.
        self.assertEqual(run.last_run_summary["matched_groups"], 1)

    def test_a_group_goes_first_wherever_a_copy_of_its_part_stands(self):
        """A loose copy as shallow as the group went first by its name and turned the
        frame of the part, by which the group's own copy was laid after.
        Added: 2026-12-24"""
        baked = turn(40, (1, 2, 0))
        for held in (0, 1, None):
            loose = [Node(f"a{i}", box().edited(moved(box().points, baked))) for i in (1, 2)]
            units = [self.unit(f"unit{i}", 9 * i, ["body"]) for i in (1, 2)]
            bodies = [unit.children[0] for unit in units]
            cls = self.instancer(*loose, *units)
            self.scene.tied.update(bodies[held : held + 1] if held is not None else ())
            stood = [moved(body.mesh.points, body.rows) for body in bodies]
            cls(check_hierarchy=True, combine_non_instanced=False).run()
            for body, points in zip(bodies, stood):
                np.testing.assert_allclose(
                    moved(body.mesh.points, body.rows), points, atol=1e-6
                )
            self.assertIs(bodies[0].mesh, bodies[1].mesh)
            self.assertIs(loose[0].mesh, loose[1].mesh)
            self.assertEqual(loose[0].mesh is bodies[0].mesh, held is None)

    def test_what_a_group_was_shared_with_goes_along_with_its_part(self):
        """The part became an instance of a loose copy, and its own copy's was left alone.
        Added: 2026-12-24"""
        units = [self.unit(f"unit{i}", i) for i in (1, 2)]
        others = [self.unit(f"other{i}", i, ["body", "knob", "pin"]) for i in (1, 2)]
        loose = [Node(f"a{i}", box().edited(moved(box().points, turn(40)))) for i in (1, 2)]
        parts = [part for unit in (*units, *others) for part in unit.children]
        stood = [moved(part.mesh.points, part.rows) for part in parts]
        cls = self.instancer(*loose, *units, *others)
        self.scene.tied.update(loose)
        cls(check_hierarchy=True, combine_non_instanced=False).run()
        self.assertEqual(len({node.mesh for node in (*loose, *parts)}), 3)
        for part, points in zip(parts, stood):
            np.testing.assert_allclose(moved(part.mesh.points, part.rows), points, atol=1e-6)

    def test_a_prototype_gone_with_its_group_leaves_its_copies_one(self):
        # unit2 goes whole; the body it holds was the prototype of the loose ones.
        units = [self.unit("unit1"), self.unit("unit2", 9)]
        units[1].children[0].name = "a0"
        rack = Node("rack", children=self.copies("z", 2))
        run = self.instancer(*units, rack)(check_hierarchy=True, verbose=False)
        made = run.run()
        self.assertEqual(self.names(made), ["unit1", "unit2", "body", "z1", "z2"])
        self.assertEqual(len({id(n.mesh) for n in made[2:]}), 1)

    def test_a_group_that_holds_what_is_locked_stays(self):
        """A group is matched and shared whole. Fixed: 2026-12-24"""
        units = [self.unit(f"unit{i}", 9 * i) for i in (1, 2, 3)]
        for unit in units:
            knob = unit.children[1]
            knob.children = [Node("pin")]
            knob.children[0].parent = knob
        cls = self.instancer(*units)
        self.scene.locked.add(units[1].children[1].children[0])
        made = cls(check_hierarchy=True, combine_non_instanced=False).run(units)
        self.assertEqual(self.names(made), ["unit1", "unit3"])
        self.assertIs(self.scene.roots[1], units[1])

    def test_what_draws_nothing_is_no_copy(self):
        lights = [Node(f"light{i}") for i in range(3)]
        run = self.instancer(*lights)(check_hierarchy=True, combine_non_instanced=False)
        self.assertEqual(run.run(), [])
        self.assertEqual(self.scene.roots, lights)


class TestTheRest(_RunCase):
    def test_what_became_no_instance_is_merged(self):
        pair, odd = self.copies("a", 2), [Node("x", box(5)), Node("y", box(7))]
        cls = self.instancer(*pair, *odd)
        made = cls(combine_by_distance=False, combine_distance_threshold=3.0).run()
        self.assertEqual(self.names(made), ["a1", "a2", "merged"])
        self.assertEqual(self.scene.merged, [(["x", "y"], True, False, 3.0)])

    def test_small_copies_are_merged_where_anything_is(self):
        run = self.instancer(*self.copies("a", 2), triangles=12)(verbose=False)
        self.assertEqual(self.names(run.run()), ["merged"])
        self.assertEqual(run.last_run_summary["simple_groups"], 1)
        self.assertEqual(run.last_run_summary["details"][0]["reason"], "too_simple")
        for alone in ({"combine_non_instanced": False}, {"is_static": False}):
            run = self.instancer(*self.copies("a", 2), triangles=12)(**alone)
            self.assertEqual(self.names(run.run()), ["a1", "a2"], alone)
            self.assertEqual(self.scene.merged, [])

    def test_only_what_belongs_together_is_merged(self):
        """An object alone in its collection went into another collection's mesh.
        Fixed: 2026-12-26"""
        nodes = [Node(n, box(width)) for width, n in enumerate("uvwxyz", 3)]
        cls = self.instancer(*nodes)
        self.scene.places.update(zip(nodes, ("a", "b", "a", "b", "alone", "b")))
        made = cls().run()
        self.assertEqual([names for names, *_ in self.scene.merged], [["u", "w"], ["v", "x", "z"]])
        self.assertEqual(self.names(made), ["merged", "merged"])
        self.assertIn(nodes[4], self.scene.roots)

    def test_one_left_over_is_left(self):
        self.instancer(*self.copies("a", 2), Node("x", box(5)))().run()
        self.assertEqual(self.scene.merged, [])


class TestCombinedMeshes(_RunCase):
    """What a run asks of the host's reconstructor, and what it does with the answer."""

    def reconstructor(self, groups=()):
        test = self
        self.asked = []

        class Reconstructor(AssemblyReconstructorBase):
            def separate_combined_meshes(self, nodes):
                test.asked.append("separate")
                return nodes

            def reassemble_assemblies(self, nodes):
                test.asked.append("reassemble")
                return nodes

            def combine_reassembled_assemblies(self, nodes):
                test.asked.append("combine")
                self.combined_assemblies = [n for n in nodes if "unit" in n.name]
                return nodes

            def canonicalize_leaf_meshes(self, nodes):
                test.asked.append("canonicalize")
                return nodes

            def assembly_groups(self):
                return list(groups)

            def cleanup_empty_sources(self):
                test.asked.append("sources")

            def cleanup_empty_assembly_groups(self):
                test.asked.append("groups")

        return Reconstructor

    def test_an_assembly_is_a_unit_of_any_size(self):
        units = [*self.copies("unit", 2), Node("unit9", box(9))]
        loose = [*self.copies("a", 2, lambda: box(3)), Node("x", box(5))]
        cls = self.instancer(*units, *loose, triangles=12, reconstructor=self.reconstructor())
        run = cls(separate_combined=True, scale_tolerance=0.0, verbose=False)
        made = run.run([*units, *loose])
        # Small, and instanced; the odd one is not merged with the loose parts.
        self.assertEqual(self.names(made), ["unit1", "unit2", "merged"])
        self.assertEqual(self.scene.merged[0][0], ["a1", "a2", "x"])
        self.assertEqual(
            self.asked,
            ["separate", "reassemble", "combine", "canonicalize", "sources", "groups"],
        )

    def test_what_is_locked_is_taken_out_before_anything_is_separated(self):
        """The separation went through, and the first edit of the locked one ended the
        run. Fixed: 2026-12-24"""
        nodes = [*self.copies("a", 3), Node("camera", kind="camera")]
        given, base = [], self.reconstructor()

        class Reconstructor(base):
            def separate_combined_meshes(self, nodes):
                given.extend(nodes)
                return super().separate_combined_meshes(nodes)

        cls = self.instancer(*nodes, reconstructor=Reconstructor)
        self.scene.locked.update((nodes[1], nodes[3]))
        run = cls(separate_combined=True, combine_non_instanced=False)
        with self.assertLogs(run.logger, "WARNING") as said:
            made = run.run(nodes)
        self.assertEqual(self.names(given), ["a1", "a3"])
        self.assertEqual(self.names(made), ["a1", "a3"])
        self.assertEqual(len(said.output), 1)
        self.assertIn("a2", said.output[0])
        self.assertNotIn("camera", said.output[0])

    def test_assemblies_kept_as_groups_match_whole_then_part_by_part(self):
        def unit(name, last):
            return Node(name, children=[
                Node("body", box()), Node("lid", box(last), turn(0, at=(0, 4, 0))),
                Node("pin", box(last, 9), turn(0, at=(0, 5, 0)))])

        units = [unit("unit1", 2), unit("unit2", 2), unit("odd", 6)]
        cls = self.instancer(*units, reconstructor=self.reconstructor(units))
        run = cls(separate_combined=True, combine_assemblies=False, scale_tolerance=0.0,
                  verbose=False)
        made = run.run(list(units))
        self.assertNotIn("combine", self.asked)
        self.assertEqual(self.names(made), ["unit1", "unit2", "body", "body"])
        self.assertIs(units[2].children[0].mesh, units[0].children[0].mesh)
        # The odd lid and pin stand in an assembly: nothing to merge.
        self.assertEqual(self.scene.merged, [])


class TestTheCall(_RunCase):
    def test_a_run_is_one_step_and_shown(self):
        nodes = self.copies("a", 2)
        made = self.instancer(*nodes)().run()
        self.assertEqual(self.scene.steps, ["Auto Instance"])
        self.assertEqual(self.scene.revealed, [made])

    def test_run_once_is_the_run_in_one_call(self):
        nodes = [*self.copies("a", 2), Node("x", box(5))]
        cls = self.instancer(*nodes)
        made, summary = cls.run_once(
            nodes, return_summary=True, select=True, combine_non_instanced=False
        )
        self.assertEqual(self.names(made), ["a1", "a2"])
        self.assertEqual(self.scene.selected, made)
        self.assertEqual(self.scene.steps, ["Auto Instance"])
        self.assertEqual(summary["instances_created"], 1)
        self.assertIn("1", cls.format_summary(summary, len(made)))
        self.assertIsInstance(cls.run_once(nodes), list)

    def test_a_run_starts_its_count_again(self):
        run = self.instancer(*self.copies("a", 2))(combine_non_instanced=False)
        run.run()
        run.run([])
        self.assertEqual(run.last_run_summary, run.default_summary())

    def test_no_host_bound_changes_nothing(self):
        self.assertIsInstance(PureAutoInstancerHost(), AutoInstancerHost)
        self.assertEqual(AutoInstancerBase(separate_combined=True).run(["a", "b"]), [])


if __name__ == "__main__":
    unittest.main()
