#!/usr/bin/python
# coding=utf-8
"""The Shadow Rig's rules (``core_utils/engines/lighting/shadow_rig.py``) over a
scene of plain objects: which image a plane reads and what a new one may be
called, which images a scene writes and deletes, packing and unpacking, what a
Recalculate and an export do and say, and the order of a rebuild.
Added: 2026-12-24"""

import contextlib
import copy
import functools
import os
import shutil
import unittest
import unittest.mock

import numpy as np

from pythontk import (
    ExportContext,
    FileDependencies,
    ImgUtils,
    LoggingMixin,
    PendingFiles,
    SceneRecords,
    SceneStoreBase,
    ShadowAtlas,
    ShadowRecord,
    TempArtifacts,
    Workspace,
)
from pythontk.core_utils.engines.lighting.shadow_images import ShadowImages
from pythontk.core_utils.engines.lighting.shadow_rig import (
    PureShadowRigHost,
    ShadowRigBase,
    ShadowRigHost,
)
from pythontk.core_utils.engines.scene_export.export_snapshot import ExportSnapshot
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.scene_export.writer_record import WriterRecord

from conftest import BaseTestCase

PROJECTED, HORIZON = (ShadowAtlas.KINDS[kind] for kind in ("projected", "horizon"))


class Material:
    """What a plane is drawn with: the image it samples, and whether another
    file holds it. Two planes may wear one."""

    def __init__(self, image=None, held=False):
        self.image, self.held = image, held


class Mesh:
    """The quad a plane draws, which an instance of it shares."""

    def __init__(self):
        self.uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]


class Plane:
    """A plane of the fake scene: a name (not unique), its stamps, its mesh, its
    material and what the scene knows of it."""

    def __init__(self, name):
        self.name, self.stamps, self.mesh, self.material = name, {}, Mesh(), Material()
        self.lost = self.locked = None
        self.fixed = False
        self.live, self.previewed = True, False

    @property
    def image(self):
        return self.material.image

    @image.setter
    def image(self, image):
        self.material.image = image

    @property
    def uvs(self):
        return self.mesh.uvs

    def copied(self, name, instance=False):
        """A duplicate as a host makes one: it wears the same material, and an
        *instance* draws the same mesh."""
        twin = Plane(name)
        twin.stamps, twin.material = dict(self.stamps), self.material
        twin.mesh = self.mesh if instance else copy.deepcopy(self.mesh)
        return twin


class SceneHost(PureShadowRigHost):
    """A scene of :class:`Plane` with a texture folder (*folder*, ``None`` for
    a scene with no project), its *file* (``""`` while unsaved) and its records."""

    def __init__(self, folder, file=""):
        self.folder, self.file, self.scene = folder, file, []
        self.published = self.fails = None
        self.textures = []  # the images other objects wear
        self.released, self.calls = [], []

        class Records(SceneStoreBase):
            texts = {}

            @classmethod
            def read(cls, scope, key):
                return cls.texts.get((scope, key))

            @classmethod
            def write(cls, scope, key, text):
                cls.texts[scope, key] = text

            @classmethod
            def values(cls, scope):
                return {key: text for (at, key), text in cls.texts.items() if at is scope}

            @classmethod
            def scene_path(cls):
                return self.file

            @classmethod
            def records(cls):
                return ShadowRigBase.RECORDS

        self.records = Records

    def save(self, file):
        """Save the scene to *file*, as a host's save hook has its records."""
        with open(file, "w") as f:
            f.write("a scene")
        was = self.records.project_root()
        self.records.respell_for_write(file, was, not self.file, self.file)
        PendingFiles.session().saving(file, self.file)
        self.file = file
        self.folder = f"{os.path.dirname(os.path.dirname(file))}/textures"

    def undone(self):
        """A block whose changes to the scene are undone at its end; what it
        wrote to disk stays."""

        @contextlib.contextmanager
        def block():
            planes, texts = list(self.scene), dict(self.records.texts)
            was = copy.deepcopy([(p.name, p.stamps, p.material, p.mesh) for p in planes])
            yield
            self.scene[:], self.records.texts = planes, texts
            for plane, (name, stamps, material, mesh) in zip(planes, was):
                plane.name, plane.stamps, plane.material, plane.mesh = name, stamps, material, mesh

        return block()

    def planes(self, nodes=None):
        return [p for p in self.scene if not nodes or p in nodes]

    def rig(self, plane):
        if plane.lost:
            raise ValueError(plane.lost)
        return Rig(plane)

    def create(self, targets, source_name=None, name_base=None, **options):
        """Builds a rig as a host does: named after *name_base*, or its target,
        and taken back whole when it *fails*."""
        self.calls.append(("create", list(targets), source_name, name_base, options))
        kind, before = options.get("rig_type", "projected"), list(self.scene)
        try:
            rig = Rig.build(f"{name_base or targets[0]}_shadow", rig_type=kind)
            if self.fails:
                raise self.fails
        except Exception:
            doomed = [path for p in self.scene if p not in before for path in Rig._maps(p)]
            self.scene[:] = before
            Rig.delete_orphaned_textures(doomed)
            raise
        Rig.refresh_export_metadata()
        return rig

    def delete(self, plane):
        self.calls.append(("delete", plane.name))
        self.scene.remove(plane)

    def set_aside(self, plane):
        name, plane.name = plane.name, f"aside_{plane.name}"
        return plane, lambda: setattr(plane, "name", name)

    def rename(self, plane, name):
        plane.name = name
        return plane

    def name(self, plane):
        return plane.name

    def key(self, plane):
        return id(plane)

    def locked(self, plane):
        return plane.locked

    def fixed(self, plane):
        return plane.fixed

    def is_live(self, plane):
        return plane.live

    def read(self, plane, name, default=None):
        return plane.stamps.get(name, default)

    def stamp(self, plane, values):
        plane.stamps.update(values)

    def record(self, plane, ctx):
        read = Rig._stamps(plane)
        horizon = {"texture": read(HORIZON.texture, "")}
        if "horizon" in ShadowAtlas.sampled(read):
            horizon["rect"], horizon["texture"] = HORIZON.rect_of(read), HORIZON.atlas_of(read)
        drawn = {
            "horizon": horizon if horizon["texture"] else {},
            "silhouette": ShadowRecord.silhouette(
                Rig._plane_texture_path(plane) or "", False, PROJECTED.atlas_of(read)
            ),
        }
        return {"name": plane.name, **{key: block for key, block in drawn.items() if block}}

    def borrows(self, plane):
        others = [p for p in self.scene if p is not plane]
        shared = any(p.material is plane.material or p.mesh is plane.mesh for p in others)
        return not plane.locked and (plane.material.held or shared)

    def give_own(self, plane):
        self.calls.append(("give own", plane.name))
        plane.material, plane.mesh = Material(plane.image), copy.deepcopy(plane.mesh)

    def other_images(self):
        return list(self.textures)

    def store(self):
        return self.records

    def texture_dir(self):
        if self.folder is None:
            raise ValueError("the scene has no project; save it")
        return self.folder

    def release_map(self, path):
        self.released.append(path)

    def bound_map(self, plane):
        return plane.image

    def show_map(self, plane, image):
        plane.image = image

    def remap_uvs(self, plane, remap):
        plane.mesh.uvs = [remap(uv) for uv in plane.uvs]

    def publish(self, spec, record, taken_back=()):
        self.published, self.taken_back = (spec, record), list(taken_back)
        return "json" if record else None

    def previewed(self, plane):
        return plane.previewed

    def preview(self, plane):
        self.calls.append(("preview", plane.name))
        raise ValueError("no viewport here")


class Rig(ShadowRigBase, LoggingMixin):
    """A rig whose images are one shade each: :attr:`shades`' for its plane, by
    name, else :attr:`shade`."""

    shade, shades = 200, {}
    moved, bearing, frame = False, ((0.0, -1.0, 0.0), 10.0), np.eye(4)
    #: The target, a tetrahedron.
    POINTS = [(0, 0, 0), (1, 0, 0), (0, 1, 1), (0, 0, 1)]

    def __init__(self, plane):
        super().__init__()
        self.shadow_plane = plane
        self._name_base = plane.name.removesuffix("_shadow")
        self.texture_path = self._plane_texture_path(plane)
        self.horizon_path = self._plane_horizon_path(plane)
        self.targets, self.light = [plane.name.split("_")[0]], "lamp"
        self.ground_height, self.rig_type = 0.5, self.plane_type(plane)

    @classmethod
    def build(cls, name, width=16, rig_type="projected"):
        plane = Plane(name)
        cls.HOST.scene.append(plane)
        path = cls._free_path(PROJECTED.file_name(name.removesuffix(PROJECTED.suffix)), owners=[plane])
        plane.stamps[ShadowRecord.TYPE] = rig_type
        plane.image = path
        rig = cls(plane)
        rig.create_silhouette_texture(width, path=path)
        rig.bake_horizon()
        return rig

    def _write(self, path, width):
        shade = self.shades.get(self.shadow_plane.name, self.shade)
        pixels = np.full((width, width, 4), shade, np.uint8)
        self._save_map(path, pixels, "map", [self.shadow_plane])

    def create_silhouette_texture(self, size, *, recursive=True, path=None, refit=True):
        self.HOST.calls.append(("draw", self.shadow_plane.name, size, recursive, refit))
        self._write(path, size)
        self.HOST.stamp(
            self.shadow_plane, dict(zip(ShadowRecord.BEARING, self.bearing[0]))
        )
        self.HOST.stamp(self.shadow_plane, {ShadowRecord.DISTANCE: self.bearing[1]})

    def _baked_map(self, size=None, spans=None, only_if_changed=False):
        name = self.shadow_plane.name
        self.HOST.calls.append(("bake", name, size, spans, only_if_changed))
        return super()._baked_map(size or 8, spans or 1, only_if_changed)

    def _gather_world_meshes(self, recursive):
        points = np.array(self.POINTS, dtype=float)
        return [(points, np.array([(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]))]

    def _horizon_space(self):
        return {"frame": self.frame, "contact": (0, 0, 0), "ground": 0.0, "up": 1}

    def _layout(self):
        return ""

    def _layout_moved(self):
        return self.moved

    def _refit_layout(self):
        self.HOST.calls.append(("refit", self.shadow_plane.name))

    def _source_bearing(self):
        return self.bearing


class ShadowSceneCase(BaseTestCase):
    """A test over a fake scene whose images are in a folder of its own."""

    def setUp(self):
        super().setUp()
        store = TempArtifacts("test_shadow_rig_base", policy="scoped")
        self.addCleanup(store.cleanup)
        self._another_session()
        self.folder = store.dir_path().replace("\\", "/")
        self.host = Rig.HOST = SceneHost(self.folder)
        Rig.bearing, Rig.moved = ((0.0, -1.0, 0.0), 10.0), False
        Rig.shade, Rig.shades = 200, {}
        Rig._auto_on = False
        self.addCleanup(WriterRecord._session.clear)

    def _another_session(self):
        """Go on in another process: this one's memory is its own."""
        pending = PendingFiles._session = PendingFiles()
        WriterRecord._session = {}
        self.addCleanup(pending.settle)

    def _path(self, name):
        return f"{self.folder}/{name}"

    def _rigs(self, *names, **options):
        planes = [Rig.build(name, **options).shadow_plane for name in names]
        self.host.calls.clear()
        return planes

    def _calls(self, kind):
        return [call[1:] for call in self.host.calls if call[0] == kind]

    def _open(self, project, name=None, planes=()):
        """A scene of *project* in which *planes* stand, saved as *name*; the one
        open before is closed as it stood on disk."""
        PendingFiles.session().discard()
        root = f"{self.folder}/{project}"
        if not os.path.isdir(root):
            for folder in ("textures", "scenes"):
                os.makedirs(f"{root}/{folder}")
            Workspace.create(root, {"sourceImages": "textures"})
        self.host = Rig.HOST = SceneHost(f"{root}/textures")
        if name:
            self.host.save(f"{root}/scenes/{name}")
        self.host.scene.extend(planes)
        return self.host

    def _files(self):
        """What every image on disk holds, by its path."""
        out = {}
        for where, _, names in os.walk(self.folder):
            for name in (n for n in names if n.endswith(".png")):
                path = os.path.join(where, name)
                with open(path, "rb") as f:
                    out[os.path.relpath(path, self.folder).replace("\\", "/")] = f.read()
        return out

    def _drawn(self, packed=True, name="v1.ma"):
        """Two horizon rigs drawn in a scene of the project ``First``, saved
        where it has a *name*."""
        self._open("First", name)
        planes = self._rigs("Box_shadow", "Crate_shadow", rig_type="horizon")
        if packed:
            Rig.pack_atlas()
        if name:
            self.host.save(self.host.file)
        return planes


class TestShadowRigBase(ShadowSceneCase):
    # ---------------------------------------------------------------- the seam
    def test_the_pure_host_is_a_host_and_does_nothing(self):
        self.assertIsInstance(PureShadowRigHost(), ShadowRigHost)
        self.assertIsInstance(ShadowRigBase.HOST, PureShadowRigHost)
        self.assertEqual(ShadowRigBase.pack_atlas(), {})
        self.assertEqual(ShadowRigBase.unpack_atlas(), [])
        self.assertEqual(ShadowRigBase.refresh_silhouette(), [])
        self.assertIsNone(ShadowRigBase.export_record(ExportContext()))
        self.assertIsNone(ShadowRigBase.refresh_export_metadata())

    # ------------------------------------------------------------------ images
    def test_a_new_image_never_takes_a_name_in_use(self):
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        with open(self._path("Old_shadow.png"), "wb") as f:
            f.write(b"another scene's")
        def free(name, owners=()):
            return Rig._free_path(name, owners)
        self.assertEqual(free("New_shadow.png"), self._path("New_shadow.png"))
        self.assertEqual(free("Old_shadow.png"), self._path("Old_1_shadow.png"))
        self.assertEqual(free("Box_shadow.png"), self._path("Box_1_shadow.png"))
        self.assertEqual(free("Box_shadow.png", [None, box]), self._path("Box_shadow.png"))
        self.assertEqual(free("Box_shadow.png", [crate]), self._path("Crate_shadow.png"), "over its own")

    def test_only_an_image_no_plane_uses_is_deleted(self):
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        used = [*Rig._maps(box), *Rig._maps(crate)]
        self.host.scene.remove(crate)
        gone = Rig.delete_orphaned_textures([*used, None, self._path("missing.png")])
        self.assertEqual(gone, used[2:])
        self.assertTrue(all(map(os.path.exists, used[:2])))

    def test_a_map_is_baked_again_only_when_what_it_shows_changed(self):
        (box,) = self._rigs("ns:Box_shadow")
        path = Rig._plane_horizon_path(box)
        self.assertIn(os.path.basename(path), os.listdir(self.folder), "a file of its own")
        written = os.stat(path).st_mtime_ns
        self.assertEqual(Rig.bake_horizon_maps(), [])
        self.assertEqual(os.stat(path).st_mtime_ns, written, "nothing changed: not written")
        box.stamps[ShadowRecord.HORIZON_KEY] = "of another shape"
        self.assertEqual(Rig.bake_horizon_maps(missing_only=True), [])
        self.assertEqual(Rig.bake_horizon_maps(), [box])
        self.assertEqual(Rig._plane_horizon_path(box), path, "over its own map")
        self.assertEqual(self.host.read_png(path).shape, (8, 8 * 3, 4))

    def test_a_map_written_over_since_is_baked_again_in_another_file(self):
        (box,) = self._rigs("Box_shadow")
        path = Rig._plane_horizon_path(box)
        with open(path, "wb") as f:
            f.write(b"another scene's")
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.bake_horizon_maps(), [box])
        self.assertIn(f"changed since: {path}. This scene reads its own", said.output[0])
        self.assertEqual(Rig._plane_horizon_path(box), self._path("Box_1_horizon.png"))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"another scene's")

    # ------------------------------------------------------------------- atlas
    def test_planes_of_one_name_pack_a_tile_each_and_unpack(self):
        planes = self._rigs("Box_shadow", "Box_shadow", "Air_shadow")
        whole, own = planes[0].uvs, [p.image for p in planes]
        packed = Rig.pack_atlas()
        self.assertEqual(packed, {"projected": self._path("shadow_atlas_projected.png")})
        self.assertEqual({p.image for p in planes}, set(packed.values()))
        rects = [tuple(PROJECTED.rect_of(Rig._stamps(p))) for p in planes]
        self.assertEqual(len(set(rects)), 3)
        self.assertEqual(PROJECTED.pixels_of(Rig._stamps(planes[2]))[2], 0, "by name")
        self.assertEqual([p.uvs for p in planes], [list(ShadowAtlas.uv_corners(r)) for r in rects])
        self.assertEqual([Rig._plane_texture_path(p) for p in planes], own)

        self.assertEqual(Rig.unpack_atlas([planes[0]]), [planes[0]])
        self.assertEqual((planes[0].uvs, planes[0].image), (whole, own[0]))
        self.assertEqual(self.host.released, [], "two still sample it")
        self.assertEqual(Rig.unpack_atlas(), planes[1:])
        self.assertFalse(os.path.exists(packed["projected"]))
        self.assertEqual(self.host.released, [packed["projected"]])

    def test_a_plane_whose_tile_is_gone_leaves_the_atlas(self):
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        atlas = Rig.pack_atlas()["projected"]
        own = Rig._plane_texture_path(box)
        os.remove(own)
        with self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.pack_atlas([crate])
        self.assertIn("Box_shadow: its silhouette PNG", said.output[0])
        self.assertFalse(Rig.plane_is_atlased(box))
        self.assertEqual(box.image, own)
        os.remove(Rig._plane_texture_path(crate))
        self.assertEqual(Rig.pack_atlas([crate]), {})
        self.assertFalse(os.path.exists(atlas))
        self.assertEqual(self.host.released, [atlas])

    def test_another_scenes_atlas_is_left_alone(self):
        with open(self._path("shadow_atlas_projected.png"), "wb") as f:
            f.write(b"another scene's")
        self._rigs("Box_shadow")
        self.assertEqual(
            Rig.pack_atlas(), {"projected": self._path("shadow_atlas_1_projected.png")}
        )
        Rig.unpack_atlas()
        self.assertTrue(os.path.exists(self._path("shadow_atlas_projected.png")))

    def test_the_atlases_of_another_file_are_left_as_they_are(self):
        """A referenced or linked rig samples the atlas its own file packed.
        Bug: an unpack here deleted both of that file's atlases, and packing one
        local rig wrote both again with its tile in them. Fixed: 2026-12-24"""
        held = self._rigs("Box_shadow", "Crate_shadow", rig_type="horizon")
        theirs = Rig.pack_atlas()
        for plane in held:
            plane.locked = ("linked", "library file")
        before = {path: self.host.read_png(path).tobytes() for path in theirs.values()}
        stamps = [dict(plane.stamps) for plane in held]
        (local,) = self._rigs("Local_shadow", rig_type="horizon")
        self.assertEqual(Rig.unpack_atlas(), [])
        self.assertEqual(Rig.own_planes(), [local])
        ours = Rig.pack_atlas()
        self.assertEqual(
            ours, {kind: path.replace("atlas_", "atlas_1_") for kind, path in theirs.items()}
        )
        self.assertEqual(self.host.read_png(ours["projected"]).shape[:2], (16, 16), "its tile")
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.unpack_atlas([held[0], local]), [local])
        self.assertIn(
            "Box_shadow: it is linked, so it is not unpacked here; do that in its library file.",
            said.output[0],
        )
        self.assertEqual([os.path.exists(path) for path in ours.values()], [False, False])
        with self.assertLogs(Rig.logger, "WARNING"):
            self.assertEqual(Rig.pack_atlas(held), {}, "nothing of this file's")
        self.assertEqual(
            {path: self.host.read_png(path).tobytes() for path in theirs.values()}, before
        )
        self.assertEqual([plane.stamps for plane in held], stamps)
        for path in theirs.values():  # gone from disk, its name is still theirs
            os.remove(path)
        self.assertEqual(Rig.pack_atlas(), ours)

    def test_a_copy_of_another_files_rig_packs_an_atlas_of_its_own(self):
        """Duplicated here, a referenced plane keeps the stamps it had there."""
        (held,) = self._rigs("Box_shadow")
        theirs = Rig.pack_atlas()["projected"]
        held.locked, held.material.held = ("referenced", "source file"), True

        def duplicated(name):
            twin = held.copied(name)
            self.host.scene.insert(0, twin)
            return twin

        twin = duplicated("Box_shadow1")
        ours = Rig.pack_atlas()["projected"]
        self.assertEqual((ours, twin.image), (theirs.replace("atlas_", "atlas_1_"),) * 2)
        other = duplicated("Box_shadow2")
        self.assertEqual(Rig.pack_atlas(), {"projected": ours}, "the one it has")
        self.assertEqual(Rig.unpack_atlas(), [other, twin])
        self.assertEqual((os.path.exists(ours), os.path.exists(theirs)), (False, True))

    def test_an_atlas_is_never_a_planes_own_image(self):
        """Bug: a host that shows no missing image left the material on the
        atlas when a pack dropped the plane, and the Recalculate the warning
        asks for drew one silhouette over all of them. Fixed: 2026-12-24"""
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        atlas = Rig.pack_atlas()["projected"]
        own = Rig._plane_texture_path(box)
        os.remove(own)
        with self.assertLogs(Rig.logger, "WARNING"):
            Rig.pack_atlas()
        box.image = atlas
        kept = self.host.read_png(atlas).tobytes()
        self.assertEqual(Rig._plane_texture_path(box), own)
        Rig.refresh_silhouette([box])
        self.assertEqual((box.image, os.path.exists(own)), (own, True))
        self.assertEqual(self.host.read_png(atlas).tobytes(), kept)
        crate.stamps.update({PROJECTED.texture: "", PROJECTED.atlas: ""})
        crate.image = atlas.replace(".png", "_2.PNG")
        self.assertIsNone(Rig._plane_texture_path(crate), "no name is stamped")
        crate.image = self._path("shadow_atlas_projected_shadow.png")
        self.assertEqual(Rig._plane_texture_path(crate), crate.image, "a rig's")

    # ------------------------------------------------- whose an image is to write
    def _held(self, planes, how=("referenced", "source file")):
        for plane in planes:
            plane.locked, plane.material.held = how, True
        return planes

    def _copies(self, planes, held_left=True):
        twins = [plane.copied(plane.name) for plane in self._held(planes)]
        self._open("First", "shot.ma", [*(planes if held_left else ()), *twins])
        return twins

    #: How a scene comes to hold rigs whose images it did not write, handed the
    #: planes as the scene that drew them left them; answers its planes.
    _STRANGE = {
        "saved as v2": lambda t, planes: t.host.save(f"{t.folder}/First/scenes/v2.ma"),
        "saved into another project": lambda t, planes: (
            t._open("Second"),
            t._again(planes, f"{t.folder}/Second/scenes/v1.ma"),
        ),
        "released, with no record": lambda t, planes: (
            t.host.records.texts.clear(),
            WriterRecord._session.clear(),
        ),
        "imported in an unsaved scene": lambda t, planes: t._open("First", None, planes),
        "referenced": lambda t, planes: t._open("First", "shot.ma", t._held(planes)),
        "referenced in another project": lambda t, planes: t._open(
            "Second", "shot.ma", t._held(planes)
        ),
        "a copy of a referenced one": lambda t, planes: t._copies(planes),
        "a copy whose source is gone": lambda t, planes: t._copies(planes, held_left=False),
    }
    #: What is done to them, handed the planes.
    _ACTS = {
        "recalculate": lambda t, planes: Rig.refresh_silhouette(planes),
        "recalculate one": lambda t, planes: Rig.refresh_silhouette(planes[:1]),
        "bake": lambda t, planes: Rig(planes[0]).bake_horizon(4),
        "pack": lambda t, planes: Rig.pack_atlas(),
        "unpack": lambda t, planes: Rig.unpack_atlas(),
        "unpack one": lambda t, planes: Rig.unpack_atlas(planes[:1]),
        "rebuild": lambda t, planes: Rig._rebuild(planes[0], None, None),
        "delete": lambda t, planes: t._deleted_with_images(planes[0]),
        "export": lambda t, planes: Rig.export_record(ExportContext()),
    }

    def _again(self, planes, file):
        """The scene that drew *planes*, its records along, saved as *file*."""
        first, self.host = self.host, self.first
        self.host.scene[:] = planes
        self.host.save(file)
        Rig.HOST = self.host
        del first

    def _each(self, check, origins, acts=(), whole=()):
        """Hand *check* ``(planes, act, its name)`` for every act of *acts* (all of
        them when empty) on packed planes of every origin of *origins*, and those of
        *whole* on planes that are not, each over files of its own."""
        was, number = self.folder, 0
        for origin, arrive in origins.items():
            for name in acts or self._ACTS:
                act = self._ACTS[name]
                for pack in (True, False) if name in whole else (True,):
                    number += 1
                    self.folder = f"{was}/{number}"
                    WriterRecord._session.clear()
                    planes = self._drawn(pack)
                    self.first = self.host
                    came = arrive(self, planes)
                    planes = came if isinstance(came, list) else planes
                    for plane in planes:  # its target changed since its map was baked
                        plane.stamps[ShadowRecord.HORIZON_KEY] = "of another shape"
                    with self.subTest(origin, act=name, packed=pack):
                        with self.assertLogs(Rig.logger, "INFO"):
                            Rig.logger.info("a line at least")
                            check(planes, functools.partial(act, self), name)
                    Rig.shade = 200
        self.folder = was

    def _assert_all_shown(self):
        """Every image a plane of the scene reads is on disk, those of a plane in
        one folder."""
        for plane in self.host.planes():
            paths = {plane.image, *Rig._reads(plane).values()}
            self.assertEqual([p for p in paths if not os.path.isfile(p)], [])
            self.assertEqual(len({os.path.dirname(p) for p in paths}), 1, paths)

    def test_a_scene_writes_over_and_deletes_only_images_it_wrote(self):
        """Bug: Recalculate drew over the images of a referenced file, of the
        scene_v1 a scene_v2 was saved from and of a file imported from, and a
        delete or an Unpack in one project removed them. Fixed: 2026-12-24"""

        def check(planes, act, name):
            before, Rig.shade = self._files(), 90
            packed = [Rig.plane_is_atlased(plane) for plane in planes]
            act(planes)
            after = self._files()
            self.assertEqual({k: after.get(k) for k in before}, before)
            self._assert_all_shown()
            if name == "export":
                self.assertEqual(after, before, "drawn for the file alone")
            if name in ("recalculate", "bake"):
                self.assertGreater(len(after), len(before), "drawn in a file of its own")
                self.assertEqual([Rig.plane_is_atlased(p) for p in planes], packed)
                for again in (90, 120):
                    Rig.shade = again
                    act(planes)
                self.assertEqual(sorted(self._files()), sorted(after), "the same files")

        self._each(check, self._STRANGE, whole=("recalculate", "delete"))

    def test_every_image_written_ends_as_its_kind_does(self):
        """Bug: ``Box_horizon_1.png``, which an engine took for a picture.
        Fixed: 2026-12-26"""
        ends = {
            PROJECTED.texture: "_shadow.png",
            PROJECTED.atlas: "_projected.png",
            HORIZON.texture: "_horizon.png",
            HORIZON.atlas: "_horizon.png",
        }

        def check(planes, act, _name):
            before = self._files()
            act(planes)
            self.host.save(f"{self.folder}/First/scenes/v9.ma")
            Rig.refresh_silhouette()  # again as another scene's
            new = [os.path.basename(path) for path in self._files().keys() - before.keys()]
            self.assertEqual([n for n in new if not n.endswith(tuple(ends.values()))], [])
            for plane in self.host.planes():
                reads = Rig._reads(plane)
                wrong = {k: v for k, v in reads.items() if not v.endswith(ends[k])}
                self.assertEqual(wrong, {})

        names = ("saved as v2", "referenced", "referenced in another project", "a copy of a referenced one")
        origins = {name: self._STRANGE[name] for name in names}
        self._each(check, origins, ("recalculate", "pack", "rebuild", "export"))

    def test_a_scene_goes_on_drawing_over_what_it_wrote(self):
        """The same scene, its file renamed or moved with its project.
        Added: 2026-12-24"""

        def renamed(t, planes):
            os.rename(t.host.file, f"{t.folder}/First/scenes/room.ma")
            t.host.file = f"{t.folder}/First/scenes/room.ma"

        def moved(t, planes):
            os.rename(f"{t.folder}/First", f"{t.folder}/Moved")
            t.host.file = f"{t.folder}/Moved/scenes/v1.ma"
            t.host.folder = f"{t.folder}/Moved/textures"
            for plane in planes:
                plane.image = plane.image.replace("/First/", "/Moved/")

        def back(t, planes):
            t.host.save(f"{t.folder}/First/scenes/v2.ma")
            t.host.file = f"{t.folder}/First/scenes/v1.ma"  # v1 opened again

        def check(planes, act, name):
            before, Rig.shade = self._files(), 90
            act(planes)
            after = self._files()
            self.assertLessEqual(after.keys(), before.keys())
            self._assert_all_shown()
            if name in ("recalculate", "rebuild"):
                self.assertEqual(after.keys(), before.keys())
                self.assertNotEqual(after, before)

        origins = {"renamed": renamed, "moved with its project": moved, "opened again": back}
        self._each(check, origins)

    def test_an_unsaved_scene_draws_over_its_own_and_no_other_unsaved_one(self):
        """Two unsaved scenes of one project, and the first save of one.
        Added: 2026-12-24"""
        planes = self._drawn(name=None)
        before = self._files()
        first = self.host
        Rig.refresh_silhouette()
        self.assertEqual(sorted(self._files()), sorted(before))
        session = PendingFiles._session, WriterRecord._session
        self._another_session()
        self._open("First", None)
        (other,) = self._rigs("Box_shadow", rig_type="horizon")
        self.assertEqual(os.path.basename(other.image), "Box_1_shadow.png")
        Rig.shade = 90
        Rig.refresh_silhouette()
        both, theirs = self._files(), self._files().items() - before.items()
        self.assertEqual({k: both[k] for k in before}, before)
        self.assertEqual({os.path.basename(k) for k, _ in theirs}, {"Box_1_shadow.png", "Box_1_horizon.png"})
        self.host = Rig.HOST = first
        PendingFiles._session, WriterRecord._session = session
        first.save(f"{self.folder}/First/scenes/v1.ma")
        Rig.refresh_silhouette(planes)
        self.assertEqual(sorted(self._files()), sorted(both), "still its own")

    def test_an_undo_leaves_no_growing_pile_of_images(self):
        """An undo takes the redraw back, and the record of it, never the files.
        Added: 2026-12-24"""

        def check(planes, act, _name):
            before = self._files()
            with self.host.undone():
                act(planes)
            self._assert_all_shown()
            once = self._files()
            for _again in range(2):
                with self.host.undone():
                    act(planes)
                self._assert_all_shown()
            act(planes)
            self._assert_all_shown()
            self.assertEqual(sorted(self._files()), sorted(once))
            self.assertEqual({k: once.get(k) for k in before}, before)

        names = ("saved as v2", "referenced", "imported in an unsaved scene")
        origins = {name: self._STRANGE[name] for name in names}
        self._each(check, origins, ("recalculate", "pack", "rebuild"))

    def test_a_line_of_scene_versions_counts_its_images(self):
        """Each version's first redraw writes images of its own. Added: 2026-12-24"""
        (box, _crate) = self._drawn(packed=False)
        for version, number in (("v2", 1), ("v3", 2), ("v4", 3)):
            self.host.save(f"{self.folder}/First/scenes/{version}.ma")
            Rig.refresh_silhouette()
            names = {os.path.basename(path) for path in Rig._maps(box)}
            self.assertEqual(names, {f"Box_{number}_shadow.png", f"Box_{number}_horizon.png"})

    def test_the_first_redraw_names_the_images_it_leaves_once(self):
        """A scene of a released version has no record. Added: 2026-12-24"""
        planes = self._drawn(packed=False)
        self._STRANGE["released, with no record"](self, planes)
        with self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.refresh_silhouette()
        (line,) = said.output
        self.assertIn("not written by this scene or changed since: ", line)
        self.assertIn("This scene reads its own copies: ", line)
        for name in ("Box_shadow", "Box_horizon", "Crate_shadow", "Crate_horizon"):
            self.assertIn(f"/{name}.png", line)
            self.assertIn(f"/{name.replace('_', '_1_')}.png", line)
        with self.assertNoLogs(Rig.logger, "WARNING"):
            Rig.refresh_silhouette()

    def test_an_image_is_the_scenes_own_by_its_record_and_its_folder(self):
        """And by what it holds. Added: 2026-12-24"""
        box, _crate = self._drawn(packed=False)
        own, path = ShadowImages(Rig).mine, Rig._plane_texture_path(box)
        self.assertTrue(own(path) and own(path.upper() if os.name == "nt" else path))
        self.assertTrue(own(path.replace("/textures/", "/scenes/../textures/")))
        copied = shutil.copyfile(path, f"{self.folder}/First/Box_shadow.png")
        self.assertFalse(own(copied), "one of the name and content in another folder")
        self.assertFalse(own(path.replace("Box", "Other")))
        self.host.folder = None  # no project to keep one in
        self.assertFalse(ShadowImages(Rig).mine(path))

    def test_an_image_reached_through_a_link_is_the_same_image(self):
        """A project opened through a link to it. Added: 2026-12-24"""
        box, _crate = self._drawn(packed=False)
        path, link = Rig._plane_texture_path(box), f"{self.folder}/Link"
        if os.name == "nt":  # a junction: a symbolic link takes a privilege
            import _winapi

            _winapi.CreateJunction(f"{self.folder}/First", link)
        else:
            os.symlink(f"{self.folder}/First", link, target_is_directory=True)
        self.host.folder = f"{link}/textures"
        self.assertTrue(ShadowImages(Rig).may_write(path, [box]))
        before = sorted(os.listdir(self.host.folder))
        Rig.refresh_silhouette()
        self.assertEqual(sorted(os.listdir(self.host.folder)), before)

    def test_an_image_taken_in_is_a_copy_under_a_free_name(self):
        box, crate = self._drawn()
        whole = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        self._open("Second", "shot.ma", [box, crate])
        here = self.host.folder
        with open(f"{here}/Box_shadow.png", "wb") as f:
            f.write(b"another scene's")
        Rig.pack_atlas()
        self.assertEqual(Rig._plane_texture_path(box), f"{here}/Box_1_shadow.png")
        self.assertEqual(Rig._plane_horizon_path(box), f"{here}/Box_horizon.png")
        self.assertEqual(Rig._plane_texture_path(crate), f"{here}/Crate_shadow.png")
        copy, source = (
            self.host.read_png(self._path(f"{project}/textures/{name}.png")).tobytes()
            for project, name in (("Second", "Box_1_shadow"), ("First", "Box_shadow"))
        )
        self.assertEqual(copy, source)
        self.assertEqual(self._files()["Second/textures/Box_shadow.png"], b"another scene's")
        Rig.unpack_atlas()
        self.assertEqual((box.uvs, box.image), (whole, f"{here}/Box_1_shadow.png"))

    def test_two_planes_of_one_image_still_share_it_once_it_is_taken_in(self):
        box, _crate = self._drawn()
        self._open("Second", "shot.ma", [box, box.copied("Box_shadow1")])
        Rig.pack_atlas()
        self.assertEqual(
            sorted(os.listdir(self.host.folder)),
            ["Box_horizon.png", "Box_shadow.png", *sorted(Rig.ATLAS_BASENAMES.values())],
        )

    def test_a_held_plane_and_a_copy_of_it_are_each_drawn_apart(self):
        """The copy wears the held plane's material until one of them changes.
        Added: 2026-12-24"""
        for first in (0, 1):
            for packed in (True, False):
                with self.subTest(first=first, packed=packed):
                    was, self.folder = self.folder, f"{self.folder}/{first}{packed}"
                    held, _crate = self._drawn(packed)
                    (twin, _other) = self._copies([held, _crate])
                    pair = (held, twin) if first == 0 else (twin, held)
                    shown = pair[1].image
                    Rig.shade = 90
                    Rig.refresh_silhouette([pair[0]])
                    self.assertEqual(pair[1].image, shown, "left as it was")
                    self.assertNotEqual(pair[0].image, shown)
                    Rig.shade = 120
                    Rig.refresh_silhouette([pair[1]])
                    shades = [
                        int(self.host.read_png(Rig._plane_texture_path(p))[8, 8, 3]) for p in pair
                    ]
                    self.assertEqual(shades, [90, 120])
                    self.assertEqual(held.uvs, twin.uvs, "each its tile, where it was")
                    self._assert_all_shown()
                    self.folder, Rig.shade = was, 200

    def test_a_plane_nothing_here_can_change_is_left_and_said_once(self):
        """Linked, with no override, or in a locked reference. Added: 2026-12-24"""
        planes = self._drawn()
        self._open("First", "shot.ma", self._held(planes, ("linked", "library file")))
        planes[0].fixed = True
        before, stamps = self._files(), dict(planes[0].stamps)
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.refresh_silhouette(), [planes[1]])
        self.assertIn(
            "Box_shadow: it is linked and cannot be changed here, so its silhouette stays "
            "as it is. Recalculate it in its library file.",
            said.output[0],
        )
        after = self._files()
        self.assertEqual({k: after[k] for k in before}, before)
        self.assertEqual(planes[0].stamps, stamps)
        with self.assertNoLogs(Rig.logger, "WARNING"):
            Rig.refresh_silhouette()

    def test_an_image_gone_with_its_project_is_drawn_in_this_one(self):
        """A project renamed on disk, its absolute paths left behind."""
        self._open("First", "v1.ma")
        box, crate = self._rigs("Box_shadow", "Crate_shadow", width=32)
        Rig.pack_atlas()
        here = self._open("Second", "shot.ma", [box, crate]).folder
        shutil.rmtree(f"{self.folder}/First")
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.pack_atlas([box]), {})
        self.assertIn("Box_shadow: its silhouette PNG is missing", said.output[0])
        self.assertIn("Crate_shadow: its silhouette PNG is missing", said.output[1])
        self.assertEqual(Rig.refresh_silhouette(), [box, crate])
        self.assertFalse(os.path.exists(f"{self.folder}/First"))
        self.assertEqual({os.path.dirname(p) for p in Rig._maps(box)}, {here})
        self.assertTrue(all(map(os.path.isfile, [box.image, crate.image])))

    def test_a_scene_with_no_project_says_so_and_writes_nothing(self):
        """An imported rig in a scene not saved yet. Added: 2026-12-24"""
        box, crate = self._drawn()
        before, atlas = self._files(), box.image
        self._open("First", None, [box, crate]).folder = None
        for act in (Rig.pack_atlas, Rig.refresh_silhouette):
            with self.assertLogs(Rig.logger, "WARNING") as said:
                self.assertFalse(act())
            self.assertIn("the scene has no project; save it", said.output[0])
        self.assertEqual((self._files(), box.image), (before, atlas))
        self.assertEqual(Rig.unpack_atlas(), [box, crate], "which writes no image")
        self.assertEqual(self._files(), before)

    def test_tiles_of_two_folders_are_packed_in_the_scenes_own(self):
        """Bug: packed beside another plane's image, a plane lost its own, which
        is looked for beside the atlas. Fixed: 2026-12-24"""
        textures = self._open("First", "v1.ma").folder
        self.host.folder = f"{self.folder}/First/maps"
        (box,) = self._rigs("Box_shadow", rig_type="horizon")
        self.host.folder = textures  # the project's rule changed
        (crate,) = self._rigs("Crate_shadow", rig_type="horizon")
        shown = {p.name: self.host.read_png(p.image).tobytes() for p in (box, crate)}
        packed = Rig.pack_atlas()
        self.assertEqual({os.path.dirname(p) for p in packed.values()}, {textures})
        self._assert_all_shown()
        self.assertEqual(Rig.unpack_atlas(), [box, crate])
        now = {p.name: self.host.read_png(p.image).tobytes() for p in (box, crate)}
        self.assertEqual(now, shown)

    def test_a_copy_whose_material_went_with_its_source_names_no_image_its_own(self):
        """A reference removed takes its material along and leaves the copy its
        stamps, whose names lead to the source's files in the one folder of the
        project. Bug: Unpack, and a delete with the images, removed them.
        Fixed: 2026-12-24"""
        for number, act in enumerate(("pack", "unpack", "recalculate", "delete")):
            with self.subTest(act):
                was, self.folder = self.folder, f"{self.folder}/{number}"
                twin, _other = self._copies(self._drawn(), held_left=False)
                before = self._files()
                self.host.scene.clear()
                self._rigs("Local_shadow", rig_type="horizon")
                Rig.pack_atlas()
                self.host.scene.append(twin)
                twin.material = Material()
                with self.assertLogs(Rig.logger, "WARNING") as said:
                    Rig.logger.warning("a line at least")
                    self._ACTS[act](self, [twin])
                after = self._files()
                self.assertEqual({k: after.get(k) for k in before}, before)
                if act in ("pack", "recalculate"):
                    self.assertIn("Box_shadow: its material shows no silhouette", said.output[1])
                self.folder = was

    def test_a_plane_whose_material_was_changed_leaves_the_others_their_atlas(self):
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        atlas = Rig.pack_atlas()["projected"]
        crate.material = Material()
        with self.assertLogs(Rig.logger, "WARNING"):
            self.assertEqual(Rig.pack_atlas(), {"projected": atlas})
        self.assertEqual([Rig.plane_is_atlased(p) for p in (box, crate)], [True, False])

    def _deleted_with_images(self, plane):
        """What a host's ``delete_rigs`` does of a plane's images."""
        doomed, previous = Rig._doomed_maps([plane]), Rig._sampled_atlases()
        if not plane.locked:
            self.host.scene.remove(plane)
        Rig.delete_orphaned_textures(doomed)
        Rig._repack_atlased(previous)

    def test_a_delete_names_the_images_it_leaves(self):
        """And removes those the scene wrote and no other plane reads."""
        planes = self._drawn(packed=False)
        self.host.save(f"{self.folder}/First/scenes/v2.ma")
        Rig.refresh_silhouette(planes[:1])
        before = self._files()
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self._deleted_with_images(planes[0])
            self._deleted_with_images(planes[1])
        gone = {f"First/textures/Box_1_{kind}.png" for kind in ("shadow", "horizon")}
        self.assertEqual(before.keys() - self._files().keys(), gone)
        (line,) = said.output
        self.assertIn("Left as they are, not written by this scene or changed since: ", line)
        self.assertIn("/Crate_shadow.png", line)
        self.assertEqual([n for n in Rig._written().writers if "box_1_shadow" in n], [], "forgotten")

    def test_an_export_ships_a_right_map_and_leaves_the_scene_as_it_was(self):
        """Bug: the export of a scene that references a rig wrote the map of the
        file it references again, or shipped its stale one. Fixed: 2026-12-24"""

        def check(planes, _act, _name):
            before = self._files()
            worn = [(dict(p.stamps), p.image, list(p.uvs)) for p in planes]
            ctx = ExportContext()
            shipped = Rig.export_record(ctx).payload["planes"]
            self.assertEqual(ctx.notes, [])
            self.assertEqual([(p.stamps, p.image, p.uvs) for p in planes], worn)
            self.assertEqual(self._files(), before, "no project gets a file")
            names = [plane["horizon"]["texture"] for plane in shipped]
            self.assertEqual(len(set(names)), 2)
            self.assertFalse(any("rect" in plane["horizon"] for plane in shipped))
            for plane, name in zip(planes, names):
                baked, _key = Rig(plane)._baked_map()
                self.assertTrue((self._found(name) == baked.to_rgba()).all(), name)
            self.assertIsNone(Rig._ASIDE)

        names = ("referenced", "referenced in another project", "saved as v2")
        self._each(check, {name: self._STRANGE[name] for name in names}, ["export"])

    def _found(self, name, *folders):
        """The pixels of the file a delivery that searches *folders* ships as *name*."""
        found, missing, _twins = MaterialFamilies.locate([name], folders, self.folder)
        self.assertEqual(missing, [])
        return self.host.read_png(found[name])

    def _twins(self):
        """Two held planes of one name whose targets changed since, each otherwise."""
        planes = [p for name in ("a.ma", "b.ma") for p in self._drawn(False, name)[:1]]
        self._open("First", "shot.ma", self._held(planes))
        shapes = {id(plane): 1.0 + i for i, plane in enumerate(planes)}
        for plane in planes:
            plane.stamps[ShadowRecord.HORIZON_KEY] = "of another shape"

        def meshes(rig, recursive):
            points = np.array(Rig.POINTS, dtype=float) * (shapes[id(rig.shadow_plane)], 1, 1)
            return [(points, np.array([(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]))]

        patched = unittest.mock.patch.object(Rig, "_gather_world_meshes", meshes)
        patched.start()
        self.addCleanup(patched.stop)
        return planes, [Rig(plane)._baked_map()[0].to_rgba() for plane in planes]

    def test_two_held_planes_of_one_name_ship_a_map_each(self):
        _planes, maps = self._twins()
        before = self._files()
        for _export in range(2):
            shipped = Rig.export_record(ExportContext()).payload["planes"]
            names = [plane["horizon"]["texture"] for plane in shipped]
            self.assertEqual(names, ["Box_export_horizon.png", "Box_export_1_horizon.png"])
            for name, pixels in zip(names, maps):
                self.assertTrue((self._found(name) == pixels).all(), name)
            self._another_session()
        self.assertEqual(self._files(), before)

    def test_a_map_kept_for_a_write_is_the_one_it_ships(self):
        """Bug: it was looked for by its name, so an export shipped the map of that
        name in the project the rig came from, another shot's. Fixed: 2026-12-26"""
        planes, maps = self._twins()
        folder = self.host.folder
        for name in ("Box_export_horizon.png", "Box_export_1_horizon.png"):
            self.host.save_png(f"{folder}/{name}", np.zeros_like(maps[0]), "")
        # A scoped write: the second pass, over the whole scene, takes nothing away.
        spec, ctx = SceneRecords.SHADOWS, ExportContext(scope=tuple(planes[1:]))
        snapshot = ExportSnapshot.assemble({spec: Rig.export_record}, ctx)
        ((plane),) = snapshot.produced[spec.key].payload["planes"]
        name = plane["horizon"]["texture"]
        self.assertTrue((self._found(name, folder) == maps[1]).all())
        MaterialFamilies.export_record(ExportContext(), [], list, pack=lambda *maps, **_: None)
        self.assertTrue((self._found(name, folder) == maps[1]).all(), "the materials' come apart")
        Rig.refresh_export_metadata()  # as a task put back after the write may
        self.assertTrue((self._found(name, folder) == maps[1]).all(), "a publish writes no file")
        for plane in planes:  # nothing to bake: the next write states what the planes read
            plane.stamps[ShadowRecord.HORIZON_KEY] = Rig(plane)._baked_map()[1]
        Rig.export_record(ExportContext())
        self.assertIsNone(MaterialFamilies.packed_file(name), "another write's")

    @contextlib.contextmanager
    def _staged(self, planes, rename=lambda name: name):
        """*planes* as an export's write finds them: the image each shows is a copy of
        another folder, re-encoded and called what *rename* makes of its name."""
        worn, copies = [(plane.material, plane.image) for plane in planes], {}
        for number, path in enumerate(dict.fromkeys(plane.image for plane in planes)):
            folder = f"{self.folder}/staged/{number}"
            os.makedirs(folder, exist_ok=True)
            copy_of = f"{folder}/{rename(os.path.basename(path))}"
            with open(copy_of, "wb") as file:
                file.write(b"optimized")
            copies[copy_of] = path
        for plane in planes:
            plane.image = next((c for c, path in copies.items() if path == plane.image), plane.image)
        try:
            # An export spells a path as the system does.
            with FileDependencies.standing_in({c: os.path.normpath(path) for c, path in copies.items()}):
                yield
        finally:
            for material, image in worn:
                material.image = image

    def _shipped(self, planes):
        """What an export states of *planes* and what it says: ``({plane: (its horizon
        map's file, its rect, its silhouette block)}, the report and the warnings)``."""
        ctx = ExportContext()
        with self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.logger.warning("a line at least")
            record = Rig.export_record(ctx)
        stated = {
            id(plane): (block["horizon"]["texture"], block["horizon"].get("rect"), block["silhouette"])
            for plane, block in zip(planes, record.payload["planes"] if record else ())
        }
        return stated, [*ctx.notes, *said.output[1:]]

    def test_an_export_that_stages_the_silhouette_ships_what_one_that_does_not_does(self):
        """Bug: the horizon map and the atlas were looked for beside the staged copy: a map
        was baked again for the write, a packed plane lost its atlas, the silhouette was
        said to be out of date, and a plane whose targets were gone was left out.
        Fixed: 2026-12-26"""
        for packed in (False, True):
            for gone in (False, True):
                for type_ in (".png", ".tga"):
                    with self.subTest(packed=packed, targets_gone=gone, file_type=type_):
                        was, self.folder = self.folder, f"{self.folder}/{packed}{gone}{type_[1:]}"
                        planes = self._drawn(packed)
                        for plane in planes if gone else ():
                            plane.lost = "its targets are gone"
                        plain, notes = self._shipped(planes)
                        self.assertEqual((len(plain), bool(notes)), (2, gone))
                        before = self._files()
                        rename = lambda name: f"{os.path.splitext(name)[0]}{type_}"  # noqa: E731, B023
                        with self._staged(planes, rename):
                            staged, notes_staged = self._shipped(planes)
                        self.assertEqual(notes_staged, notes)
                        for block in (block for _, _, block in plain.values()):
                            shown = block["atlas"] if packed else block
                            shown["texture"] = rename(shown["texture"])  # as its material's file
                        self.assertEqual(staged, plain)
                        for plane in planes:
                            name = staged[id(plane)][0]
                            own = Rig._reads(plane)[HORIZON.atlas if packed else HORIZON.texture]
                            self.assertEqual(os.path.basename(own), name)
                        self.assertEqual({k: v for k, v in self._files().items() if k in before}, before)
                        self.folder = was

    def test_two_maps_of_one_name_ship_apart(self):
        """An export gives the second of two silhouettes of one name a name of its own. The
        images beside them are in no material, so the record tells them apart."""
        for packed in (False, True):
            was, self.folder = self.folder, f"{self.folder}/{packed}"
            Rig.shade = 200
            first = self._drawn(packed, "a.ma")
            self._open("Second", "b.ma")
            Rig.shade = 90
            with unittest.mock.patch.object(Rig, "POINTS", [(0, 0, 0), (3, 0, 0), (0, 2, 1), (0, 0, 2)]):
                second = self._rigs("Box_shadow", "Crate_shadow", rig_type="horizon")
                if packed:
                    Rig.pack_atlas()
            for plane in self._held([*first, *second]):
                plane.lost = "its targets are gone"
            stamp = HORIZON.atlas if packed else HORIZON.texture
            folders = [f"{self.folder}/{project}/textures" for project in ("First", "Second")]
            for order in (1, -1):
                planes = [plane for scene in (first, second)[::order] for plane in scene]
                self.host.scene[:], before = planes, self._files()
                reads = {id(plane): Rig._reads(plane) for plane in planes}
                with self.subTest(packed=packed, order=order):
                    with self._staged(planes[2:], lambda name: f"apart_{name}"):
                        stated, _notes = self._shipped(planes)
                    for plane in planes:
                        name, _rect, silhouette = stated[id(plane)]
                        self.assertTrue(name.endswith("_horizon.png"), name)
                        wanted = {name: reads[id(plane)][stamp]}
                        if packed:
                            wanted[silhouette["texture"]] = reads[id(plane)][PROJECTED.texture]
                        for each, path in wanted.items():
                            found = self._found(each, *folders)
                            self.assertTrue((found == self.host.read_png(path)).all(), (each, path))
                    shown = [block["atlas"] if packed else block for _, _, block in stated.values()]
                    self.assertEqual([b["texture"].startswith("apart_") for b in shown], [False] * 2 + [True] * 2)
                    record = Rig.export_record(ExportContext(scope=planes[2:]))  # some of them
                    for plane, block in zip(planes[2:], record.payload["planes"]):
                        own = reads[id(plane)][stamp]
                        found = self._found(block["horizon"]["texture"], os.path.dirname(own), *folders)
                        self.assertTrue((found == self.host.read_png(own)).all(), own)
                    self.assertEqual({k: v for k, v in self._files().items() if k in before}, before)
            self.folder = was

    def test_every_image_a_record_names_is_the_file_the_plane_reads(self):
        """Bug: what a material shows claimed no name, so a linked rig's silhouette and the
        file's own shipped under one, and a rig packed elsewhere shipped the atlas that lay
        in the project under its name, another scene's. Fixed: 2026-12-26"""
        for packed in (False, True):
            for alone in (False, True):
                with self.subTest(packed=packed, held_alone=alone):
                    was, self.folder = self.folder, f"{self.folder}/{packed}{alone}"
                    Rig.shade = 200
                    held = self._held(self._drawn(packed, "a.ma"))
                    for plane in held:
                        plane.lost = "its targets are gone"  # no map is baked for the write
                    self._open("Second", "b.ma")
                    Rig.shade = 90
                    with unittest.mock.patch.object(Rig, "POINTS", [(0, 0, 0), (3, 0, 0), (0, 2, 1), (0, 0, 2)]):
                        own = self._rigs("Box_shadow", "Crate_shadow", rig_type="horizon")
                        if packed:
                            Rig.pack_atlas()
                        self.host.scene[:] = [*held] if alone else [*own, *held]
                        planes, before = list(self.host.scene), self._files()
                        stated, _notes = self._shipped(planes)
                        self.host.scene.reverse()  # a host gives them in any order
                        self.assertEqual(self._shipped(planes[::-1])[0], stated)
                    names = {}
                    for plane in planes:
                        horizon, _rect, silhouette = stated[id(plane)]
                        reads = Rig._reads(plane)
                        wanted = {PROJECTED.texture: silhouette["texture"], HORIZON.texture: horizon}
                        if packed:
                            wanted = {
                                PROJECTED.texture: silhouette["texture"],
                                PROJECTED.atlas: silhouette["atlas"]["texture"],
                                HORIZON.atlas: horizon,
                            }
                        for stamp, name in wanted.items():
                            found = self._found(name, self.host.folder)
                            self.assertTrue((found == self.host.read_png(reads[stamp])).all(), (reads[stamp], name))
                            self.assertEqual(names.setdefault(name.lower(), reads[stamp]), reads[stamp], name)
                    for plane in planes:  # the write holds these too, each under the name it has here
                        shown = Rig._shown(plane)
                        self.assertEqual(names.get(os.path.basename(shown).lower(), shown), shown)
                    self.assertEqual(self._files(), before)
                    self.folder = was

    def test_a_map_takes_no_name_an_ordinary_texture_ships_under(self):
        """Bug: only what the planes show claimed a name, so an ordinary texture of another
        folder called as a rig's horizon map or atlas is shipped in its place: a write that
        holds a file of the name takes no second. Fixed: 2026-12-26"""
        for packed in (False, True):
            for staged in (False, True):
                with self.subTest(packed=packed, staged=staged):
                    planes = self._drawn(packed)
                    reads = {id(plane): Rig._reads(plane) for plane in planes}
                    elsewhere = f"{self.folder}/elsewhere_{packed}_{staged}"
                    os.makedirs(elsewhere)
                    ordinary = {}
                    for path in {path for read in reads.values() for path in read.values()}:
                        ordinary[os.path.basename(path)] = f"{elsewhere}/{os.path.basename(path)}"
                        with open(ordinary[os.path.basename(path)], "wb") as f:
                            f.write(b"another image")
                    copies = {}
                    if staged:  # the write reads a copy of each, by the same name
                        os.makedirs(f"{elsewhere}/staged")
                        for name, path in ordinary.items():
                            copies[shutil.copy(path, f"{elsewhere}/staged/{name}")] = path
                    self.host.textures = [*(copies or ordinary.values())]
                    with FileDependencies.standing_in(copies):
                        stated, notes = self._shipped(planes)
                    self.assertEqual(notes, [])
                    for plane in planes:
                        horizon, _rect, silhouette = stated[id(plane)]
                        kind = HORIZON.atlas if packed else HORIZON.texture
                        wanted = {PROJECTED.texture: silhouette["texture"], kind: horizon}
                        if packed:
                            wanted[PROJECTED.atlas] = silhouette["atlas"]["texture"]
                        for stamp, name in wanted.items():
                            self.assertNotIn(name.lower(), [other.lower() for other in ordinary])
                            self.assertTrue(name.lower().endswith(os.path.basename(reads[id(plane)][stamp]).lower()), name)
                            found = self._found(name, elsewhere, self.host.folder)
                            self.assertTrue((found == self.host.read_png(reads[id(plane)][stamp])).all(), name)

    def test_a_held_plane_ships_its_map_from_a_scene_with_no_project(self):
        """Bug: the map had no folder to be written to. Fixed: 2026-12-26"""
        planes = self._drawn(packed=False)
        self._open("First", None, self._held(planes))
        self.host.folder = None
        for plane in planes:
            plane.stamps[ShadowRecord.HORIZON_KEY] = "of another shape"
        ctx = ExportContext()
        self.assertEqual(len(Rig.export_record(ctx).payload["planes"]), 2)
        self.assertEqual(ctx.notes, [])

    def test_a_plane_said_to_be_left_out_is(self):
        """Bug: one whose targets and map were both gone was said to be left out and
        shipped, naming a file that is not there. Fixed: 2026-12-26"""
        planes = self._drawn()
        own, atlas = (Rig._reads(planes[0])[t] for t in (HORIZON.texture, HORIZON.atlas))
        for plane in planes:
            plane.lost = "its targets are gone"
        named = lambda record: [each["name"] for each in record.payload["planes"]] if record else []  # noqa: E731
        os.remove(own)
        ctx = ExportContext()
        self.assertEqual(named(Rig.export_record(ctx)), ["Box_shadow", "Crate_shadow"], "in the atlas")
        self.assertEqual(ctx.withheld_nodes, {})
        os.remove(atlas)
        ctx = ExportContext()
        self.assertEqual(named(Rig.export_record(ctx)), [])
        self.assertEqual(ctx.withheld_nodes, {SceneRecords.SHADOWS.key: ["Box_shadow", "Crate_shadow"]})
        with self.assertLogs(Rig.logger, "WARNING"):
            Rig.logger.warning("a line at least")
            Rig.refresh_export_metadata()
        self.assertEqual(named(self.host.published[1]), ["Crate_shadow"], "its own is there")
        self.assertEqual(self.host.taken_back, ["Box_shadow"])

    def test_a_map_gone_from_disk_is_baked_for_good_only_on_a_plane_of_ones_own(self):
        """An authoring publish repairs it, as it always did."""
        for held in (False, True):
            with self.subTest(held=held):
                was, self.folder = self.folder, f"{self.folder}/{held}"
                planes = self._drawn(packed=False)
                self._open("First", "shot.ma", self._held(planes) if held else planes)
                os.remove(Rig._plane_horizon_path(planes[0]))
                name = planes[0].stamps[HORIZON.texture]
                Rig.export_record(ExportContext(mode=ExportContext.AUTHORING))
                self.assertEqual(planes[0].stamps[HORIZON.texture], name, "it was free")
                self.assertEqual(os.path.isfile(Rig._plane_horizon_path(planes[0])), not held)
                self.folder = was

    def test_only_a_horizon_rig_packs_its_map(self):
        self._rigs("Box_shadow")
        (crate,) = self._rigs("Crate_shadow", rig_type="horizon")
        self.assertEqual(sorted(Rig.pack_atlas()), ["horizon", "projected"])
        self.assertEqual(
            [p.name for p in Rig._atlased_planes() if Rig._packed_in(p, "horizon")],
            ["Crate_shadow"],
        )
        self.assertEqual(HORIZON.rect_of(Rig._stamps(crate)), [1.0, 1.0, 0.0, 0.0])

    # -------------------------------------------------------------- silhouette
    def test_a_silhouette_is_stale_once_its_source_or_a_member_moved(self):
        (box,) = self._rigs("Box_shadow")
        self.assertFalse(Rig.silhouette_is_stale(box))
        Rig.moved = True
        self.assertTrue(Rig.silhouette_is_stale(box))
        Rig.moved, Rig.bearing = False, ((1.0, 0.0, 0.0), 10.0)
        self.assertTrue(Rig.silhouette_is_stale(box))
        self.assertEqual(Rig._stale_planes(), [box])
        box.lost = "its source is gone"
        self.assertFalse(Rig.silhouette_is_stale(box), "unknowable")
        box.lost = None
        del box.stamps[ShadowRecord.BEARING[0]]
        self.assertFalse(Rig.silhouette_is_stale(box), "never stamped")

    def test_a_redraw_keeps_the_size_and_fits_a_live_rig(self):
        box, crate, gone = self._rigs("Box_shadow", "Crate_shadow", "Gone_shadow")
        crate.live, gone.lost = False, "its targets are gone"
        crate.stamps[ShadowRecord.RECURSIVE] = False
        Rig.moved = True
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.refresh_silhouette(), [box, crate])
        self.assertIn(
            "Gone_shadow: its targets are gone, so its silhouette is not recalculated.",
            said.output[0],
        )
        self.assertEqual(
            self._calls("draw"),
            [("Box_shadow", 16, True, True), ("Crate_shadow", 16, False, False)],
        )
        self.assertEqual(self._calls("refit"), [("Box_shadow",)])
        self.assertEqual(self._calls("bake")[0], ("Box_shadow", 8, 1, True))
        self.host.calls.clear()
        os.remove(box.image)
        Rig.refresh_silhouette([box], refit=False)
        self.assertEqual(self._calls("draw"), [("Box_shadow", 512, True, False)])

    def test_what_each_plane_is_drawn_with_is_asked_once_an_action(self):
        """Asking a host whose a plane's material is walks its nodes: asked of
        every plane for each plane drawn, 20 rigs took five times as long.
        Added: 2026-12-24"""
        held, *own = self._rigs(*(f"Box{i}_shadow" for i in range(9)))
        held.locked = ("referenced", "source file")
        for act in (Rig.refresh_silhouette, Rig.pack_atlas, Rig.unpack_atlas):
            with self.subTest(act.__name__):
                with unittest.mock.patch.object(
                    self.host, "borrows", wraps=self.host.borrows
                ) as asked:
                    act(own)
                self.assertLessEqual(asked.call_count, 4 * len(own))

    def test_a_flat_set_is_drawn_and_its_contact_left_where_it_is(self):
        """Refitted while a scale is 0, the contact lost its height in the set,
        so the shadow stood off once the set stood up again."""
        (box,) = self._rigs("Box_shadow")
        Rig.moved = True
        for scale, refits in ((0.0, 0), (1e-12, 0), (0.5, 1)):
            self.host.calls.clear()
            with unittest.mock.patch.object(Rig, "frame", np.diag((1.0, scale, 1.0, 1.0))):
                self.assertEqual(Rig.refresh_silhouette([box]), [box])
            self.assertEqual(len(self._calls("refit")), refits, scale)

    def test_a_set_scaled_to_nothing_keeps_its_silhouette(self):
        """Bug: one that pops in from a scale of 0 was drawn empty over its
        image, or stopped the redraw of every plane after it. Fixed: 2026-12-24"""
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        def nothing(rig):
            return ((0.0,) * 3 if rig.shadow_plane is box else (0.0, -1.0, 0.0), 10.0)
        with unittest.mock.patch.object(Rig, "_source_bearing", nothing):
            with self.assertLogs(Rig.logger, "WARNING") as said:
                self.assertEqual(Rig.refresh_silhouette(), [crate])
        self.assertIn("Box_shadow: its target is scaled to nothing here", said.output[0])
        self.assertEqual([call[0] for call in self._calls("draw")], ["Crate_shadow"])

    def test_a_packed_plane_is_redrawn_in_its_tile(self):
        box, crate = self._rigs("Box_shadow", "Crate_shadow")
        atlas = Rig.pack_atlas()["projected"]
        Rig.shade = 90
        with self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.refresh_silhouette([box], size=64)
        self.assertIn("drawn at 16 px, not 64", said.output[0])
        pixels = self.host.read_png(atlas)
        self.assertEqual({int(pixels[8, 8, 3]), int(pixels[8, 24, 3])}, {90, 200})
        self.assertEqual(box.image, atlas)
        os.remove(atlas)
        Rig.refresh_silhouette([crate])
        pixels = self.host.read_png(atlas)
        self.assertEqual((int(pixels[8, 8, 3]), int(pixels[8, 24, 3])), (90, 90), "drawn whole")

    def test_follow_sources_queued_redraw_runs_only_while_it_is_on(self):
        with unittest.mock.patch.object(Rig, "recalculate_stale", create=True) as redraw:
            Rig._auto_pending = True
            Rig._auto_fire()
            self.assertEqual((redraw.called, Rig._auto_pending), (False, False))
            Rig._auto_on = True
            Rig._auto_fire()
            self.assertTrue(redraw.called and Rig.auto_recalculate_enabled())

    # ------------------------------------------------------------------ export
    def test_an_export_bakes_what_is_missing_and_names_what_it_leaves_out(self):
        box, gone, linked = self._rigs("Box_shadow", "Gone_shadow", "Linked_shadow")
        for plane in (box, gone, linked):
            os.remove(Rig._plane_horizon_path(plane))
            plane.stamps[HORIZON.texture] = ""
        gone.lost = linked.lost = "its targets are gone"
        linked.locked = ("linked", "library file")
        ctx = ExportContext()
        record = Rig.export_record(ctx)
        self.assertEqual([p["name"] for p in record.payload["planes"]], ["Box_shadow"])
        self.assertEqual(self._calls("bake"), [("Box_shadow", None, None, True)])
        self.assertEqual(len(ctx.notes), 2, ctx.notes)
        self.assertIn("Gone_shadow (none could be baked: its targets are gone)", ctx.notes[0])
        self.assertIn("Linked_shadow (it is linked, and none could", ctx.notes[1])
        self.assertIn("in its library file", ctx.notes[1])
        self.assertEqual(ctx.withheld_nodes, {"shadows": ["Gone_shadow", "Linked_shadow"]})
        again = ExportContext()
        Rig.export_record(again)
        self.assertEqual(again.notes, ctx.notes, "each file's report says what it lacks")
        Rig._NOTED.clear()
        for said in (ctx.notes, []):
            authoring = ExportContext(mode=ExportContext.AUTHORING)
            Rig.export_record(authoring)
            self.assertEqual(authoring.notes, said, "a publish on every change, once a session")

    def test_a_map_that_cannot_be_baked_again_ships_as_it_was(self):
        (box,) = self._rigs("Box_shadow")
        box.lost = "its targets are gone"
        ctx = ExportContext()
        self.assertEqual(len(Rig.export_record(ctx).payload["planes"]), 1)
        self.assertIn("could not be re-baked (its targets are gone)", ctx.notes[0])

    def test_an_export_of_a_set_names_its_planes_alone(self):
        box, _crate = self._rigs("Box_shadow", "Crate_shadow")
        record = Rig.export_record(ExportContext(scope=[box]))
        self.assertEqual([p["name"] for p in record.payload["planes"]], ["Box_shadow"])
        self.assertIsNone(Rig.export_record(ExportContext(scope=[])))

    def test_a_stale_plane_is_named_and_the_record_published(self):
        self._rigs("Box_shadow")
        Rig.bearing = ((1.0, 0.0, 0.0), 10.0)
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.refresh_export_metadata(), "json")
        self.assertIn("since: Box_shadow. Press Recalculate Silhouette", said.output[0])
        self.assertIs(self.host.published[0], SceneRecords.SHADOWS)

    def test_what_the_record_leaves_out_is_taken_back(self):
        """A stored entry stands while its node does and nothing is stated in its
        place, as a delivery's own does. Added: 2026-12-25"""
        _box, crate = self._rigs("Box_shadow", "Crate_shadow")
        crate.lost, crate.stamps[HORIZON.texture] = "its targets are gone", ""
        Rig.refresh_export_metadata(["Air_shadow"])
        names = [entry["name"] for entry in self.host.published[1].payload["planes"]]
        self.assertEqual((names, self.host.taken_back), (["Box_shadow"], ["Air_shadow", "Crate_shadow"]))

    # ------------------------------------------------------------------ create
    def test_one_rig_a_source_and_one_an_object(self):
        Rig.create_for_sources(["Box"], [" ", "lamp", "sun"], source_name="x", texture_res=8)
        Rig.create_for_sources("Box", [])
        Rig.create_per_object(["Box", "Crate"], "lamp", rig_type="horizon")
        self.assertEqual(
            [(targets, source) for targets, source, *_ in self._calls("create")],
            [
                (["Box"], "lamp"),
                (["Box"], "sun"),
                (list("Box"), ShadowRecord.SOURCE_NAME),
                (["Box"], "lamp"),
                (["Crate"], "lamp"),
            ],
        )
        self.assertEqual(self._calls("create")[-1][-1], {"rig_type": "horizon"})

    def test_a_source_may_be_what_the_host_holds_a_node_by(self):
        lamp = Plane("Lamp")
        Rig.create_for_sources(["Box"], lamp)
        self.assertIs(self._calls("create")[0][1], lamp)

    def test_a_rebuild_keeps_what_the_rig_was(self):
        (box,) = self._rigs("Box_shadow", rig_type="horizon")
        box.previewed = True
        box.stamps[ShadowRecord.RECURSIVE] = False
        Rig.pack_atlas()
        with self.assertLogs(Rig.logger, "WARNING") as said:
            rebuilt = Rig._rebuild(box, None, None, shader="flat")
        targets, source, base, options = self._calls("create")[0]
        self.assertEqual((targets, source, base), (["Box"], "lamp", "Box"))
        self.assertEqual(
            options,
            {
                "shader": "flat",
                "texture_res": 16,
                "recursive": False,
                "ground_height": 0.5,
                "rig_type": "horizon",
                "horizon_size": 8,
                "horizon_spans": 1,
            },
        )
        plane = rebuilt.shadow_plane
        self.assertEqual(Rig._plane_texture_path(plane), self._path("Box_shadow.png"))
        self.assertTrue(Rig.plane_is_atlased(plane), "it rejoins its atlas")
        self.assertEqual(self._calls("preview"), [("Box_shadow",)])
        self.assertIn("the horizon preview was not restored: no viewport", said.output[-1])

    def test_a_plane_another_file_holds_is_not_rebuilt(self):
        """Bug: its images were held aside, the delete passed it over and the
        new rig took other names, so the block's end deleted the silhouette of
        the file that holds it. Fixed: 2026-12-24"""
        (box,) = self._rigs("Box_shadow")
        box.locked = ("referenced", "source file")
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertIsNone(Rig._rebuild(box, None, None))
        self.assertIn(
            "Box_shadow: it is referenced, so it is not rebuilt here; do that in its source file.",
            said.output[0],
        )
        self.assertEqual(self.host.scene, [box])
        self.assertEqual([os.path.exists(path) for path in Rig._maps(box)], [True, True])

    def test_a_rebuild_that_fails_puts_the_images_back(self):
        (box,) = self._rigs("Box_shadow")
        with unittest.mock.patch.object(self.host, "create", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                Rig._rebuild(box, None, None)
        self.assertEqual(ImgUtils.get_image_size(self._path("Box_shadow.png")), (16, 16))
        lost = self._rigs("Crate_shadow")[0]
        lost.lost = "its source is gone"
        with self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertIsNone(Rig._rebuild(lost, None, None))
        self.assertIn("its source is gone, so it is not rebuilt", said.output[0])


if __name__ == "__main__":
    unittest.main()
