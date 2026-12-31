# !/usr/bin/python
# coding=utf-8
"""A ``.blend`` asked with no application (``BlendFile``): which kinds of data it holds and
which files it reads, from its blocks and its own catalog. Files written by the application itself
are held by the toolkit that asks (its importer's tests)."""

import gzip
import io
import os
import shutil
import struct
import unittest
from unittest.mock import patch

import pythontk as ptk

#: The catalog every file below states, in its order.
KINDS = ("Object", "Mesh", "FCurve", "bConstraint", "ChannelDriver")


class _Blend:
    """A ``.blend``'s bytes, built as the format lays them out."""

    #: ``{layout: (header, byte order, block header, where a block states its kind)}``
    LAYOUTS = {
        "8-byte pointers": (b"BLENDER-v305", "<", "<4siQii", 3),
        "4-byte pointers": (b"BLENDER_v279", "<", "<4siIii", 3),
        "big endian": (b"BLENDER-V279", ">", ">4siQii", 3),
        "5.0": (b"BLENDER17-01v0500", "<", "<4siQqq", 1),
    }

    @classmethod
    def data(cls, layout, held, kinds=KINDS):
        """A file of *layout* holding one block of each of *held* (a kind's name)."""
        header, order, block, at = cls.LAYOUTS[layout]

        def head(code, size, kind=0):
            if at == 3:
                return struct.pack(block, code, size, 0, kind, 1)
            return struct.pack(block, code, kind, 0, size, 1)

        out = header
        for name in held:
            out += head(b"DATA", 8, kinds.index(name)) + b"\0" * 8
        catalog = cls.catalog(order, kinds)
        out += head(b"DNA1", len(catalog)) + catalog
        return out + head(b"ENDB", 0)

    @staticmethod
    def catalog(order, kinds):
        """The catalog: field names, type names, type sizes, then each struct (its type and
        its fields), every part on a 4-byte boundary."""

        def padded(data):
            return data + b"\0" * (-len(data) % 4)

        def names(tag, items):
            body = b"".join(item.encode("ascii") + b"\0" for item in items)
            return padded(tag + struct.pack(order + "i", len(items)) + body)

        out = b"SDNA" + names(b"NAME", ["*next", "id"])
        out += names(b"TYPE", list(kinds))
        out += padded(b"TLEN" + struct.pack(f"{order}{len(kinds)}h", *([8] * len(kinds))))
        out += b"STRC" + struct.pack(order + "i", len(kinds))
        for index in range(len(kinds)):
            out += struct.pack(order + "hhhh", index, 1, 0, 1)  # one field each
        return out


class _Case(unittest.TestCase):
    def setUp(self):
        self.store = ptk.TempArtifacts("blend_file_test", policy="scoped")
        self.addCleanup(self.store.cleanup)

    def _write(self, data, extension=".blend"):
        path = self.store.path(extension=extension)
        with open(path, "wb") as fh:
            fh.write(data)
        return path


class TestTheKindsAFileHolds(_Case):
    def test_each_layout_names_the_kinds_of_its_blocks(self):
        for layout in _Blend.LAYOUTS:
            with self.subTest(layout=layout):
                path = self._write(_Blend.data(layout, ("Object", "FCurve", "Object")))
                self.assertEqual(ptk.BlendFile.block_structs(path), {"Object", "FCurve"})

    def test_a_gzip_wrapped_file_reads_like_the_raw_one(self):
        data = _Blend.data("8-byte pointers", ("Mesh", "bConstraint"))

        self.assertEqual(
            ptk.BlendFile.block_structs(self._write(gzip.compress(data))),
            ptk.BlendFile.block_structs(self._write(data)),
        )

    def test_a_file_that_cannot_be_read_is_unknown_and_never_empty(self):
        whole = _Blend.data("8-byte pointers", ("Object",))
        cases = {
            "another kind of file": b"not a scene at all",
            "cut before its catalog": whole[: whole.index(b"DNA1")],
            "a catalog cut short": whole[: whole.index(b"TYPE") + 6],
        }
        for name, data in cases.items():
            with self.subTest(case=name):
                self.assertIsNone(ptk.BlendFile.block_structs(self._write(data)))
        self.assertIsNone(ptk.BlendFile.block_structs(self._write(b"")[:-6] + "_gone.blend"))


class TestAFilesRigLogic(_Case):
    def test_a_constraint_or_a_driver_is_rig_logic(self):
        for kind in sorted(ptk.BlendFile.RIG_LOGIC_STRUCTS):
            with self.subTest(kind=kind):
                path = self._write(_Blend.data("5.0", ("Object", kind)))
                self.assertTrue(ptk.BlendFile.has_rig_logic(path))

    def test_keys_alone_are_not(self):
        path = self._write(_Blend.data("5.0", ("Object", "Mesh", "FCurve")))

        self.assertFalse(ptk.BlendFile.has_rig_logic(path))

    def test_a_file_that_cannot_be_read_counts_as_holding_some(self):
        """One question too many, never a rig flattened unasked."""
        self.assertTrue(ptk.BlendFile.has_rig_logic(self._write(b"BLENDER-v305")))

    def test_a_file_of_another_kind_or_gone_has_none(self):
        other = self._write(_Blend.data("5.0", ("bConstraint",)), extension=".txt")

        self.assertFalse(ptk.BlendFile.has_rig_logic(other))
        self.assertFalse(ptk.BlendFile.has_rig_logic(other[:-4] + "_gone.blend"))


class TestTheFilesItReads(_Case):
    """``files``: every file its blocks name, from the paths' own fields."""

    #: ``{layout: (header, byte order, block header, where a block states its kind, a pointer's size)}``
    LAYOUTS = {name: (*parts, 4 if name.startswith("4-byte") else 8) for name, parts in _Blend.LAYOUTS.items()}
    #: ``{a kind: its fields, (type, name)}``, a kind another holds first. The path's field was called ``name`` once.
    FIELDS = {
        "ID": (("void", "*next"), ("char", "name[66]"), ("short", "us[3]")),
        "Image": (("ID", "id"), ("char", "name[1024]"), ("int", "ok")),
        "bSound": (("ID", "id"), ("char", "filepath[1024]")),
        "RenderData": (("int", "scemode"), ("char", "pic[1024]")),
        "Object": (("ID", "id"), ("char", "name[1024]")),
        "PointCache": (("void", "*next"), ("char", "name[64]"), ("char", "path[1024]")),
        "FluidDomainSettings": (("int", "flags"), ("char", "cache_directory[1024]")),
        "OceanModifierData": (("int", "flags"), ("char", "cachepath[1024]")),
    }
    SIZES = {"void": 0, "char": 1, "short": 2, "int": 4}

    def blend(self, layout, held):
        """A file of *layout* with one block for each ``(kind, path)`` of *held*, the path in its 1024 characters."""
        header, order, block, at, pointer = self.LAYOUTS[layout]
        sizes, starts = dict(self.SIZES), {}
        for kind, fields in self.FIELDS.items():
            size = 0
            for of, name in fields:
                if name.endswith("[1024]"):
                    starts[kind] = size
                many = int(name.split("[")[1][:-1]) if "[" in name else 1
                size += (pointer if name.startswith("*") else sizes[of]) * many
            sizes[kind] = size
        kinds, types = list(self.FIELDS), list(sizes)
        names = list(dict.fromkeys(name for fields in self.FIELDS.values() for _of, name in fields))

        def head(code, size, kind=0, many=1):
            return struct.pack(block, code, *((size, 0, kind, many) if at == 3 else (kind, 0, size, many)))

        def words(tag, items):
            body = tag + struct.pack(order + "i", len(items)) + b"".join(item.encode() + b"\0" for item in items)
            return body + b"\0" * (-len(body) % 4)

        out = header
        for kind, *paths in held:
            data = b""
            for path in paths:
                one = bytearray(b"\xff" * sizes[kind])
                said = path.encode("utf-8") + b"\0"
                one[starts[kind] : starts[kind] + len(said)] = said
                data += bytes(one)
            out += head(b"DATA", len(data), kinds.index(kind), len(paths)) + data
        catalog = b"SDNA" + words(b"NAME", names) + words(b"TYPE", types)
        lengths = b"TLEN" + struct.pack(f"{order}{len(types)}h", *(sizes[name] for name in types))
        catalog += lengths + b"\0" * (-len(lengths) % 4) + b"STRC" + struct.pack(order + "i", len(kinds))
        for kind, fields in self.FIELDS.items():
            catalog += struct.pack(order + "hh", types.index(kind), len(fields))
            for of, name in fields:
                catalog += struct.pack(order + "hh", types.index(of), names.index(name))
        return out + head(b"DNA1", len(catalog)) + catalog + head(b"ENDB", 0)

    def test_each_layout_names_them_as_the_file_does(self):
        held = [("Image", "//tex/caf\u00e9.png"), ("Object", "//no/file.png"), ("bSound", "C:\\s\\beep.wav"), ("Image", "", "//b.png")]
        for layout in self.LAYOUTS:
            with self.subTest(layout=layout):
                path = self._write(self.blend(layout, held))
                folder = os.path.dirname(path)
                self.assertEqual(
                    ptk.BlendFile.files(path),
                    {
                        "//tex/caf\u00e9.png": os.path.join(folder, "tex", "caf\u00e9.png"),
                        "C:\\s\\beep.wav": os.path.normpath("C:\\s\\beep.wav"),
                        "//b.png": os.path.join(folder, "b.png"),
                    },
                )

    def test_where_a_render_goes_is_no_file_it_reads(self):
        self.assertEqual(ptk.BlendFile.files(self._write(self.blend("5.0", [("RenderData", "//out/")]))), {})

    def test_a_file_that_cannot_be_read_is_unknown_and_never_none(self):
        whole = self.blend("5.0", [("Image", "//a.png")])
        for data in (b"no scene", whole[: whole.index(b"DNA1")], whole[: whole.index(b"STRC") + 6]):
            self.assertIsNone(ptk.BlendFile.files(self._write(data)))
        self.assertEqual(ptk.BlendFile.files(self._write(gzip.compress(whole))).keys(), {"//a.png"})

    def test_each_layout_is_read_from_a_stream_that_goes_forward_only(self):
        """A zstd one's, before Python 3.14: the header of a file older than 5.0 was read by going back in it."""

        class Forward(io.BytesIO):
            def seek(self, to, whence=0):
                if whence == 0 and to < self.tell():
                    raise OSError("cannot seek zstd decompression stream backwards")
                return super().seek(to, whence)

        for layout in self.LAYOUTS:
            whole = self.blend(layout, [("Image", "//a.png")])
            with self.subTest(layout=layout), patch.object(ptk.FileDependencies, "open_decompressed", lambda path, whole=whole: Forward(whole)):
                self.assertEqual(list(ptk.BlendFile.files(self._write(whole)) or ()), ["//a.png"])

    def test_one_that_could_not_be_read_is_asked_again(self):
        """Once the package that opens it is installed, say: the same file is read then."""
        path = self._write(self.blend("5.0", [("Image", "//a.png")]))
        with patch.object(ptk.FileDependencies, "open_decompressed", return_value=None):
            self.assertIsNone(ptk.BlendFile.files(path))
        self.assertEqual(list(ptk.BlendFile.files(path)), ["//a.png"])

    def test_the_folders_its_simulations_play_from_are_those_that_hold_something(self):
        """The one named after the scene, which it never says, and each it names itself."""
        said = [("PointCache", "//sim"), ("PointCache", ""), ("FluidDomainSettings", "//fluid"), ("OceanModifierData", "//none")]
        path = self._write(self.blend("5.0", said))
        folder, stem = os.path.split(os.path.splitext(path)[0])
        self.assertEqual(ptk.BlendFile.cache_folders(path), [])
        held = [os.path.join(folder, name) for name in ("blendcache_" + stem, "sim", "fluid")]
        for each in held:
            self.addCleanup(shutil.rmtree, each, True)
            os.makedirs(each)
        for each in held[:2]:
            open(os.path.join(each, "a_000001_00.bphys"), "wb").close()
        self.assertEqual(ptk.BlendFile.cache_folders(path), held[:2])  # the fluid's is empty


if __name__ == "__main__":
    unittest.main()
