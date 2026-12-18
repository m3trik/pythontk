# !/usr/bin/python
# coding=utf-8
"""A ``.blend`` asked with no application (``BlendFile``): which kinds of data it holds,
read from its block headers and its own catalog. Files written by the application itself
are held by the toolkit that asks (its importer's tests)."""

import gzip
import struct
import unittest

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


if __name__ == "__main__":
    unittest.main()
