# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.core_utils.handoff.remote_app: a bridge's blocking run in an application on another machine.

The "other machine" is ``test_remote_workspace``'s: a folder of this one behind a stand-in connection, its commands run
for real. Python stands in for the application.
"""

import json
import os
import stat
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_blend_file import TestTheFilesItReads as _BlendFiles  # noqa: E402
from test_remote_workspace import _Case  # noqa: E402

import pythontk  # noqa: E402
from pythontk import (  # noqa: E402
    AppLauncher,
    AppSpec,
    CancelScope,
    HandoffManifest,
    OperationCancelled,
    Payload,
    RemoteApp,
    RemotePaths,
    RemoteWorkspace,
    ScriptLaunchBridge,
    ScriptLaunchSpec,
    ScriptRunner,
    ScriptTemplate,
    SAVE_AS,
    SSHClient,
    TempArtifacts,
)


class TestPathsToldOnEachSide(unittest.TestCase):
    ROOT = "C:\\work\\room" if os.name == "nt" else "/work/room"

    def test_a_path_is_told_as_the_side_that_reads_it_has_it(self):
        paths = RemotePaths([(self.ROOT, "M:/jobs/a"), (os.path.join(self.ROOT, "maps"), "M:/media/m1")])
        inner = os.path.join(self.ROOT, "maps", "wood 1.png")
        self.assertEqual(paths.there(inner), "M:/media/m1/wood 1.png")
        self.assertEqual(paths.there({"a": [self.ROOT, 3]}), {"a": ["M:/jobs/a", 3]})
        self.assertEqual(paths.there(self.ROOT + "s"), self.ROOT + "s")
        self.assertEqual(paths.here("M:/media/m1/wood 1.png"), inner.replace(os.sep, "/"))

    def test_a_text_file_is_told_as_here_and_a_binary_one_stays(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            text, binary = Path(folder, "a.json"), Path(folder, "b.bin")
            text.write_text('{"map": "M:/jobs/a/x.exr", "again": "M:\\\\jobs\\\\a\\\\y.exr"}', encoding="utf-8")
            binary.write_bytes(b"\0M:/jobs/a/x.exr")
            paths = RemotePaths([(self.ROOT, "M:/jobs/a")])
            for path in (text, binary):
                paths.file_here(str(path))
            said = json.loads(text.read_text(encoding="utf-8"))
            self.assertEqual({k: os.path.normpath(v.replace("\\", "/")) for k, v in said.items()}, {"map": os.path.join(self.ROOT, "x.exr"), "again": os.path.join(self.ROOT, "y.exr")})
            self.assertEqual(binary.read_bytes(), b"\0M:/jobs/a/x.exr")


    def test_a_text_names_the_paths_that_are_a_quoted_text_of_it(self):
        import tempfile

        spelled = json.dumps(os.path.join(self.ROOT, "caf\u00e9 1.png"), ensure_ascii=False)
        with tempfile.TemporaryDirectory() as folder:
            for encoding in ("utf-8", "cp1252"):
                text = Path(folder, "a.txt")
                text.write_bytes(f'a "b" {spelled} c "see {self.ROOT}" "{{\\"d\\": \\"{self.ROOT}\\"}}"'.encode(encoding))
                with patch("locale.getpreferredencoding", return_value="cp1252"):
                    self.assertEqual(list(RemotePaths.named(str(text))), [os.path.join(self.ROOT, "caf\u00e9 1.png")], encoding)
                    RemotePaths([(self.ROOT, "M:/a")]).file_there(str(text), RemotePaths.named(str(text)))
                told = text.read_bytes().decode(encoding)
                self.assertIn('"M:/a/caf\u00e9 1.png"', told)
                self.assertIn(f'\\"{self.ROOT}\\"', told)
            Path(folder, "b.bin").write_bytes(b"\0" + spelled.encode())
            self.assertEqual(RemotePaths.named(os.path.join(folder, "b.bin")), {})

    def test_a_relative_name_is_the_file_it_opens_from_the_folders_it_starts_in(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            for name in ("images/wood.png", "images/sub/a.png", "images/tile.1001.png"):
                Path(folder, name).parent.mkdir(parents=True, exist_ok=True)
                Path(folder, name).write_text(name)
            text = Path(folder, "a.txt")
            names = {
                "images/wood.png": "images/wood.png",
                "wood.png": "images/wood.png",
                "C:/gone//images/sub/a.png": "images/sub/a.png",  # a project that moved, as one application spells it
                "tile.<UDIM>.png": "images/tile.<UDIM>.png",
                "$PTK_TEXTURES/wood.png": "images/wood.png",
            }
            others = ["node.out", "images", "images/missing.png", ".ftn", "wood"]
            text.write_text("\n".join(f'set "{name}";' for name in (*names, *others)), encoding="utf-8")
            with patch.dict(os.environ, PTK_TEXTURES=str(Path(folder, "images"))):
                found = RemotePaths.named(str(text), [folder, os.path.join(folder, "images")])
                self.assertEqual(
                    {said: os.path.relpath(path, folder).replace(os.sep, "/") for said, path in found.items()}, names
                )
                RemotePaths([(folder, "M:/a")]).file_there(str(text), found)
            self.assertEqual(
                [line.split('"')[1] for line in text.read_text(encoding="utf-8").splitlines()],
                [f"M:/a/{path}" for path in names.values()] + others,
            )

    def test_a_key_of_a_document_names_no_file_and_its_value_does(self):
        """A record keyed by a map's bare name was told as the map's whole path, so its reader found no claim on it."""
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "wood.exr").write_text("m")
            text, whole = Path(folder, "a.json"), Path(folder, "wood.exr").as_posix()
            text.write_text(json.dumps({"wood.exr": ["a"], "map": "wood.exr", whole: 1}), encoding="utf-8")
            RemotePaths([(folder, "M:/a")]).file_there(str(text), RemotePaths.named(str(text), [folder]))
            self.assertEqual(json.loads(text.read_text()), {"wood.exr": ["a"], "map": "M:/a/wood.exr", "M:/a/wood.exr": 1})

    def test_a_path_told_is_not_told_again_by_a_shorter_pair(self):
        """Where the other machine's workspace stands under a folder that is a pair here too."""
        home = "C:/Users/me" if os.name == "nt" else "/home/me"
        paths = RemotePaths([(home, home + "/ptk/media/a/b"), (home + "/art", home + "/ptk/runs/1/in0")])
        self.assertEqual(paths.there(home + "/art/room.blend"), home + "/ptk/runs/1/in0/room.blend")
        self.assertEqual(paths.there(f'"{home}/x.png" "{home}/art"'), f'"{home}/ptk/media/a/b/x.png" "{home}/ptk/runs/1/in0"')
        self.assertEqual(paths.here(home + "/ptk/runs/1/in0/room.blend"), home + "/art/room.blend")

    def test_each_path_of_a_list_in_one_text_is_told(self):
        paths = RemotePaths([("C:/work", "M:/a")])
        self.assertEqual(paths.there("C:/work/x y.png;C:\\work\\b; C:/works"), "M:/a/x y.png;M:/a/b; C:/works")
        self.assertEqual(paths.here("M:/a/x.png;M:/a/b"), "C:/work/x.png;C:/work/b")

    def test_a_folder_named_with_a_slash_at_its_end_keeps_it(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            text = Path(folder, "a.json")
            text.write_text(json.dumps({"dir": Path(folder).as_posix() + "/", "same": Path(folder).as_posix()}), encoding="utf-8")
            RemotePaths([(folder, "M:/a")]).file_there(str(text), RemotePaths.named(str(text)))
            self.assertEqual(json.loads(text.read_text()), {"dir": "M:/a/", "same": "M:/a"})

    def test_a_path_that_goes_up_a_folder_is_told(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            text = Path(folder, "a.txt")
            text.write_text(f'set "{Path(folder).as_posix()}/scenes/../maps/wood.png";', encoding="utf-8")
            RemotePaths([(os.path.join(folder, "maps"), "M:/a")]).file_there(str(text), RemotePaths.named(str(text)))
            self.assertEqual(text.read_text(), 'set "M:/a/wood.png";')

    def test_the_other_machine_s_folder_is_found_in_a_text_of_any_encoding(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            for encoding in ("cp1252", "utf-8"):
                text = Path(folder, "a.ma")
                text.write_bytes(f'//Codeset: {encoding[2:] if encoding[0] == "c" else encoding}\nset "M:/Jos\u00e9/a/x.png";\n'.encode(encoding))
                RemotePaths([(self.ROOT, "M:/Jos\u00e9/a")]).file_here(str(text))
                self.assertIn(os.path.join(self.ROOT, "x.png").replace(os.sep, "/"), text.read_bytes().decode(encoding), encoding)

    def test_a_folder_spelled_two_ways_is_told_as_the_first(self):
        long, short = ("C:\\\u2605", "C:\\A3F2~1") if os.name == "nt" else ("/\u2605", "/A3F2~1")
        paths = RemotePaths([(long, "M:/jobs/a"), (short, "M:/jobs/a")])
        self.assertEqual([paths.there(os.path.join(f, "x.png")) for f in (long, short)], ["M:/jobs/a/x.png"] * 2)
        self.assertEqual(paths.here("M:/jobs/a/x.png"), os.path.join(long, "x.png").replace(os.sep, "/"))

    def test_a_text_that_states_its_encoding_is_told_in_it(self):
        import tempfile

        root = self.ROOT + " \u00e9"
        with tempfile.TemporaryDirectory() as folder:
            for head, encoding in (("//Codeset: 1252", "cp1252"), ("# coding: latin-1", "latin-1"), ("{", "utf-8")):
                text = Path(folder, "a.txt")
                text.write_bytes(f'{head}\nset "M:/jobs/a/x.png";\n'.encode("ascii"))
                RemotePaths([(root, "M:/jobs/a")]).file_here(str(text))
                self.assertIn(os.path.join(root, "x.png").replace(os.sep, "/"), text.read_bytes().decode(encoding), head)


class _RemoteCase(_Case):
    def setUp(self):
        super().setUp()
        named = patch.object(RemoteWorkspace, "named", return_value=self.remote)
        self.named = named.start()
        self.addCleanup(named.stop)
        self.app = RemoteApp("box", "python")

    def run_script(self, body, app=None, out="out/result.txt", **options):
        artifact = self.here / out
        artifact.parent.mkdir(parents=True, exist_ok=True)
        head = f"import os, sys, json\nOUT = {str(artifact)!r}\n"
        return ScriptRunner.run_script_to_artifact(app or self.app, head + textwrap.dedent(body), artifact=str(artifact), **options)

    def travelled(self):
        """The names of every file the machine was sent or made, its records and the names that only stand here left out."""
        return {
            p.name
            for p in self.there.rglob("*")
            if p.is_file() and p.stat().st_size and not p.relative_to(self.there).parts[0].startswith(".")
        }


class TestAScriptRunsThere(_RemoteCase):
    def test_what_it_reads_goes_there_and_what_it_writes_comes_home(self):
        source = self.put("in/scene.txt", "a cube")
        result = self.run_script(
            f"""
            SOURCE = {str(source)!r}
            open(OUT, "w").write(open(SOURCE).read() + " | " + SOURCE.replace(os.sep, "/"))
            print("read", SOURCE)
            """,
            self.app.reading(source),
        )
        self.named.assert_called_once_with("box")
        said, read = Path(result.artifact).read_text().split(" | ")
        self.assertEqual(said, "a cube")
        # It ran on the machine's own copy, and its text came home naming the file here.
        self.assertEqual(os.path.normcase(os.path.normpath(read)), os.path.normcase(str(source)))
        self.assertIn("read", result.output)
        self.assertNotIn(self.there.as_posix(), result.output.replace("\\", "/"))
        self.assertTrue(self.client.sent)

    def test_what_it_makes_beside_its_artifact_and_in_a_named_folder_comes_home(self):
        maps = self.here / "project" / "maps"
        maps.mkdir(parents=True)
        self.put("project/maps/old_lightmap.exr", "old")
        self.put("project/maps/private.txt", "stays")
        self.run_script(
            f"""
            MAPS = {str(maps)!r}
            open(os.path.join(MAPS, "old_lightmap.exr"), "w").write("new")
            os.makedirs(os.path.join(MAPS, "sub"))
            open(os.path.join(MAPS, "sub", "b.exr"), "w").write("b")
            open(os.path.join(os.path.dirname(OUT), "probe.txt"), "w").write("p")
            json.dump({{"map": os.path.join(MAPS, "old_lightmap.exr")}}, open(OUT, "w"))
            """,
            self.app.writing(maps),
            out="out/back.json",
        )
        self.assertEqual((maps / "old_lightmap.exr").read_text(), "new")  # as a run here writes over it
        self.assertEqual((maps / "sub" / "b.exr").read_text(), "b")
        self.assertEqual((self.here / "out" / "probe.txt").read_text(), "p")
        told = json.loads((self.here / "out" / "back.json").read_text())["map"]
        self.assertTrue(os.path.samefile(told, maps / "old_lightmap.exr"), told)
        self.assertNotIn("private.txt", self.travelled())  # a folder it writes to is not sent

    def test_a_folder_it_reads_travels_whole(self):
        self.put("kit/a.txt", "a")
        self.put("kit/deep/b.txt", "b")
        kit = self.here / "kit"
        self.run_script(
            f"""
            KIT = {str(kit)!r}
            open(OUT, "w").write(open(os.path.join(KIT, "a.txt")).read() + open(os.path.join(KIT, "deep", "b.txt")).read())
            """,
            self.app.reading(kit),
        )
        self.assertEqual((self.here / "out" / "result.txt").read_text(), "ab")

    def test_our_packages_travel_as_they_are_now(self):
        self.put("src/ourkit/__init__.py", "WORD = 'sent'\nWHERE = __file__\n")
        lines = ScriptTemplate.import_text({"ourkit": str(self.here / "src")})
        app = self.app.importing({"ourkit": str(self.here / "src")})
        artifact = self.here / "o.txt"
        script = lines + f"import ourkit\nopen({str(artifact)!r}, 'w').write(ourkit.WORD + '\\0' + ourkit.WHERE)\n"
        ScriptRunner.run_script_to_artifact(app, script, artifact=str(artifact))
        word, where = artifact.read_text().split("\0")
        self.assertEqual(word, "sent")
        self.assertIn(self.there.name + "/packages", where.replace("\\", "/"))

    def test_it_is_given_what_the_caller_adds_to_the_environment_and_nothing_else_of_it(self):
        with patch.dict(os.environ, {"ONLY_HERE": "1"}):
            self.run_script(
                'open(OUT, "w").write(os.environ.get("ADDED", "") + os.environ.get("ONLY_HERE", "none"))',
                env={**os.environ, "ONLY_HERE": "1", "ADDED": "yes "},
            )
        # The loopback's child inherits this process's variables, so what was handed over is read in the job's lines.
        self.assertTrue((self.here / "out" / "result.txt").read_text().startswith("yes "))
        self.assertFalse([text for text in self.handed if "ONLY_HERE" in text])

    @unittest.skipUnless(os.name == "nt", "a variable's name has one spelling elsewhere")
    def test_a_variable_this_process_spells_otherwise_stays_here(self):
        """``os.environ`` names each in capitals and the process's own block does not: its ``Path`` went there."""
        with patch.object(AppLauncher, "process_environ", return_value={"Path": "C:/here", "Studio_Token": "s"}):
            self.assertEqual(self.app._added({"PATH": "C:/here", "STUDIO_TOKEN": "s", "ADDED": "1"}), {"ADDED": "1"})

    @unittest.skipUnless(os.name == "nt", "short names are Windows'")
    def test_a_temp_folder_spelled_by_its_short_name_is_told(self):
        import ctypes

        (self.here / "averylongfoldername").mkdir()
        short = ctypes.create_unicode_buffer(600)
        ctypes.windll.kernel32.GetShortPathNameW(str(self.here / "averylongfoldername"), short, 600)
        if "~" not in os.path.basename(short.value):
            self.skipTest("no short names on this drive")
        with patch.dict(os.environ, {TempArtifacts.ROOT_ENV_VAR: short.value}):
            source = Path(TempArtifacts.root(), "cube.txt")
            source.write_text("cube")
            self.assertIn("~", str(source))
            with patch.object(self.remote, "run", side_effect=self.remote.run) as run:
                self.run_script(f'SOURCE = {str(source)!r}\nopen(OUT, "w").write(open(SOURCE).read() + SOURCE[::-1])', self.app.reading(source))
        said = (self.here / "out" / "result.txt").read_text()
        self.assertEqual(said[:4], "cube")
        for path in (said[:3:-1], run.call_args.args[0][-1]):  # what the script opened, and the script itself
            self.assertIn(self.there.name + "/runs/", path.replace("\\", "/"))

    def test_what_it_makes_beside_a_file_it_reads_comes_home_each_time(self):
        """The folder a scene's textures stand in there is shared by the runs that read them: a second run found what
        the first had made, made nothing, and none of it came home."""
        texture, made = self.put("tex/wood.png", "wood"), self.here / "tex" / "wood_packed.png"
        scene = self.put("a.scene", f'set "{texture.as_posix()}";')
        body = f"""
            made = os.path.join(os.path.dirname(open({str(scene)!r}).read().split('"')[1]), "wood_packed.png")
            if not os.path.isfile(made):
                open(made, "w").write("packed")
            open(OUT, "w").write("x")
        """
        for turn in (1, 2):
            self.run_script(body, self.app.reading(scene))
            self.assertEqual(made.read_text(), "packed", turn)
            made.unlink()

    def test_a_text_that_is_read_only_here_is_read_there(self):
        scene = self.put("a.scene", f'set "{self.put("wood.png", "wood").as_posix()}";')
        os.chmod(scene, stat.S_IREAD)
        self.addCleanup(os.chmod, scene, stat.S_IWRITE | stat.S_IREAD)
        body = f"""open(OUT, "w").write(open(open({str(scene)!r}).read().split('"')[1]).read())"""
        self.run_script(body, self.app.reading(scene))
        self.assertEqual((self.here / "out" / "result.txt").read_text(), "wood")

    def test_a_cancel_while_its_files_travel_ends_it_there(self):
        """A person's Esc was read once the application ran: every file was sent first."""
        for n in range(20):
            self.put(f"kit/{n}.bin", "x" * 1000)
        for way in ("scope", "on_output"):
            asked, scope = [], CancelScope()

            def heard(line, asked=asked):
                asked.append(line)
                return False if way == "on_output" else None

            with self.subTest(way), patch.object(self.remote, "run", side_effect=AssertionError("it ran")), scope:
                bring = self.remote._bring

                def cancels(*args, bring=bring, scope=scope):
                    if way == "scope":
                        scope.cancel("Esc")
                    return bring(*args)

                with patch.object(self.remote, "_bring", side_effect=cancels), self.assertRaises(OperationCancelled):
                    self.run_script('open(OUT, "w").write("x")', self.app.reading(self.here / "kit"), on_output=heard)
            self.assertEqual(self.travelled(), set(), way)

    def test_a_failed_run_says_what_it_said_there_as_here(self):
        source = self.put("in/scene.txt", "x")
        with self.assertRaises(RuntimeError) as raised:
            self.run_script(f"raise ValueError('cannot read ' + {str(source)!r}.replace(os.sep, '/'))", self.app.reading(source))
        error = raised.exception
        self.assertIn("python on box", str(error))
        self.assertEqual(os.path.normpath(error.summary[len("cannot read ") :]), str(source))
        self.assertFalse((self.here / "out" / "result.txt").exists())

    def test_the_run_is_stopped_there_too(self):
        with self.assertRaises(OperationCancelled):
            self.run_script("import time; print('going', flush=True); time.sleep(60)", on_output=lambda line: not (line or "").startswith("going"))
        scope = CancelScope()
        with scope:
            scope.cancel("enough")
            with self.assertRaises(OperationCancelled):
                self.run_script("import time; time.sleep(60)")
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_script("import time; time.sleep(60)", timeout=1)

    def test_progress_comes_a_line_at_a_time(self):
        lines = []
        self.run_script(
            """
            for i in range(3): print("::progress:: %d/3 step" % (i + 1), flush=True)
            open(OUT, "w").write("x")
            """,
            on_output=lambda line: lines.append(line) if line else None,
        )
        self.assertEqual([line.strip() for line in lines if line.strip()], [f"::progress:: {i}/3 step" for i in (1, 2, 3)])

    def test_nothing_of_a_run_that_ended_well_stays_there_but_what_the_next_one_uses(self):
        source = self.put("in/scene.txt", "x")
        self.run_script('open(OUT, "w").write("x")', self.app.reading(source))
        self.assertNotIn("scene.txt", self.travelled())
        notes = self.there / RemoteWorkspace._SENT
        self.assertEqual([p.name for p in notes.iterdir()] if notes.is_dir() else [], [])  # no note of it either

    def setUp(self):
        super().setUp()
        self.handed = []
        write = self.remote._script

        def script(command, cwd, values, *rest):
            self.handed.append(json.dumps(values))
            return write(command, cwd, values, *rest)

        self.remote._script = script


    def test_a_name_that_stands_here_is_taken_there(self):
        """A script that leaves another's file alone has to see it, though nothing of it is sent."""
        self.put("project/maps/crate.exr", "another scene's")
        scene = self.put("tmp/send.scene", f'set "{(self.here / "tex" / "wood.png").as_posix()}";')
        self.put("tex/wood.png", "wood")
        self.put("tex/crate.exr", "another scene's too")
        body = f"""
            for folder in ({str(self.here / "project" / "maps")!r}, {str(self.here / "tex")!r}):
                name = "crate.exr"
                while os.path.exists(os.path.join(folder, name)):
                    name = "_" + name
                open(os.path.join(folder, name), "w").write("this one's")
            open(OUT, "w").write("x")
        """
        self.run_script(body, self.app.reading(scene).writing(self.here / "project" / "maps"))
        for folder, others in (("project/maps", "another scene's"), ("tex", "another scene's too")):
            self.assertEqual((self.here / folder / "crate.exr").read_text(), others)
            self.assertEqual((self.here / folder / "_crate.exr").read_text(), "this one's")

    def test_a_folder_it_reads_and_writes_travels_whole_and_what_it_changes_comes_home(self):
        media = self.here / "project" / "media"
        self.put("project/media/kept.png", "kept")
        self.put("project/media/sub/old.png", "old")
        body = f"""
            MEDIA = {str(media)!r}
            found = [open(os.path.join(MEDIA, *n)).read() for n in (("kept.png",), ("sub", "old.png"))]
            open(os.path.join(MEDIA, "sub", "old.png"), "w").write("changed")
            open(os.path.join(MEDIA, "new.png"), "w").write("new")
            open(OUT, "w").write(" ".join(found))
        """
        result = self.run_script(body, self.app.reading(media).writing(media))
        self.assertEqual(Path(result.artifact).read_text(), "kept old")
        self.assertEqual({p.relative_to(media).as_posix(): p.read_text() for p in media.rglob("*") if p.is_file()},
                         {"kept.png": "kept", "sub/old.png": "changed", "new.png": "new"})

    def test_a_folder_it_reads_and_writes_that_holds_nothing_costs_no_result(self):
        media = self.here / "project" / "media"
        media.mkdir(parents=True)
        body = f"""
            open(os.path.join({str(media)!r}, "new.png"), "w").write("new")
            open(OUT, "w").write("made")
        """
        result = self.run_script(body, self.app.reading(media).writing(media))
        self.assertEqual(Path(result.artifact).read_text(), "made")
        self.assertEqual((media / "new.png").read_text(), "new")

    def test_a_folder_it_reads_and_writes_is_its_own_there(self):
        """It was the one every run that reads the same files shares, and what one made lay there for the next."""
        media = self.put("project/media/kept.png", "kept").parent
        body = f"""
            open(os.path.join({str(media)!r}, "new.png"), "w").write("new")
            open(OUT, "w").write({str(media)!r})
        """
        with patch.object(RemotePaths, "file_here"):  # its text as it stood there
            result = self.run_script(body, self.app.reading(media).writing(media))
        self.assertIn("/runs/", Path(result.artifact).read_text().replace("\\", "/"))

    def test_a_name_in_a_folder_of_one_it_writes_to_is_taken_there_too(self):
        """A script that takes the next free name wrote over the file here that has it."""
        taken = self.put("maps/set/lit.txt", "another scene's")
        body = f"""
            at = os.path.join({str(taken.parent.parent)!r}, "set", "lit.txt")
            at = at.replace("lit", "lit_1") if os.path.exists(at) else at
            os.makedirs(os.path.dirname(at), exist_ok=True)
            open(at, "w").write("new")
            open(OUT, "w").write("made")
        """
        self.run_script(body, self.app.writing(taken.parent.parent))
        self.assertEqual(taken.read_text(), "another scene's")
        self.assertEqual((taken.parent / "lit_1.txt").read_text(), "new")

    def test_of_a_folder_with_very_many_files_below_it_only_its_own_are_named(self):
        """A person's whole Documents, say: every file below it would be made there by name."""
        documents = self.put("documents/own.txt", "own").parent
        for number in range(4):
            self.put(f"documents/deep/{number}.txt", "deep")
        body = f"""
            DOCUMENTS = {str(documents)!r}
            json.dump([os.path.exists(os.path.join(DOCUMENTS, *name)) for name in (["own.txt"], ["deep", "0.txt"])], open(OUT, "w"))
        """
        for most, named in ((5, [True, True]), (4, [True, False])):
            with self.subTest(most=most), patch.object(RemoteApp, "MOST_NAMED", most):
                result = self.run_script(body, self.app.writing(documents))
                self.assertEqual(json.loads(Path(result.artifact).read_text()), named)

    def test_a_file_it_gives_another_name_keeps_what_it_holds_here(self):
        """Only its name was there, so the backup a script made of it came home empty, and the file was written over."""
        maps = self.put("maps/lit.txt", "yesterday's").parent
        self.put("maps/set/low.txt", "low")
        body = f"""
            MAPS = {str(maps)!r}
            os.rename(os.path.join(MAPS, "lit.txt"), os.path.join(MAPS, "lit_backup.txt"))
            os.rename(os.path.join(MAPS, "set", "low.txt"), os.path.join(MAPS, "low_backup.txt"))
            open(os.path.join(MAPS, "lit.txt"), "w").write("today's")
            open(os.path.join(MAPS, "empty.txt"), "w").close()
            open(OUT, "w").write("made")
        """
        self.run_script(body, self.app.writing(maps))
        held = {name: (maps / name).read_text() for name in ("lit.txt", "lit_backup.txt", "low_backup.txt", "empty.txt")}
        self.assertEqual(held, {"lit.txt": "today's", "lit_backup.txt": "yesterday's", "low_backup.txt": "low", "empty.txt": ""})

    def test_what_it_writes_by_the_path_of_a_folder_around_comes_home(self):
        kit = self.put("kit/a.txt", "a").parent
        self.put("kit/maps/old.txt", "old")
        body = f"""
            KIT = {str(kit)!r}
            said = [open(os.path.join(KIT, *name.split("/"))).read() for name in ("a.txt", "maps/old.txt")]
            open(os.path.join(KIT, "maps", "new.txt"), "w").write("new")
            open(OUT, "w").write(" ".join(said))
        """
        for app, out in ((self.app.reading(kit).writing(kit / "maps"), "out/r.txt"), (self.app.reading(kit), "kit/maps/r.txt")):
            with self.subTest(out=out):
                result = self.run_script(body, app, out=out)
                self.assertEqual(Path(result.artifact).read_text(), "a old")
                self.assertEqual((kit / "maps" / "new.txt").read_text(), "new")
                (kit / "maps" / "new.txt").unlink()

    def test_a_folder_it_reads_is_whole_by_the_path_of_one_it_writes_to(self):
        project = self.put("project/tex/wood/a.txt", "a").parents[2]
        self.put("project/tex/other.txt", "only its name")
        body = f"""
            PROJECT = {str(project)!r}
            open(OUT, "w").write(open(os.path.join(PROJECT, "tex", "wood", "a.txt")).read())
        """
        result = self.run_script(body, self.app.reading(project / "tex" / "wood").writing(project))
        self.assertEqual(Path(result.artifact).read_text(), "a")
        self.assertNotIn("other.txt", self.travelled())

    def test_a_folder_it_reads_is_whole_whatever_else_names_it(self):
        for name in ("kit/a.png", "kit/b.png", "kit/out/c.png"):
            self.put(name, name)
        kit = self.here / "kit"
        document = self.put("doc/kit.json", json.dumps({"map": str(kit / "a.png")}))
        body = f"""
            KIT = {str(kit)!r}
            json.dump([open(os.path.join(KIT, *name.split("/"))).read() for name in ("a.png", "b.png", "out/c.png")], open(OUT, "w"))
        """
        for out in ("elsewhere/r.json", "kit/r.json", "kit/out/r.json"):
            with self.subTest(out=out):
                result = self.run_script(body, self.app.reading(kit, document), out=out)
                self.assertEqual(json.loads(Path(result.artifact).read_text()), ["kit/a.png", "kit/b.png", "kit/out/c.png"])

    def test_a_file_here_that_cannot_be_replaced_fails_the_run_and_says_where_its_work_is(self):
        """As a run here that could not write it; the work is kept there, and no artifact says it went well."""
        held = self.put("project/maps/lit.exr", "old")
        os.chmod(held, stat.S_IREAD)
        self.addCleanup(os.chmod, held, stat.S_IWRITE | stat.S_IREAD)
        body = f'open({str(held)!r}, "w").write("new")\nopen(OUT, "w").write("x")'
        with self.assertLogs("pythontk.core_utils.handoff.remote_app", "WARNING") as said, self.assertRaises(PermissionError):
            self.run_script(body, self.app.writing(held.parent))
        self.assertFalse((self.here / "out" / "result.txt").exists())
        kept = next((self.there / "runs").iterdir())
        self.assertIn(kept.name, "".join(said.output))
        self.assertTrue(list(kept.rglob("lit.exr")))

    @unittest.skipUnless(os.name == "nt", "a drive of its own is Windows'")
    def test_a_texture_at_the_root_of_a_drive_travels(self):
        """A drive's own folder holds everything on it, so its files are told apart one by one."""
        drive = next(f"{letter}:" for letter in "ZYXWVUTSRQPN" if not os.path.exists(f"{letter}:\\"))
        (self.here / "disk").mkdir()
        self.put("disk/wood.png", "wood")
        subprocess.run(["subst", drive, str(self.here / "disk")], check=True)
        self.addCleanup(subprocess.run, ["subst", drive, "/D"], check=True)
        scene = self.put("a.txt", f'set "{drive}/wood.png";')
        self.run_script(
            f"""
            NAME = open({str(scene)!r}).read().split('"')[1]
            open(OUT, "w").write(open(NAME).read())
            """,
            self.app.reading(scene),
        )
        self.assertEqual((self.here / "out" / "result.txt").read_text(), "wood")

    @unittest.skipUnless(os.name == "nt", "a variable the process has and Python's own record of them has not")
    def test_a_variable_the_application_set_itself_stays_here(self):
        import ctypes

        ctypes.windll.kernel32.SetEnvironmentVariableW("PTK_ONLY_HERE", "C:/this/machine")
        self.addCleanup(ctypes.windll.kernel32.SetEnvironmentVariableW, "PTK_ONLY_HERE", None)
        with patch.object(self.remote, "run", side_effect=self.remote.run) as run:
            self.run_script('open(OUT, "w").write("x")')
        self.assertNotIn("PTK_ONLY_HERE", run.call_args.kwargs["env"])

    @unittest.skipUnless(os.name == "nt", "short names are Windows'")
    def test_a_folder_the_code_page_cannot_hold_is_one_folder_however_it_is_spelled(self):
        root = self.here / "\u2605 project"
        root.mkdir()
        short = ScriptTemplate.child_path(str(root))
        if short == root.as_posix():
            self.skipTest("the volume keeps no short names, or the code page holds these letters")
        source = root / "in.txt"
        source.write_text("a cube")
        artifact = root / "result.txt"
        body = f"import os\nopen({short + '/result.txt'!r}, 'w').write(open({short + '/in.txt'!r}).read() + '|' + {str(root)!r})"
        ScriptRunner.run_script_to_artifact(self.app.reading(short + "/in.txt"), body, artifact=str(artifact))
        self.assertEqual(artifact.read_text(encoding="utf-8").replace("\\", "/"), "a cube|" + root.as_posix())


class TestASceneItReads(_RemoteCase):
    """A scene is a text that names files, each as a quoted text of its own, whatever its format."""

    SCENE = 'node "wood" ".ftn" "{wood}";\nnode "tiles" ".ftn" "{tiles}";\nnode "gone" ".ftn" "{gone}";\n' + (
        'note "said" "{{\\"from\\": \\"{wood}\\"}}";\n'  # a text within a text is a record: no file it reads
    )

    def setUp(self):
        super().setUp()
        tex = self.here / "tex"
        for name in ("wood.png", "tile.1001.png", "tile.1002.png", "unused.png"):
            self.put(f"tex/{name}", name)
        self.paths = {k: (tex / n).as_posix() for k, n in (("wood", "wood.png"), ("tiles", "tile.1001.png"), ("gone", "gone.png"))}
        self.scene = self.put("tmp/send.scene", self.SCENE.format(**self.paths))
        self.put("tmp/send.request.json", json.dumps({"reads": self.paths["wood"]}))
        self.family = [self.scene, self.here / "tmp" / "send.request.json"]
        self.before = self.scene.read_text()

    BODY = """
        SCENE = {scene!r}
        names = [line.split('"')[-2] for line in open(SCENE) if ".ftn" in line]
        beside = json.load(open(SCENE.replace(".scene", ".request.json")))["reads"]
        found = [os.path.isfile(n) for n in names] + [os.path.isfile(beside), os.path.isfile(names[1].replace("1001", "1002"))]
        json.dump({{"note": open(SCENE).read().split("note")[1], "found": found}}, open(OUT, "w"))
        open(os.path.join(os.path.dirname(names[0]), "wood_lightmap.exr"), "w").write("lit") if os.path.isdir(os.path.dirname(names[0])) else None
    """

    def test_the_files_it_names_travel_every_tile_of_them_and_no_other(self):
        result = self.run_script(self.BODY.format(scene=str(self.scene)), self.app.reading(*self.family), out="out/r.json")
        said = json.loads(Path(result.artifact).read_text())
        self.assertEqual(said["found"], [True, True, False, True, True])
        self.assertIn(self.paths["wood"], said["note"])
        self.assertNotIn("unused.png", self.travelled())
        self.assertEqual(self.scene.read_text(), self.before)  # the scene here is not rewritten
        # A map saved beside the textures there comes home beside the ones here; the textures do not come back.
        self.assertEqual((self.here / "tex" / "wood_lightmap.exr").read_text(), "lit")

    def test_a_file_it_names_and_writes_over_comes_home_and_an_edit_made_here_meanwhile_stays(self):
        """A second bake: the scene shows the first one's map, in the folder the new one goes to."""
        baked, wood = self.here / "tex" / "wood.png", self.here / "tex" / "tile.1001.png"
        for app in (self.app.reading(*self.family).writing(baked.parent), self.app.reading(*self.family)):
            baked.write_text("the first bake")

            def painted_here(line, edit=wood):
                if line:
                    edit.write_text("painted")

            body = f'open({str(baked)!r}, "w").write("the second")\nprint("baked", flush=True)\nopen(OUT, "w").write("x")'
            self.run_script(body, app, out="out/r.txt", on_output=painted_here)
            self.assertEqual((baked.read_text(), wood.read_text()), ("the second", "painted"))

    def test_the_file_it_is_to_write_never_travels(self):
        """One an earlier run left here is not taken for this one's."""
        old = self.put("tex/r.txt", "the last run's")
        self.put("tmp/send.request.json", json.dumps({"out": str(old), "reads": self.paths["wood"]}))
        app = self.app.reading(*self.family, old)
        with self.assertLogs("pythontk.core_utils.handoff.remote_app", "WARNING") as said, self.assertRaises(RuntimeError):
            self.run_script("pass", app, out="tex/r.txt")
        self.assertNotIn("is not here", "".join(said.output))
        self.assertNotIn("r.txt", self.travelled())
        self.run_script('open(OUT, "w").write(str(os.path.isfile(OUT)))', app, out="tex/r.txt")
        self.assertEqual(old.read_text(), "True")  # the file it had just opened, on the machine and then here

    def test_two_files_of_one_name_size_and_time_are_two(self):
        first, second = self.put("a/color.png", "RED_"), self.put("b/color.png", "BLUE")
        for path in (first, second):
            os.utime(path, (1700000000, 1700000000))
        scene = self.put("tmp/two.scene", f'set "{first.as_posix()}";\nset "{second.as_posix()}";')
        body = f"""
            names = [line.split('"')[1] for line in open({str(scene)!r})]
            open(OUT, "w").write("|".join([*(open(n).read() for n in names), *names]))
        """
        result = self.run_script(body, self.app.reading(scene))
        self.assertEqual(Path(result.artifact).read_text().split("|"), ["RED_", "BLUE", first.as_posix(), second.as_posix()])

    def test_the_scene_a_transfer_was_taken_from_stays_and_what_it_names_from_there_travels(self):
        """A payload is a scene's: its relative names start in that scene's project, and the scene is no file it reads."""
        self.put("proj/workspace.mel", 'workspace -fr "sourceImages" "images";\n')
        source = self.put("proj/scenes/hero.scene", "the scene itself")
        self.put("proj/images/tex.png", "tex")
        payload = self.put("tmp/hero.scene", 'set "images/tex.png";\nset "tex.png";\nset "images/none.png";')
        HandoffManifest.build(source={"path": source.as_posix()}).write(str(payload))
        body = f"""
            names = [line.split('"')[1] for line in open({str(payload)!r}) if line.startswith("set")]
            beside = [n for n in os.listdir({str(payload.parent)!r}) if n.endswith(".json")]
            said = json.dumps([open(os.path.join({str(payload.parent)!r}, n)).read() for n in beside])
            open(OUT, "w").write(json.dumps([[os.path.isfile(n) for n in names], said]))
        """
        result = self.run_script(body, self.app.reading(*(p for p in payload.parent.iterdir())))
        found, said = json.loads(Path(result.artifact).read_text())
        self.assertEqual(found, [True, True, False])
        self.assertIn(source.as_posix(), said)
        self.assertEqual({"hero.scene"} & {p.name for p in (self.there / "media").rglob("*") if p.is_file()}, set())

    def test_what_is_spelled_from_a_scene_s_project_is_spelled_from_the_one_here(self):
        """A record's path starts in the project its scene is in, and no project stands on the other machine."""
        self.put("proj/workspace.mel", "")
        scene = self.put("proj/scenes/shot/room.scene", "")
        body = f"""
            sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(pythontk.__file__)))!r})
            from pythontk import SceneStoreBase as store
            roots = [store.project_root_of(path) for path in ({str(scene)!r}, OUT)]
            open(OUT, "wb").write(b"\\0" + json.dumps([*roots, store.writer_stamp_of({str(scene)!r})]).encode())
        """
        for app in (self.app.reading(scene), sys.executable):
            result = self.run_script(body, app, out="proj/sent/r.bin")
            *roots, stamp = json.loads(Path(result.artifact).read_bytes().lstrip(b"\0"))
            self.assertEqual([Path(root) for root in roots], [self.here / "proj"] * 2)
            self.assertEqual(stamp, "scenes/shot/room.scene")

    def test_the_same_textures_are_sent_once(self):
        body = 'open(OUT, "w").write("x")'
        self.run_script(body, self.app.reading(*self.family))
        self.client.sent.clear()
        with patch.object(type(self.remote), "_bring", autospec=True, side_effect=type(self.remote)._bring) as bring:
            self.run_script(body, self.app.reading(*self.family))
        self.assertFalse([p for call in bring.call_args_list for p in call.args[3] if p.endswith(".png")])

    def test_a_script_tells_each_path_as_here_in_a_file_no_text_can_be_told_in(self):
        """A binary scene comes home as it was saved, so its script names the files where they are here."""
        body = f"""
            sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(pythontk.__file__)))!r})
            from pythontk import RemotePaths
            names = [line.split('"')[-2] for line in open({str(self.scene)!r}) if ".ftn" in line]
            here = RemotePaths.of_run()
            told = [here.here(name) for name in names]
            open(OUT, "wb").write(b"\\0" + "|".join([str(os.path.isfile(names[0])), *told]).encode())
        """
        for app in (self.app.reading(*self.family), sys.executable):  # here too: nothing to tell
            result = self.run_script(body, app, out="out/r.bin")
            opened, *told = Path(result.artifact).read_bytes().lstrip(b"\0").decode().split("|")
            self.assertEqual((opened, told), ("True", list(self.paths.values())))


class TestABinarySceneItReads(_RemoteCase):
    """A ``.blend`` says which files it names, and none of its words are told: the script that opens it does that."""

    def setUp(self):
        super().setUp()
        blend, self.sound = _BlendFiles().blend, str(self.put("sounds/beep.wav", "beep"))
        for name in ("tex/wood.png", "tex/tile.1001.png", "tex/tile.1002.png", "tex/unused.png", "lib/deep.png"):
            self.put(name, name)
        self.part = self.put("lib/part.blend", "")
        self.part.write_bytes(blend("5.0", [("Image", "//deep.png", "//../scene/room.blend")]))  # one names the other back
        self.scene = self.put("scene/room.blend", "")
        said = ("//../tex/wood.png", "//../tex/tile.<UDIM>.png", "//gone.png", "//../lib/part.blend")
        self.scene.write_bytes(blend("5.0", [("Image", *said), ("bSound", self.sound)]))

    def test_the_files_it_names_and_those_of_a_scene_it_links_travel_and_no_other(self):
        named = [self.sound, *(str(self.here / name) for name in ("tex/wood.png", "tex/tile.1002.png", "lib/part.blend", "lib/deep.png"))]
        body = f"""
            sys.path.insert(0, {os.path.dirname(os.path.dirname(os.path.abspath(pythontk.__file__)))!r})
            from pythontk import RemotePaths
            told = RemotePaths.of_run().there({named!r})
            same = open({str(self.scene)!r}, "rb").read() == bytes.fromhex({self.scene.read_bytes().hex()!r})
            json.dump([same, [os.path.getsize(path) > 0 for path in told]], open(OUT, "w"))
        """
        result = self.run_script(body, self.app.reading(self.scene), out="out/r.json")
        self.assertEqual(json.loads(Path(result.artifact).read_text()), [True, [True] * len(named)])
        self.assertNotIn("unused.png", self.travelled())

    def test_one_that_plays_a_simulation_from_files_is_refused_and_says_which(self):
        """The app there would simulate anew, or stand still: another motion, and nothing said of it."""
        self.put("lib/blendcache_part/cloth_000001_00.bphys", "c")
        with self.assertRaises(OSError) as refused:
            self.run_script('open(OUT, "w").write("x")', self.app.reading(self.scene))
        for said in ("part.blend", "blendcache_part", "this computer"):
            self.assertIn(said, str(refused.exception))
        self.assertFalse(self.travelled())

    def test_one_that_cannot_be_read_here_is_refused_and_says_how_to_go_on(self):
        self.part.write_bytes(b"\x28\xb5\x2f\xfd and no more")
        with self.assertRaises(OSError) as refused:
            self.run_script('open(OUT, "w").write("x")', self.app.reading(self.scene))
        for said in ("part.blend", "box", "zstandard", "without compression"):
            self.assertIn(said, str(refused.exception))
        self.assertFalse(self.travelled())


class TestABridgeRunsThere(_RemoteCase):
    """``bridge.run_on``: the one thing a panel sets."""

    def setUp(self):
        super().setUp()
        templates = self.here / "templates"
        self.put(
            "templates/_save_scene.py",
            "# Mode: save_as\nimport os\nLIBRARY = __LIBRARY__\n"
            'text = open(r"__PAYLOAD_PATH__").read() + open(LIBRARY).read()\n'
            'open(r"__OUT_PART__", "w").write(text)\nMAPS = __MAPS__\nos.makedirs(MAPS, exist_ok=True)\n'
            'open(os.path.join(MAPS, "lit.exr"), "w").write("m")\nos.replace(r"__OUT_PART__", r"__OUT_FILE__")\n',
        )
        library, case = self.put("lib/studio.hdr", " lit"), self

        class Bridge(ScriptLaunchBridge):
            spec = ScriptLaunchSpec(app=AppSpec(name="Python", not_found_msg="no app here"), template_dir=templates)
            # The executable that runs with no window has a name of its own; a machine's settings name the app.
            run_spec = ScriptLaunchSpec(app=AppSpec(name="pythonw", not_found_msg=""), template_dir=templates, modes=(SAVE_AS,))
            save_extensions = (".txt",)

            def params_defaults(self):
                return {"LIBRARY": str(library), "MAPS": str(case.here / "project" / "maps")}

            def _resolve_objects(self, objects):
                return list(objects or [])

            def _produce(self, objects, request):
                path = self._make_payload_path(".txt")
                Path(path).write_text("+".join(objects))
                return Payload(primary=path)

        self.bridge = Bridge()
        hosts = patch.object(RemoteWorkspace, "hosts", return_value={
            "box": {"programs": {"python": "py"}}, "other": {"programs": {"viewer": "v"}}, "bare": {},
        })
        # The connection is a stand-in here (_RemoteCase), so nothing it needs is asked for.
        for patched in (hosts, patch.object(SSHClient, "available", return_value=True)):
            patched.start()
            self.addCleanup(patched.stop)

    def test_the_machines_offered_are_those_that_name_its_app(self):
        self.assertEqual(self.bridge.machines(), ["box"])
        self.assertEqual(RemoteApp.machines("viewer"), ["other"])

    def test_it_needs_no_app_here_and_sends_the_files_its_settings_name(self):
        out = self.here / "deliver" / "kit.txt"
        with patch.object(AppSpec, "resolve", return_value=None), self.assertLogs(self.bridge.logger, "ERROR"):
            self.assertIsNone(self.bridge.save_as(str(out), ["a", "b"]))  # on this computer: there is none
            self.bridge.run_on = "box"
            result = self.bridge.save_as(str(out), ["a", "b"])
        self.assertTrue(result, "the run failed")
        self.assertEqual(out.read_text(), "a+b lit")
        self.assertEqual([p.name for p in out.parent.iterdir()], ["kit.txt"])
        # A folder its settings name that is yet to be made: made there, and here with what it holds.
        self.assertEqual((self.here / "project" / "maps" / "lit.exr").read_text(), "m")

    def test_a_file_saved_over_and_its_media_come_home_as_a_run_here_leaves_them(self):
        """The file a save replaces is not read, and what the file keeps goes where its project keeps it."""
        self.put("project/workspace.mel", 'workspace -fr "sourceImages" "images";\n')
        self.put(
            "templates/_save_scene.py",
            "# Mode: save_as\nimport os\nMEDIA = r'__MEDIA_DIR__'\nos.makedirs(MEDIA, exist_ok=True)\n"
            "tex = os.path.join(MEDIA, 'tex.png')\nkept = os.path.isfile(tex) and open(tex).read()\n"
            "open(tex, 'w').write('pixels')\n"
            "open(r'__OUT_PART__', 'w').write('%s|%s' % (kept, tex))\nos.replace(r'__OUT_PART__', r'__OUT_FILE__')\n",
        )
        out = self.here / "project" / "scenes" / "kit.txt"
        out.parent.mkdir()
        texture = self.here / "project" / "images" / "kit" / "tex.png"
        for machine in ("box", ""):
            self.bridge.run_on = machine
            for kept in ("False", "pixels"):
                with patch.object(type(self.bridge), "headless_app_path", sys.executable):
                    self.assertTrue(self.bridge.save_as(str(out), ["a"]), machine)
                said, named = out.read_text().split("|")
                self.assertEqual((said, os.path.normpath(named)), (kept, str(texture)), machine)
                self.assertEqual(texture.read_text(), "pixels")
            self.assertNotIn("kit.txt", self.travelled())
            out.unlink()
            texture.unlink()

    def test_a_script_is_sent_what_it_names_and_no_other_file(self):
        """The scene that is open and its media travelled with every save, though its script read neither."""
        self.put("project/workspace.mel", 'workspace -fr "sourceImages" "images";\n')
        self.put("project/images/kit/big.png", "pixels")
        room = self.put("scene/room.txt", "the open scene")
        self.put(
            "templates/_save_scene.py",
            "# Mode: save_as\n# __SOURCE_SCENE__ is not read here.\nimport os\n"
            "open(r'__OUT_PART__', 'w').write('x')\nos.replace(r'__OUT_PART__', r'__OUT_FILE__')\n",
        )
        (self.here / "project" / "scenes").mkdir()
        self.bridge.run_on = "box"
        told = patch.object(type(self.bridge), "render_context", lambda bridge, params: {"SOURCE_SCENE": str(room)})
        with told, patch.object(self.remote, "send", side_effect=self.remote.send) as send:
            self.assertTrue(self.bridge.save_as(str(self.here / "project" / "scenes" / "kit.txt"), ["a"]))
        sent = {os.path.basename(path) for call in send.call_args_list for path in call.args[0].values()}
        self.assertFalse(sent & {"room.txt", "studio.hdr"}, sent)
        self.assertNotIn("big.png", self.travelled())

    def test_a_texture_the_transfer_wrote_in_scratch_is_kept_by_the_scene(self):
        """An image packed in the scene is written beside the payload, and a script moves what lies in scratch to the
        scene's own media before it saves: there it lay in no scratch folder, so it was left, and deleted here."""
        self.put("project/workspace.mel", 'workspace -fr "sourceImages" "images";\n')
        self.put(
            "templates/_save_scene.py",
            f"# Mode: save_as\nimport os, sys\nsys.path.insert(0, {os.path.dirname(os.path.dirname(pythontk.__file__))!r})\n"
            "import pythontk as ptk\npath = open(r'__PAYLOAD_PATH__').read().split('\"')[1]\n"
            "if ptk.TempArtifacts.contains(path):\n    path = ptk.FileUtils.copy_into(path, r'__MEDIA_DIR__')\n"
            "open(r'__OUT_PART__', 'w').write('set \"%s\";' % path)\nos.replace(r'__OUT_PART__', r'__OUT_FILE__')\n",
        )
        (self.here / "project" / "scenes").mkdir()

        def produce(bridge, objects, request):
            path = bridge._make_payload_path(".txt")
            packed = Path(os.path.splitext(path)[0] + ".media", "packed.png")
            packed.parent.mkdir()
            packed.write_text("pixels")
            Path(path).write_text(f'set "{packed.as_posix()}";')
            return Payload(primary=path)

        scratch = patch.dict(os.environ, {TempArtifacts.ROOT_ENV_VAR: str(self.here / "scratch")})
        scratch.start()  # this machine's alone: the other's folder is under none of its scratch
        self.addCleanup(scratch.stop)
        for machine in ("", "box"):
            out = self.here / "project" / "scenes" / f"kit_{machine}.txt"
            self.bridge.run_on = machine
            with patch.object(type(self.bridge), "_produce", produce), patch.object(type(self.bridge), "headless_app_path", sys.executable):
                self.assertTrue(self.bridge.save_as(str(out), ["a"]), machine)
            named = Path(out.read_text().split('"')[1])
            self.assertEqual(os.path.normpath(named), str(self.here / "project" / "images" / out.stem / "packed.png"), machine)
            self.assertEqual(named.read_text(), "pixels", machine)

    def test_a_project_that_cannot_be_read_costs_the_save_nothing(self):
        from pythontk import ScriptRunDeliverer, Workspace

        out = str(self.here / "scenes" / "kit.txt")
        with patch.object(Workspace, "for_path", side_effect=PermissionError("denied")):
            self.assertEqual(ScriptRunDeliverer._media_dir(out), str(self.here / "scenes" / "sourceimages" / "kit"))

    def test_a_machine_that_names_no_such_app_is_refused_before_anything_is_written(self):
        self.bridge.run_on = "other"
        with patch.object(type(self.bridge), "_produce", side_effect=AssertionError("written")):
            self.assertIsNone(self.bridge.save_as(str(self.here / "x.txt"), ["a"]))

    def test_without_the_package_that_connects_it_says_which_before_anything_is_written(self):
        self.bridge.run_on = "box"
        with patch.object(SSHClient, "available", return_value=False), self.assertLogs(self.bridge.logger, "ERROR") as said:
            with patch.object(type(self.bridge), "_produce", side_effect=AssertionError("written")):
                self.assertIsNone(self.bridge.save_as(str(self.here / "x.txt"), ["a"]))
        self.assertIn(SSHClient.PACKAGE, "".join(said.output))


if __name__ == "__main__":
    unittest.main()
