# !/usr/bin/python
# coding=utf-8
"""The packages another application's child imports: found here, else fetched for it.

A bridge opens a scene in the application that made it and runs a toolkit written
for that application there. A person who works in one application has installed its
toolkit, not the other's, so the other's is looked for and, when they say so,
fetched once into a folder only such a child reads. Nothing is installed where
either application imports from.
"""

import glob
import os
import shutil
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import pythontk as ptk


class ChildPackages:
    """One toolkit and the pythontk it runs on, as ``{package: the folder that
    holds it}`` for a child's script (:meth:`pythontk.ScriptTemplate.import_text`).

    :meth:`roots` looks and never downloads; :meth:`fetch` downloads and never
    asks. Asking is the caller's: a panel puts the question where
    :attr:`fetchable` says a download would bring something, and a run with
    nobody to ask goes without.
    """

    #: What a fetch downloads, for the question a person is asked.
    SIZE = "about 6 MB"

    #: The folder under :meth:`pythontk.UserConfig.cache_dir` the copies live in.
    CACHE = "toolkits"

    def __init__(self, package: str, at: Optional[str] = None, python: Optional[str] = None, without: str = ""):
        """
        Parameters:
            package: The toolkit's import name, which is its pip name.
            at: The folder that holds it, in place of anything found or fetched.
            python: The interpreter whose pip a fetch drives; this process's own
                (:meth:`pythontk.AppLauncher.companion_python`) when omitted.
            without: What its application still does where it is absent, for the question
                a person is asked; "" where nothing goes on without it.
        """
        self.package = package
        self.without = without
        self.at = at
        self.python = python

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.package!r})"

    # -------------------------------------------------------------- looking
    @staticmethod
    def _holds(folder: Optional[str], package: str) -> bool:
        return bool(folder) and bool(glob.glob(os.path.join(glob.escape(folder), package, "__init__.*")))

    def _installed(self) -> Dict[str, str]:
        """A hook. The pair from this session: *at* where given, else what it can import or
        the checkout beside pythontk's own. The toolkit is absent where none holds it."""
        roots = ptk.HandoffBridge.package_roots("pythontk", self.package)
        beside = os.path.join(os.path.dirname(roots.get("pythontk", "")), self.package)
        found = roots.pop(self.package, None)
        for folder in (self.at,) if self.at else (found, beside):
            if self._holds(folder, self.package):
                roots[self.package] = folder
                break
        return roots

    # What a copy holds, and what it is a copy for: the parts a subclass states.
    @property
    def _release(self) -> str:
        """A hook. The name of the copy that serves this session."""
        return ptk.__version__

    def _specs(self) -> List[str]:
        """A hook. What pip is asked for."""
        return [self.package, f"pythontk=={ptk.__version__}"]

    def _pair(self) -> Tuple[str, ...]:
        """A hook. The packages a whole copy holds."""
        return ("pythontk", self.package)

    def _whole(self, folder: str) -> bool:
        return all(self._holds(folder, name) for name in self._pair())

    def _outdated(self, name: str) -> bool:
        """A hook. Whether a fetch takes the place of the copy *name*: one for an earlier release. A
        later one is another session's."""
        return ptk.PackageRequirement.release(name) < ptk.PackageRequirement.release(self._release)

    def _copies(self) -> List[str]:
        """The fetched copies that are whole, the one for this session first,
        then the newest release."""
        home = str(ptk.UserConfig.cache_dir(self.CACHE, self.package))
        try:
            names = os.listdir(home)
        except OSError:
            return []
        names.sort(key=ptk.PackageRequirement.release, reverse=True)
        names.sort(key=lambda name: name != self._release)  # stable: the rest keep their order
        folders = (os.path.join(home, name) for name in names if not name.endswith(".part"))
        return [f for f in folders if self._whole(f)]

    def roots(self) -> Dict[str, str]:
        """``{package: the folder that holds it}`` for the toolkit and pythontk:
        this session's, else a fetched copy of both. The toolkit is absent where
        neither exists, and the child then does what its application can alone."""
        roots = self._installed()
        if self.package not in roots and not self.at:
            copies = self._copies()
            if copies:
                return dict.fromkeys(self._pair(), copies[0])
        return roots

    @property
    def fetchable(self) -> bool:
        """Whether :meth:`fetch` would bring something: this session has no such
        toolkit, no copy was fetched for its release of pythontk, and no folder was
        named (:attr:`at`) that a copy would not replace."""
        if self.at or self.package in self._installed():
            return False
        copies = self._copies()
        return not copies or os.path.basename(copies[0]) != self._release

    @property
    def agreed(self) -> bool:
        """Whether a person said yes to a fetch before: a copy exists, for an
        earlier release. Its successor is the same answer, so nobody asks twice."""
        return bool(self._copies())

    # ------------------------------------------------------------- fetching
    def fetch(self) -> Dict[str, str]:
        """Download the newest release of the toolkit that takes this session's
        pythontk, and that pythontk, into the private folder; their
        :meth:`roots`. Earlier copies go once it is whole.

        Raises:
            RuntimeError: The interpreter has no pip, or pip found no connection
                or no release that fits; what it said is in the message.
        """
        python = self.python or ptk.AppLauncher.companion_python()
        if not python:
            raise RuntimeError("this application has no Python of its own that pip can run in")
        home = ptk.UserConfig.cache_dir(self.CACHE, self.package, create=True)
        folder = os.path.join(str(home), self._release)
        part = f"{folder}.{os.getpid()}.part"
        shutil.rmtree(part, ignore_errors=True)
        try:
            ptk.PackageManager(python).install_apart(self._specs(), part)
            if not self._whole(part):
                raise RuntimeError(f"pip reported no error and left no {self.package}")
            shutil.rmtree(folder, ignore_errors=True)  # a copy that was not whole
            if not os.path.isdir(folder):  # else another session finished first
                os.replace(part, folder)
        finally:
            shutil.rmtree(part, ignore_errors=True)
        for name in os.listdir(str(home)):
            if self._outdated(name) and not name.endswith(".part"):
                shutil.rmtree(os.path.join(str(home), name), ignore_errors=True)
        return self.roots()


class ChildModule(ChildPackages):
    """An application that is also a Python package: run by this application's own
    Python where the application itself is not installed.

    Looked for, fetched and asked about as a toolkit is. A copy serves one version
    of Python, whatever release of pythontk runs, so an update of the toolkit
    downloads nothing again, and two hosts' copies stand side by side.
    """

    CACHE = "modules"

    def __init__(self, package: str, size: str, needs: Sequence[str] = (), **kwargs):
        """
        Parameters:
            package: The module's import name, which is its pip name.
            size: What a fetch downloads, for the question a person is asked.
            needs: The packages it cannot run without, fetched with it.
            **kwargs: :class:`ChildPackages`' own.
        """
        super().__init__(package, **kwargs)
        self.SIZE, self.needs = size, tuple(needs)

    @property
    def _release(self) -> str:
        return "python{}.{}".format(*sys.version_info[:2])

    def _specs(self) -> List[str]:
        return [self.package, *self.needs]

    def _pair(self) -> Tuple[str, ...]:
        return (self.package, *self.needs)

    def _outdated(self, name: str) -> bool:
        return False

    def _installed(self) -> Dict[str, str]:
        if self.at:
            return dict.fromkeys(self._pair(), self.at) if self._whole(self.at) else {}
        roots = ptk.HandoffBridge.package_roots(*self._pair())
        return roots if self.package in roots else {}

    def _copies(self) -> List[str]:
        return [f for f in super()._copies() if os.path.basename(f) == self._release]
