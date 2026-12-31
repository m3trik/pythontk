"""What the converter tells of what stays behind, as its code spells it: a check that each such sentence has
a scene that brings it about, so a new one without a scene turns red (``test_maya_scene_trip.py``,
``test_blender_scene_trip.py``)."""

import ast
import inspect
from typing import Dict, Iterable, List, Mapping, Tuple

import pythontk as ptk


class Notices:
    """The sentences of ``ptk.MaUnread`` and ``ptk.MaReading``, each by the words of it that no scene changes."""

    #: ``{the words of a sentence: why no scene of the trips brings it about, and what holds it instead}``.
    NEVER: Dict[str, str] = {
        "referenced file(s) not read, which are not there, or no .ma": "a joined scene holds what its files reference (``test_ma_file.py``)",
        "light link(s) left out: each light lights everything": "no more of a link than how many there are is read, so none is joined (``test_ma_file.py``)",
        "it was saved with where an IK lets go of its other axes: Maya leaves them as that last stood them": "said of a joint keyed on some axes alone in a scene saved where no frame stands it, as none of these is (``test_ma_rig_kinds.py``)",
        "Not all this file changes of those it references is made": "an edit by a verb no file of Maya's was met with",
        "without the keys whose time or value the file has as no number": "no file of these holds such a key (``test_ma_containment.py``)",
        "left out: no node read here has what the file names so": "no file of these names what is not there (``test_ma_unread.py``)",
    }
    LEAST = 8  # how many letters in a row tell one from another

    @classmethod
    def all(cls) -> Dict[str, List[Tuple[str, ...]]]:
        """``{the words that name a sentence: each way it is worded, by the parts in their order}``."""
        out: Dict[str, List[Tuple[str, ...]]] = {}
        for owner in (ptk.MaUnread, ptk.MaReading):
            module = ast.parse(inspect.getsource(inspect.getmodule(owner)))
            for scope in (node for node in ast.walk(module) if isinstance(node, ast.FunctionDef)):
                said = {at.targets[0].id: at.value for at in ast.walk(scope) if isinstance(at, ast.Assign) and isinstance(at.targets[0], ast.Name)}
                for call in (node for node in ast.walk(scope) if isinstance(node, ast.Call) and node.args):
                    name, last = getattr(call.func, "attr", ""), call.args[-1]
                    if name == "told" and len(call.args) > 1 or name == "append" and isinstance(last, (ast.JoinedStr, ast.BinOp)) and scope.name in ("sentences", "stood", "followed"):
                        ways = [tuple(part for part in way if len(part) >= cls.LEAST) for way in cls._ways(last, said)]
                        ways = [way for way in ways if way]
                        if ways:
                            out[" ... ".join(ways[0]).strip(" .:,()")] = ways
        return out

    @classmethod
    def _ways(cls, node: ast.AST, said: Mapping[str, ast.AST]) -> List[Tuple[str, ...]]:
        """Each way the words *node* makes may read, by the parts of them that are written there; *said* what
        each name of its function stands for."""
        if isinstance(node, ast.Constant):
            return [(str(node.value),)]
        if isinstance(node, ast.IfExp):
            return cls._ways(node.body, said) + cls._ways(node.orelse, said)
        if isinstance(node, (ast.JoinedStr, ast.BinOp)):
            ways: List[Tuple[str, ...]] = [()]
            for part in getattr(node, "values", None) or (node.left, node.right):
                held = cls._ways(part.value if isinstance(part, ast.FormattedValue) else part, said)
                ways = [way + more for way in ways for more in held]
            return ways
        if isinstance(node, ast.Name) and node.id in said:
            return cls._ways(said[node.id], {name: held for name, held in said.items() if name != node.id})
        if isinstance(node, ast.Starred):  # a row of the class's own
            return [(str(getattr(ptk.MaUnread, node.value.attr)[-1]),)]
        return [()]

    @classmethod
    def unsaid(cls, heard: Iterable[str], also: Iterable[str] = ()) -> List[str]:
        """The sentences of :meth:`all`, and those that end in one of *also*, that no line *heard* is, and
        :attr:`NEVER` does not explain."""
        heard = "\n".join(heard)
        owed = {**cls.all(), **{words: [(words,)] for words in also}}
        return [name for name, ways in owed.items() if name not in cls.NEVER and not any(all(part in heard for part in way) for way in ways)]
