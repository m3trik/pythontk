# !/usr/bin/python
# coding=utf-8
"""What a ``.ma`` holds that only Maya can work out."""

from types import MappingProxyType
from typing import Any, Collection, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.file_utils.ma_file.ma_cluster import MaCluster
from pythontk.file_utils.ma_file.ma_deform_numbers import MaDeformNumbers
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.ma_lattice import MaLattice
from pythontk.file_utils.ma_file.ma_lights import MaLights
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_rivets import MaRivet
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh, MaSkin
from pythontk.file_utils.ma_file.ma_smooth import MaSmooth
from pythontk.file_utils.ma_file.ma_stack import MaStack
from pythontk.file_utils.ma_file.ma_time_editor import MaTimeEditor
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class MaUnread:
    """The objects whose shape or motion the text does not give, each with what it needs."""

    CHANNELS = ("translate", "rotate", "scale", "visibility", "offsetParentMatrix")
    #: What a set, an animation layer too, holds its members by.
    MEMBERS = ("dagSetMembers", "dnSetMembers")
    #: What deforms a mesh and arrives as itself; and a lattice (``ffd``) whose points the
    #: file states (:class:`MaLattice`), a bend, twist, flare, squash, sine or wave
    #: (:class:`MaNonLinear`), a cluster or a soft modification that carries plainly (``MaDeforms.pulls``), a delta mush
    #: (``MaDeforms.mushes``) and a wire whose curves arrive (``MaDeforms.wires``).
    CARRIED = ("skinCluster", "blendShape", "tweak")
    CAGED = ("ffd",)  # what bends a mesh by the points of a lattice
    #: The kinds of shape that arrive as themselves (a light no conversion states is named by
    #: :class:`MaLights`), and the locators, of which nothing is drawn but their place.
    DRAWN = frozenset(("mesh", "camera", "nurbsCurve", "light", "lattice", "baseLattice", "deformFunc"))
    LOCATORS = ("locator", "clusterHandle", "softModHandle", "positionMarker", "orientationMarker")
    #: What is said (:meth:`told`) of objects that draw what the other app has nothing for.
    LEFT_OUT = ("object lands", "objects land", "empty: what it draws is left out")
    #: What a person makes that is no object, and no conversion states, as they know it.
    KEPT = {
        "shot": "a Camera Sequencer shot",
        "character": "a character set",
        "container": "an asset",
        "dagContainer": "an asset",
        "renderLayer": "a render layer",
        "renderSetupLayer": "a render setup layer",
        "clipLibrary": "a Trax clip",
    }
    LOOP = "a loop"  # what moves an object that follows from itself
    #: When something that plays, and that the other app cannot, is held at (``MaEval.measured_at``): whatever the frame shown.
    HELD_AT = "at the frame the scene is measured at, its first as a rule"
    WHOLE = "defaultRenderLayer"  # the scene itself, which Maya writes with the first thing a layer could hold
    NAMES, KINDS = 4, 8  # how many of them a sentence lists, and how many kinds
    BENT = 0.02  # how far off, a share of its length, a chain that bends otherwise is told of

    def __init__(self, scene: MaText, values: MaEval):
        self.scene, self.values = scene, values
        self.holed: Dict[int, int] = {}  # {a mesh's id: how many of its faces have holes}
        self._solved: Dict[int, bool] = {}  # {a character's HIKState2SK id: worked out on every frame}

    def sentences(self) -> List[str]:
        """A sentence for each way the file falls short; none where it gives everything."""
        out = []
        waits = self._waits()
        unbent, unpulled = self._told_of(waits, self.CAGED), self._told_of(waits, tuple(MaCluster.KINDS))
        shapes = {uid: [step.type for step, why in waits[uid] if not why] if waits.get(uid) else [kind] for uid, (kind, _node, _plug) in self.shapes().items()}
        shapes = {self._named(uid): kinds for uid, kinds in shapes.items() if kinds}
        near = {self._named(uid): why for uid, why in self.near().items()}
        motion = {self._still_in(uid, channels): kind for uid, (kind, channels) in self.motion().items()}
        if shapes:
            out.append(
                f"{self._listed(shapes, 'mesh arrives as it was', 'meshes arrive as they were')} before modeling steps still "
                f"live in the history ({self._kinds(shapes)}). Deleting the history in Maya and saving brings the result."
            )
        for what, meshes in self.unlaid().items():
            out.append(
                f"{self._listed(meshes, 'mesh has', 'meshes have')} the {what} from before steps still live in the history "
                f"({self._kinds(meshes)}). Deleting the history in Maya and saving brings the result."
            )
        if unbent:
            out.append(self.told(unbent, "mesh arrives", "meshes arrive", "without the bend of a lattice only Maya works out"))
        if unpulled:
            out.append(self.told(unpulled, "mesh arrives", "meshes arrive", "without what a cluster or a soft modification only Maya works out moves"))
        if near:
            out.append(self.told(near, "mesh bends", "meshes bend", "near to how it does in Maya, not the same"))
        moved = {self._named(node.id): why for node in self.scene.nodes.values() if node.type == "lattice" for why in [self._near(node)] if why}
        if moved:
            out.append(self.told(moved, "lattice is", "lattices are", "moved near to how Maya moves it, not the same"))
        curves = self.curves()
        if curves:
            out.append(
                f"{self._listed(curves, 'curve arrives as it was', 'curves arrive as they were')} before what only Maya works out "
                f"({self._kinds(curves)}), and what runs along one goes by that. In Maya, delete the curve's history where nothing moves it, "
                "or bake the keys of what runs along it, and save."
            )
        surfaces, cut = self.surfaces()
        if surfaces:
            out.append(self.told(surfaces, "surface bends", "surfaces bend", "near to how it does in Maya, not the same"))
        if cut:
            out.append(self.told(cut, "surface arrives", "surfaces arrive", "whole: what is cut away from one is left out"))
        idle = self.idle()
        if idle:
            out.append(self.told(idle, "curve arrives", "curves arrive", "without a deformer that moves no point of a curve in Maya"))
        if motion:
            out.append(
                f"{self._listed(motion, 'object stands still', 'objects stand still')}: only Maya works out what moves them "
                f"({self._kinds(motion)}). Baking their keys in Maya and saving brings the motion."
            )
        numbers = self.numbers()
        if numbers:
            out.append(
                f"{self._listed(numbers, 'shape is deformed by a number', 'shapes are deformed by numbers')} that stands still: only Maya works out "
                f"what sets it ({self._kinds(numbers)}). Baking its keys in Maya and saving brings the motion."
            )
        rolled = self.rolled()
        if rolled:
            out.append(
                f"{self._listed(rolled, 'chain rolls', 'chains roll')} otherwise than in Maya: only Maya works out a twist "
                f"set by {self._kinds(rolled)}. Baking the joints' keys in Maya and saving brings the roll."
            )
        bent = self.bent()
        if bent:
            off = f"{max(bent.values()):.0%} of its length off at frame {self.values.saved_frame:g}"
            out.append(
                f"{self._listed(bent, 'chain bends', 'chains bend')} another way than Maya left it (up to {off}): folded so deep, only Maya "
                "tells which of its bends it takes. Baking the joints' keys in Maya and saving brings the bend."
            )
        stuck = self.stuck()
        if stuck:
            out.append(
                f"{self._listed(stuck, 'node lies', 'nodes lie')} on a surface that moves by a weight keyed to 0, where Maya leaves them on it as it stood "
                f"and the other app has it move them on ({self._kinds(stuck)}). Keying the Node State instead lets go of them in both."
            )
        if self.holed:
            names = self._some(map(self._named, self.holed))
            out.append(f"{sum(self.holed.values())} face(s) with a hole in them are filled ({names}): triangulate them in Maya to keep it.")
        if self.scene.missing:
            out.append(f"{len(self.scene.missing)} referenced file(s) not read, which are not there, or no .ma: {self._some(self.scene.missing)}.")
        links = self.scene.unread.get("relationship")
        if links:
            out.append(f"{links} light link(s) left out: each light lights everything.")
        nodes = self.scene.nodes.values()
        unknown = {self._named(node.id): node.type for node in nodes if node.parents and node.type not in self.scene.types}
        if unknown:
            out.append(f"{self._listed(unknown, 'shape is', 'shapes are')} left out: only Maya knows what a plug-in draws ({self._kinds(unknown)}).")
        left = {self._named(node.id): self._left_as(node) for node in nodes if self._is_left(node)}
        if left:
            out.append(self.told(left, *self.LEFT_OUT))
        if self.values.warp is not None:
            out.append(f"The scene's time warp ({self.values.warp.name}) is played into its keys, one a frame: no other app has one.")
        kept = {node.name: self.KEPT[node.type] for node in nodes if node.type in self.KEPT and not node.default and not node.shared}
        kept = {name: what for name, what in kept.items() if name != self.WHOLE}
        lattices = [held for held in (MaLattice.of(self.values, node, part=True) for node in nodes if node.type == "ffd") if held is not None]
        kept.update({held.node.name: "a lattice's deformer with nothing to bend" for held in lattices if held.idle(self.values)})
        kept.update({node.name: "a muted sound" for node in nodes if node.type == "audio" and self.values.get(node, "mute")})
        if kept:
            out.append(self.told(kept, "node stays", "nodes stay", "behind"))
        clips = self.values.editor.left()
        if clips:
            out.append(self.told(clips, "clip waits as an action:", "clips wait as actions:", "only Maya works out how the Time Editor plays that"))
        skins = {node.name: node.type for node in nodes if node.type == "skinCluster" and self._pulls(node)}
        if skins:
            out.append(self.told(skins, "skin holds", "skins hold", "weights that do not add up to 1, which another app takes as shares of their sum: such a point stands off"))
        hair = self._mixed_hair()
        if hair:
            out.append(self.told(hair, "hair lands", "hairs land", "in the first material of its strands, the one a hair wears"))
        alone, stood, moved = self._previews()
        if alone:
            out.append(self.told(alone, "mesh is", "meshes are", "shown smooth without what only Maya smooths by"))
        if stood:
            out.append(self.told(stood, "mesh is", "meshes are", "shown by its cage, its Subdivision off, for what stands on it stands on that in Maya"))
        if moved:
            out.append(self.told(moved, "mesh stays", "meshes stay", "as smooth as it is at this frame: what sets that as the scene plays is kept, and moves nothing"))
        seams, bare = self.maps()
        if seams:
            out.append(self.told(seams, "mesh has", "meshes have", "a UV seam cut and not moved apart, which another app smooths as if it were sewn: move its two sides apart in Maya"))
        if bare:
            out.append(self.told(bare, "set stays", "sets stay", "behind, empty"))
        eased = self.eased()
        if eased:
            out.append(
                f"{self._listed(eased, 'curve plays', 'curves play')} Auto (Custom) tangents as Auto Ease, which is what Maya ships: "
                "no file holds a script a studio put in its place. If there is one, give those keys fixed tangents in Maya first."
            )
        void = {node.name: f"{held.void} of {held.void + len(held.xs)}" for node in nodes if node.type.startswith("animCurve") for held in [self.values.curve(node)] if held.void}
        if void:
            out.append(self.told(void, "curve plays", "curves play", "without the keys whose time or value the file has as no number"))
        gone = self.scene.missing or any(self.scene.unloaded.values())  # a node named may be one of theirs
        astray = {plug: verb for plug, verb in self.scene.astray.items() if not gone or self.scene.find(plug.partition(".")[0])}
        if astray:
            out.append(self.told(astray, "attribute is", "attributes are", "left out: no node read here has what the file names so"))
        edits = [what for what in self.scene.unread if what.startswith("reference edit")]
        if edits:
            out.append(f"Not all this file changes of those it references is made ({', '.join(edits)}).")
        return out

    def _pulls(self, node: MaNode) -> bool:
        """Whether the skin *node* draws a point toward the origin by weights that do not add
        up to 1 (``MaSkin.POST``)."""
        if int(self.values.number(node, "normalizeWeights")) == MaSkin.POST:
            return False
        return MaSkin.loose(row.values() for row in MaSkin.held(self.values, node).values())

    def _previews(self) -> Tuple[Dict[str, List[str]], Dict[str, str], Dict[str, List[str]]]:
        """``{a mesh shown smooth: the settings it is by that no other app has}``, ``{one
        something stands on: its preview}`` and ``{any: the settings of its preview that move}``
        (:class:`MaSmooth`)."""
        alone, stood, moved = {}, {}, {}
        for node in self.scene.nodes.values():
            if node.type != "mesh" or not node.parents or self.values.get(node, "intermediateObject"):
                continue
            moving = [name for name in MaSmooth.NAMES if name in node.sources]
            if moving:
                moved[self._named(node.id)] = moving
            if not self.values.get(node, "displaySmoothMesh"):
                continue
            held = list(MaSmooth.alone(self.values, node))
            if held:
                alone[self._named(node.id)] = held
            if MaSmooth.laid_on(self.scene, node) and not self.values.get(node, MaSmooth.HIDDEN):
                stood[self._named(node.id)] = "its smooth mesh preview"
        return alone, stood, moved

    def maps(self) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
        """``({a mesh shown smooth: its UV sets with a seam cut and not moved apart (``MaMesh.welded``)}, {mesh.set: what
        kind of set, of each with nothing in it (``MaMesh.bare``)})``."""
        seams, bare = {}, {}
        for node, mesh in self._seen():
            bare.update({f"{self._named(node.id)}.{name}": kind for name, kind in mesh.bare().items()})
            smooth = MaSmooth.read(self.values, node) if self.values.get(node, "displaySmoothMesh") else None
            cut = mesh.welded() if smooth is not None and smooth.shown and smooth.keeps != "everything" else []
            if cut:
                seams[self._named(node.id)] = cut
        return seams, bare

    def eased(self) -> Dict[str, None]:
        """The names of the curves with a key of an *Auto (Custom)* tangent the file gives no slope of (``MaCurve.AUTO_CUSTOM``)."""
        out = {}
        for node in self.scene.nodes.values():
            curve = self.values.curve(node) if node.type.startswith("animCurve") else None
            sides = () if curve is None or len(curve.xs) < 2 else ((curve.kinds_in, curve.stated_in), (curve.kinds_out, curve.stated_out))
            if any(kind == curve.AUTO_CUSTOM and not slope for kinds, stated in sides for kind, slope in zip(kinds, stated)):
                out[node.name] = None
        return out

    def _mixed_hair(self) -> Dict[str, List[str]]:
        """``{a node whose curves are strands of hair: its materials}``, of each with several."""
        worn: Dict[int, Dict[int, str]] = {}
        for shape in self.scene.nodes.values():
            source = self.values.source(shape, "aiCurveShader") if shape.parents and self.scene.is_a(shape, "nurbsCurve") else None
            if source is not None and self.values.get(shape, "aiRenderCurve"):
                worn.setdefault(shape.id, {})[source[0].id] = source[0].name
        held: Dict[str, Dict[int, str]] = {}
        for uid, shaders in worn.items():
            held.setdefault(self._named(uid), {}).update(shaders)
        return {name: list(shaders.values()) for name, shaders in held.items() if len(shaders) > 1}

    def _is_left(self, node: MaNode) -> bool:
        """Whether *node* is a shape a person sees that no conversion states: an image plane, a cloud
        of particles, a NURBS surface only Maya makes."""
        if not node.parents or node.default or node.type in self.LOCATORS or node.type not in self.scene.types:
            return False
        kinds = self.scene.types.kinds(node.type)
        if node.type == "nurbsSurface" and not self.values.get(node, "intermediateObject"):
            return not MaNurbsSurface.worn(self.values, node).points
        drawn = kinds & self.DRAWN or node.type in MaLights.ARNOLD
        return "shape" in kinds and not drawn and not self.values.get(node, "intermediateObject") and not MaRivet.carries(self.values, node)

    def _left_as(self, node: MaNode) -> str:
        """What a person is told the shape *node*, which is left out (:meth:`_is_left`), is."""
        if node.type != "nurbsSurface":
            return node.type
        held = MaNurbsSurface.worn(self.values, node)
        return f"nurbsSurface only Maya makes, by {held.above[-1][0].type}: delete its history there" if held.above else node.type

    def shapes(self) -> Dict[int, Tuple[str, MaNode, str]]:
        """``{a mesh's id: (the kind of step its result waits on, a node, its plug)}``, the
        node and plug being where the geometry goes in that, stated there, leaves nothing to
        be worked out but a skin and blend shapes."""
        out = {}
        for node in self.scene.nodes.values():
            if node.type != "mesh" or not node.parents or self.values.get(node, "intermediateObject"):
                continue
            mesh = MaMesh.of(self.values, node)
            if mesh is None:
                if node.sources.get("inMesh"):
                    out[node.id] = "its history", node, "inMesh"
                continue
            if mesh.holed:
                self.holed[node.id] = len(mesh.holed)
            over = MaDeforms(self.values, node, mesh)
            left = {step.id for at, step in enumerate(mesh.deforms) if not self.carried(step, mesh.deforms[at + 1 :], over)}
            for step, into, plug in mesh.above:
                if step.id in left or step.name in mesh.behind:
                    out[node.id] = step.type, into, plug
                    break
        return out

    def _seen(self) -> Iterator[Tuple[MaNode, MaMesh]]:
        """Each mesh a person sees that arrives as its history leaves it, and that."""
        for node in self.scene.nodes.values():
            seen = node.type == "mesh" and node.parents and not self.values.get(node, "intermediateObject")
            mesh = MaMesh.of(self.values, node) if seen else None
            if mesh is not None and not mesh.behind:
                yield node, mesh

    def unlaid(self) -> Dict[str, Dict[str, List[str]]]:
        """``{what of a mesh: {a mesh's name: the kinds of step that change that, and are not
        worked out}}`` (``MaMesh.unlaid``)."""
        out: Dict[str, Dict[str, List[str]]] = {}
        for node, mesh in self._seen():
            for what, kind, _set in mesh.unlaid:
                out.setdefault(what, {}).setdefault(self._named(node.id), []).append(kind)
        return out

    def stood(self, held: Mapping[int, Mapping[str, Sequence[str]]]) -> List[str]:
        """A sentence for each part of a mesh, or of a curve, that stands still, where in Maya numbers of its
        history play it (``MaPlayedSteps.stood``), and what rides the mesh there."""
        out, rides = [], self._riders() if held else {}
        for what, mesh in dict.fromkeys((word, self.scene.nodes[uid].type == "mesh") for uid, words in held.items() for word in words):
            those = {uid: words[what] for uid, words in held.items() if what in words and (self.scene.nodes[uid].type == "mesh") == mesh}
            shapes, on = {self._named(uid): plugs for uid, plugs in those.items()}, [name for uid in those for name in rides.get(uid, ())]
            one, many = ("mesh", "meshes") if mesh else ("curve", "curves")
            says = (f"{one} stands", f"{many} stand") if what == "points" else (f"{one} keeps its {what}", f"{many} keep their {what}")
            only = "a step of the history" if mesh else "its points, or its history"
            out.append(
                f"{self._listed(shapes, *says)} still, as at frame {self.values.frame:g}: only Maya plays {only} "
                f"({self._some(dict.fromkeys(plug for plugs in shapes.values() for plug in plugs))})." + (f" What rides there keeps its place on that: {self._some(on)}." if on else "")
            )
        return out

    def followed(self, held: Mapping[int, Mapping[str, Tuple[float, float]]]) -> List[str]:
        """A sentence of the numbers of a mesh's history, or a curve's, that a hand may move, and how far that
        goes with each (``MaPlayedSteps.follows``)."""
        out = []
        for mesh, says in ((True, ("mesh goes", "meshes go")), (False, ("curve goes", "curves go"))):
            those = {uid: plugs for uid, plugs in held.items() if (self.scene.nodes[uid].type == "mesh") == mesh}
            ends = dict.fromkeys(f"{plug} from {low:g} to {high:g}" for plugs in those.values() for plug, (low, high) in plugs.items())
            if those:
                shapes = self._listed({self._named(uid): None for uid in those}, *says)
                out.append(f"{shapes} with a number of the history that a hand moves only as far as it was tried ({self._some(ends)}): there a shape's value ends, or Maya's step does another thing.")
        return out

    def _riders(self) -> Dict[int, List[str]]:
        """``{a mesh's id: the names of what rides it}``."""
        rides: Dict[int, List[str]] = {}
        for node in (node for node in self.scene.nodes.values() if node.type in MaRivet.LAST):
            for ride in MaRivet.ridden(self.values, node) or ():
                rides.setdefault(ride.shape.id, []).append(self._named(node.id) if node.parents else node.name)
        for node in (node for node in self.scene.nodes.values() if node.type in MaRivet.PLACES):
            held = MaRivet.placed(self.values, node)
            if held is not None:
                rides.setdefault(held[0].id, []).append(node.name)
        return rides

    def unbent(self) -> Dict[str, List[str]]:
        """``{the name of a mesh of :meth:`shapes`: why a lattice does not bend it}``, of each that
        waits on the points of one (``MaLattice.left``)."""
        return self._told_of(self._waits(), self.CAGED)

    def unpulled(self) -> Dict[str, List[str]]:
        """``{the name of a mesh of :meth:`shapes`: what of a cluster, or a soft modification, the
        other app has no like of (``MaDeforms.unpulled``)}``, of each that waits on such."""
        return self._told_of(self._waits(), tuple(MaCluster.KINDS))

    def _told_of(self, waits: Mapping[int, Sequence[Tuple[MaNode, str]]], kinds: Sequence[str]) -> Dict[str, List[str]]:
        """``{the name of a mesh: why each step of *kinds* it *waits* on does not arrive}``, where that
        is known of one."""
        told = {self._named(uid): [why for step, why in steps if why and step.type in kinds] for uid, steps in waits.items()}
        return {name: why for name, why in told.items() if why}

    def _waits(self) -> Dict[int, List[Tuple[MaNode, str]]]:
        """``{the id of a mesh of :meth:`shapes`: [(a deformer it waits on, why that does not arrive,
        where more than its kind is known)]}``, the first to first; none of one a modeling step leaves
        unknown."""
        out = {}
        for uid in self.shapes():
            node = self.scene.nodes[uid]
            mesh = MaMesh.of(self.values, node)
            steps = mesh.deforms if mesh is not None and not mesh.behind else ()
            out[uid] = self.waits(MaDeforms(self.values, node, mesh), steps)
        return out

    def waits(self, over: MaDeforms, steps: Optional[Sequence[MaNode]] = None) -> List[Tuple[MaNode, str]]:
        """``[(a deformer that does not arrive, why, where more than its kind is known)]`` of *steps*, all
        those that move the shape *over* reads (a mesh, or a lattice, which may be one there), the first to first."""
        steps = over.mesh.deforms if steps is None else steps
        return [(step, self._why(over, step)) for at, step in enumerate(steps) if not self.carried(step, steps[at + 1 :], over)]

    def _why(self, over: MaDeforms, step: MaNode) -> str:
        """What of the deformer *step* the other app has no like of; empty where only its kind says it."""
        if step.type in MaCluster.KINDS:
            return over.unpulled(step)
        bent = self.values.source(step, "deformedLatticePoints") if step.type in self.CAGED else None
        held = bent is not None and bent[0].type == "lattice" and MaLattice.alone(self.values, bent[0]) is None
        return MaLattice.left(self.values, bent[0]) if held else ""

    def curves(self) -> Dict[str, List[str]]:
        """``{a curve's name: the kinds of step its shape waits on}``: deformers and modeling
        steps that are not worked out."""
        out = {}
        for node in self._made_curves():
            curve = MaCurveShape.of(self.values, node)
            if curve is None or curve.behind:
                out[self._named(node.id)] = curve.behind if curve else ["its history"]
        return out

    def surfaces(self) -> Tuple[Dict[str, List[str]], Dict[str, str]]:
        """``({a NURBS surface's name: what of all that bends it does not arrive}, {one's name: what cuts a
        part of it away})``, of each that arrives (one whose points the file says): a deformer that is not
        carried, a stack of them no other app has, a number of one only Maya works out, and keys on
        points a blend shape, or what else moves them, holds."""
        bent, cut, goes = {}, {}, {}
        for node in self.scene.nodes.values():
            if node.type != "nurbsSurface" or not node.parents or self.values.get(node, "intermediateObject"):
                continue
            net = MaNurbsSurface.worn(self.values, node)
            if not net.points:
                continue
            over = MaDeforms(self.values, node, net)
            why = [f"{step.type}: {held}" if held else step.type for step, held in self.waits(over)]
            stack = MaStack(self.values, net)
            why += stack.why
            goes[self._named(node.id)] = [self._named(live.mesh.id) for live in stack.lives.values()]
            why += filter(None, map(self._only_maya, (end for step in net.deforms for plug, end in step.sources.items() if MaDeformNumbers.has(step, plug))))
            if any(map(MaLattice.plays, [node, *(step for step, _into, _plug in net.above)][:-1])):
                why.append("keys on its own points, over what moves those")
            elif net.played and any(step.type == "blendShape" for step in net.deforms):
                why.append("keys on its own points, under a blend shape")
            if why:
                bent[self._named(node.id)] = why
            if net.surface.trimmed:
                cut[self._named(node.id)] = "a trim"
        self._followed(bent, goes)
        return bent, cut

    def _made_curves(self) -> List[MaNode]:
        """Each curve a person sees that a history makes."""
        curves = [node for node in self.scene.nodes.values() if node.parents and self.scene.is_a(node, "nurbsCurve") and node.sources.get("create")]
        return [node for node in curves if not self.values.get(node, "intermediateObject")]

    def idle(self) -> Dict[str, List[str]]:
        """``{a curve's name: the deformers on it that leave it as it comes}``
        (``MaCurveShape.IDLE``), and each cluster that is switched off for good and holds nothing as
        another app's hook would (``MaDeforms.unheld``)."""
        held = {}
        for node in self._made_curves():
            mesh = MaCurveShape.bends(self.values, node)
            left = MaDeforms(self.values, node, mesh).unheld()
            held[self._named(node.id)] = [f"{step.type} switched off" if step in left else step.type for _above, step, _plug in mesh.above if step.type in MaCurveShape.IDLE or step in left]
        return {name: idle for name, idle in held.items() if idle}

    def carried(self, step: MaNode, after: Sequence[MaNode] = (), over: Optional[MaDeforms] = None) -> bool:
        """Whether the deformer *step* arrives as itself, before those *after* it: a lattice
        does where its points are stated, and so does a ``nonLinear``, and a cluster, or a soft
        modification, that carries plainly the mesh *over* moves; a skin where none is over it (the
        other app weighs a mesh to a joint once)."""
        if step.type == "skinCluster" and any(held.type == "skinCluster" for held in after):
            return False
        if step.type in self.CARRIED:
            return True
        if over is None:
            return False
        if step.type == "deltaMush":
            return over.mushes(step, apart=True) is not None
        if step.type == "wire":
            return over.wires(step) is not None
        return (over.pulls(step) if step.type in ("cluster", "softMod") else over.bends(step) if step.type in over.BENDS else None) is not None

    def near(self) -> Dict[int, List[str]]:
        """``{a mesh's id: why it bends another way in the other app}``, of each that arrives
        with its skin and its shapes live, where that has nothing for a part of either
        (:class:`MaStack`), or that goes to such a mesh. It stays live: its points sampled in
        Maya instead would take it off its rig."""
        out: Dict[int, List[str]] = {}
        left, goes = self.shapes(), {}
        for node in self.scene.nodes.values():
            if node.type != "mesh" or not node.parents or self.values.get(node, "intermediateObject"):
                continue
            mesh = MaMesh.of(self.values, node)
            stack = None if mesh is None else MaStack(self.values, mesh)
            if stack is not None and stack.why:
                out[node.id] = stack.why
            goes[node.id] = [live.mesh.id for live in stack.lives.values()] if stack is not None else []
        self._followed(out, goes, left)
        return out

    @staticmethod
    def _followed(out: Dict[Any, List[str]], goes: Mapping[Any, Sequence[Any]], left: Collection[Any] = ()) -> None:
        """Say in *out* (``{a shape: why it bends another way in the other app}``) each of those that
        *goes* to one that does, or that is *left*, however many are between."""
        for one in goes:
            going, seen = list(goes[one]), set()
            while going and one not in out:
                at = going.pop()
                if at in out or at in left:
                    out[one] = ["a live target that does"]
                going += [] if at in seen else goes.get(at, ())
                seen.add(at)

    def _near(self, lattice: MaNode) -> List[str]:
        """Why the points of the shape *lattice* go another way in the other app (:meth:`near`)."""
        if not lattice.parents or self.values.get(lattice, "intermediateObject") or MaLattice.alone(self.values, lattice) is None:
            return []
        return MaStack(self.values, MaLattice.worn(self.values, lattice)).why

    def _shaped(self) -> Iterator[MaNode]:
        """Each mesh, curve and lattice the scene draws."""
        for node in self.scene.nodes.values():
            if (node.type in ("mesh", "lattice") or self.scene.is_a(node, "nurbsCurve")) and node.parents and not self.values.get(node, "intermediateObject"):
                yield node

    def motion(self) -> Dict[int, Tuple[str, List[str]]]:
        """``{an object's id, or a blend shape's: (the kind of node that moves it and is not
        worked out, or :attr:`LOOP`, the channels, or the weights, it moves)}``."""
        out: Dict[int, Tuple[str, List[str]]] = {}
        for uid, solve in MaIk.chains(self.values).items():
            if solve.kind not in solve.SOLVERS:  # a chain's joints are wired to nothing
                out[uid] = solve.kind, ["rotate"]
        for node in self.scene.nodes.values():
            if node.type == "blendShape":
                weights = {plug: self._only_maya(end) for plug, end in node.sources.items() if MaText.leaf(plug).startswith("weight")}
                held = [plug for plug, kind in weights.items() if kind]
                if held:
                    out[node.id] = weights[held[0]], held
                continue
            if not self.scene.is_a(node, "transform") or self.scene.is_a(node, "constraint"):
                continue
            for plug, end in node.sources.items():
                channel = next((name for name in self.CHANNELS if MaText.leaf(plug).startswith(name)), None)
                kind = channel and self._stands(node, end)
                if kind:
                    held = out.setdefault(node.id, (kind, []))
                    if channel not in held[1]:
                        held[1].append(channel)
            laid = self.values.laid_by(node)
            if laid is not None and not self.values.lays(laid) and self.values.surface_of(laid)[0].type != "mesh":  # a mesh is told of by itself
                out.setdefault(node.id, (laid.type, []))[1].append("translate")
        return out

    def _stands(self, node: MaNode, end: Tuple[int, str]) -> str:
        """Why the channel of *node* that *end* is wired into stands still here (:meth:`motion`), else nothing."""
        return self._only_maya(end) or (self.LOOP if self.values.loop(node, alone=True) else "")

    def _still_in(self, uid: int, channels: Sequence[str]) -> str:
        """The name of the node *uid*, of which *channels* stand still (:meth:`motion`), with those of
        them that do where something else sets another."""
        node = self.scene.nodes[uid]
        wired = {plug: self._stands(node, end) for plug, end in node.sources.items() if MaText.leaf(plug).startswith((*self.CHANNELS, "weight"))}
        held = [plug for plug, why in wired.items() if why] or list(channels)
        return node.name if all(plug.startswith(tuple(held)) for plug in wired) else f"{node.name} in {' and '.join(held)}"

    def numbers(self) -> Dict[str, List[str]]:
        """``{the name of a mesh, a curve or a lattice: the kinds of node that set a number of what
        deforms it (``MaDeformNumbers``) and are not worked out}``."""
        out: Dict[str, List[str]] = {}
        for node in self._shaped():
            fed = [end for step, _place in MaMesh.deformers(self.values, node) for plug, end in step.sources.items() if MaDeformNumbers.has(step, plug)]
            kinds = list(filter(None, map(self._only_maya, fed)))
            if kinds:
                out[self._named(node.id)] = kinds
        return out

    def rolled(self) -> Dict[str, str]:
        """``{a spline handle's name: what sets its chain's twist}``, of each whose twist is
        none ``MaIk`` works out (its bones lie as Maya's, and roll otherwise)."""
        out = {}
        for solve in {id(s): s for s in MaIk.chains(self.values).values()}.values():
            why = solve.unrolled()
            if why:
                out[solve.handle.name] = why
        return out

    def bent(self) -> Dict[str, float]:
        """``{an IK handle's name: how far, a share of its chain's length, a joint of that stands off
        where the file says Maya left it as it was saved}``, of each off by over :attr:`BENT`: Maya's search stops
        short of, and at times strides past, the bends of a chain of three bones or more folded
        deep (``MaBend``)."""
        values, was = self.values, self.values.frame
        try:
            values.go(values.saved_frame)
            off = {solve.handle.name: solve.astray() for solve in {id(solve): solve for solve in MaIk.chains(values).values()}.values()}
            return {name: by for name, by in off.items() if by > self.BENT}
        finally:
            values.go(was)

    def stuck(self) -> Dict[str, str]:
        """``{a node's name: its constraint's}``, of each laid on a surface that moves by a
        weight whose keys reach 0: Maya leaves it on that as it last stood (``MaEval.surface_of``),
        which no one frame tells."""
        out = {}
        for by in (node for node in self.scene.nodes.values() if node.type == "geometryConstraint"):
            on, laid = self.values.surface_of(by), next((self.scene.nodes[uid] for uid, _plug in by.outs.get("constraintGeometry", ())), None)
            if laid is None or on is None or not self.values.plays(on[0]):
                continue
            fed = filter(None, (self.values.source(by, f"target[{i}].targetWeight") for i in self.values.indices(by, "target")))
            if any(curve is not None and min(self.values.curve(curve).ys) <= 0.0 for curve in (self.values.keyed(*plug) for plug in fed)):
                out[laid.name] = by.name
        return out

    #: The plug each node that measures a curve reads it by, in either of its names.
    ALONG = MappingProxyType({**dict.fromkeys(("curveInfo", "pointOnCurveInfo", "nearestPointOnCurve"), ("inputCurve", "ic")), "motionPath": ("geometryPath", "gp")})

    def _only_maya(self, end: Tuple[int, str]) -> str:
        """The kind of the first node behind *end* that is not worked out, else nothing."""
        going, seen, passed = [end], set(), set()
        while going:
            uid, plug = going.pop()
            at = self.scene.nodes[uid]
            if self.scene.is_a(at, "dagNode") and not self.scene.is_a(at, "constraint") and MaText.leaf(plug) not in at.added:
                if MaText.leaf(plug).startswith("out") and at.type != "mesh" and not self._rides(at):  # an off-tree reading of a surface
                    return at.type
                if not MaText.leaf(plug).startswith("out") and not self.values.works_out(at, plug):
                    return f"{at.type}.{MaText.leaf(plug)}"
                continue
            own = MaText.leaf(plug) in at.added  # one a person gave it holds what is wired into it, whatever the node
            if own or at.type == "blendShape" and MaText.leaf(plug).startswith("weight") or MaDeformNumbers.has(at, plug):  # what sets it, whatever the shape makes of it
                going += [end for into, end in at.sources.items() if into == plug and end not in seen]
                seen.add((uid, plug))
                continue
            holds = self._holds(at, plug)
            if holds is not None:  # whatever its node is, and works out besides
                going += [end for end in holds if end not in passed]
                passed.update(holds)
                continue
            if uid in seen or at is self.values.warp:  # the clock's own, which tells the time in it
                continue
            seen.add(uid)
            if not self._worked(at) or not self.values.works_out(at, plug):
                return at.type
            if at.type == MaTimeEditor.PLAYS:  # what its clips give is known, and their settings are no nodes
                continue
            if at.type == "HIKState2SK":
                continue  # its solve reads its character's network whole
            held = self.MEMBERS if self.scene.is_a(at, "objectSet") else ()  # what a layer moves is nothing it reads
            if at.type in self.ALONG and self.values._made(at):
                held = self.ALONG[at.type]  # the curve's own history is read with it
            going += [end for own, end in at.sources.items() if not own.startswith(held) and (self.scene.row(at, MaText.leaf(own)) or ("", ""))[1] != "message"]
        return ""

    def _holds(self, node: MaNode, plug: str) -> Optional[List[Tuple[int, str]]]:
        """What is wired into *plug* of *node*, or into its parts, where *node* gives that on as it
        holds it: an attribute a person gave it, or one it does not make; ``None`` where it may."""
        whole = self.values.source(node, plug)
        fed = [whole] if whole else [self.values.source(node, part) for part in self.values.parts(node, plug)]
        ends = [(there.id, name) for there, name in filter(None, fed)]
        return ends if MaText.leaf(plug) in node.added or ends and not self.values.makes(node, plug) else None

    def _rides(self, node: MaNode) -> bool:
        """Whether *node* is a rivet that is worked out wherever the file plays it to, or is switched off."""
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        return not self.values.lets(node) or MaRivet.carries(self.values, node) and not MaTextScene(self.scene, self.values).strays(node)

    def _worked(self, node: MaNode) -> bool:
        if node.type in MaRivet.LAST:
            return self._rides(node)
        if node.type in MaRivet.PLACES:
            return len(MaRivet.pins(self.values, node)) == len(self.values.indices(node, MaRivet.PLACES[node.type]))
        if node.type == "HIKState2SK":
            return self._solves(node)
        if node.type == "expression":
            return bool(self.values._made(node)) or not node.outs
        if node.type == "curveInfo":
            return bool(self.values._made(node))
        if node.type == "character":  # a character set passes its members' numbers on, but for what its clips play
            return not any(self.scene.nodes[uid].type == "clipScheduler" for uid, _plug in node.sources.values())
        return self.values.computes(node) or node.default or not node.sources

    def _solves(self, node: MaNode) -> bool:
        """Whether the solve of the character *node* (its ``HIKState2SK``) is worked out here
        on every frame of the file's range (``MaHumanIk.solves``): what one frame of it
        cannot be is left to Maya whole."""
        held = self._solved.get(node.id)
        if held is None:
            from pythontk.file_utils.ma_file.ma_humanik import MaHumanIk
            from pythontk.file_utils.ma_file.ma_scene import MaTextScene

            first, last = MaTextScene(self.scene, self.values).span()
            was = self.values.frame
            try:
                held = True
                for step in range(int(last - first) + 1):
                    self.values.go(first + step)
                    if not MaHumanIk(self.values, node).solves():
                        held = False
                        break
            finally:
                self.values.go(was)
            self._solved[node.id] = held
        return held

    # ---------------------------------------------------------------- the words
    @classmethod
    def told(cls, held: Mapping[str, Union[str, Sequence[str]]], one: str, many: str, what: str) -> str:
        """The sentence that says *what* of the things *held* (``{name: its kind, or its
        kinds}``), whichever way a scene goes: *one* and *many* are the noun and the verb.

        Example:
            >>> MaUnread.told({"sail": "nurbsSurface"}, *MaUnread.LEFT_OUT)
            '1 object (sail) lands empty: what it draws is left out (nurbsSurface).'
        """
        return f"{cls._listed(held, one, many)} {what} ({cls._kinds(held)})."

    def _named(self, uid: int) -> str:
        """What a person calls the shape *uid*: its transform."""
        return self.scene.nodes[self.scene.nodes[uid].parents[0]].name

    @classmethod
    def _some(cls, names: Iterable[str], most: Optional[int] = None) -> str:
        names, most = list(names), most or cls.NAMES
        more = len(names) - most
        return ", ".join(names[:most]) + (f" and {more} more" if more > 0 else "")

    @classmethod
    def _listed(cls, held: Mapping[str, Any], one: str, many: str) -> str:
        noun, _space, does = (one if len(held) == 1 else many).partition(" ")
        return f"{len(held)} {noun} ({cls._some(held)}) {does}"

    @classmethod
    def _kinds(cls, held: Mapping[str, Union[str, Sequence[str]]]) -> str:
        kinds = {kind for value in held.values() for kind in ((value,) if isinstance(value, str) else value)}
        return cls._some(sorted(kinds), cls.KINDS)
