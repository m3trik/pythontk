# !/usr/bin/python
# coding=utf-8
"""One auto-instancing run, from the nodes picked to the instances made, with no DCC.

A run finds the nodes that draw the same geometry, asks the strategy what each group of
them becomes, has the copies draw one mesh, and merges what is left over. After it the
scene draws and moves as it did before: an instance is the copy itself, with another mesh
in place of its own, and what would lose something by it is left as it is and named. The
settings, which node is the prototype, the order groups are processed in, what is left
alone and what is reported are written here. The scene is the host's:
:class:`AutoInstancerBase` reaches it through :attr:`~AutoInstancerBase.HOST`, an
:class:`AutoInstancerHost`, reads geometry through :attr:`~AutoInstancerBase.MATCHER`
and takes combined meshes apart through :attr:`~AutoInstancerBase.RECONSTRUCTOR`. A
host library's ``AutoInstancer`` binds its own three.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import chain, count
from typing import (
    Any,
    Callable,
    Dict,
    Hashable,
    Iterable,
    Iterator,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled
from pythontk.core_utils.engines.instancing.assembly_reconstructor import (
    AssemblyReconstructorBase,
    AssemblyReconstructorHost,
    PureAssemblyReconstructorHost,
)
from pythontk.core_utils.engines.instancing.geometry_matcher import (
    GeometryMatcherBase,
)
from pythontk.core_utils.engines.instancing.instance_grouping import InstanceGrouping
from pythontk.core_utils.engines.instancing.instancing_strategy import (
    InstancingStrategy,
    StrategyConfig,
    StrategyType,
)
from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.str_utils._str_utils import StrUtils

__all__ = ["AutoInstancerBase", "AutoInstancerHost", "PureAutoInstancerHost"]


@runtime_checkable
class AutoInstancerHost(AssemblyReconstructorHost, Protocol):
    """What an auto-instancing run asks of the host's scene, beside what taking combined
    meshes apart does: one adapter serves both.
    """

    def scope(self) -> List[Any]:
        """What a run given no nodes works on: the selection, or the whole scene."""

    def editable(self, nodes: Iterable[Any]) -> List[Any]:
        """The live ones of *nodes* a run may replace, each once: none that is locked,
        referenced or linked. Said of each alone, whatever it holds."""

    def tree(self, nodes: Iterable[Any]) -> List[Any]:
        """The live ones of *nodes*, each with everything beneath it, each once."""

    def ancestors(self, node: Any) -> List[Any]:
        """The nodes *node* stands beneath, its parent's parents included."""

    def triangle_count(self, node: Any) -> int:
        """The triangles of the mesh *node* draws or, for a group, of all beneath it."""

    def share(self, node: Any, prototype: Any, transform: Any) -> None:
        """Have *node* draw *prototype*'s mesh in place of its own, where that was drawn.

        The node stays, with all it has but the mesh. Where the new one would not lie
        right without it, the node's frame moves, and what stands beneath keeps its place.
        Whatever stops this, an interrupt too, raises with the scene as it was.

        Parameters:
            transform: The matcher's, laying *prototype*'s mesh on *node*'s (``None``: it
                lies there, and the frame stays).
        """

    def unmergeable(self, nodes: List[Any]) -> Dict[Any, str]:
        """Those of *nodes* that :meth:`combine` cannot take, or would lose something of
        (:meth:`ties`, *parting*), each with the reason in words."""

    def combine(
        self, nodes: List[Any], by_material: bool, by_distance: bool, threshold: float
    ) -> List[Any]:
        """Merge *nodes* into one mesh a material and a cluster (nodes within
        *threshold* of each other), as asked, and return the meshes."""

    def one_undo(self, name: str, edit: Callable[[], Any]) -> Any:
        """Run *edit* as one undo step called *name* and return its answer. One step
        inside another is part of it."""

    def reveal(self, nodes: List[Any]) -> None:
        """Keep *nodes*, which a run made, in a view that shows only some nodes."""

    def select(self, nodes: List[Any]) -> List[Any]:
        """Select *nodes*, where there are any, and return those selected."""


class PureAutoInstancerHost(PureAssemblyReconstructorHost):
    """The :class:`AutoInstancerHost` with no scene: every node is live, stands alone and
    draws nothing, nothing is shared or merged, and an edit is only run."""

    def scope(self) -> List[Any]:
        return []

    def editable(self, nodes: Iterable[Any]) -> List[Any]:
        return list(dict.fromkeys(self.live(nodes)))

    def tree(self, nodes: Iterable[Any]) -> List[Any]:
        return list(dict.fromkeys(self.live(nodes)))

    def ancestors(self, node: Any) -> List[Any]:
        return []

    def triangle_count(self, node: Any) -> int:
        return 0

    def share(self, node: Any, prototype: Any, transform: Any) -> None:
        pass

    def unmergeable(self, nodes: List[Any]) -> Dict[Any, str]:
        return {}

    def combine(
        self, nodes: List[Any], by_material: bool, by_distance: bool, threshold: float
    ) -> List[Any]:
        return []

    def one_undo(self, name: str, edit: Callable[[], Any]) -> Any:
        return edit()

    def reveal(self, nodes: List[Any]) -> None:
        pass

    def select(self, nodes: List[Any]) -> List[Any]:
        return list(nodes)


class InstanceCandidate:
    """A node that may become an instance.

    Attributes:
        node: The node.
        name: What it goes by.
        path: What tells it from another of that name.
        size: How many nodes are matched with it: itself, and what a whole group holds.
        relative_transform: The matcher's transform that lays the prototype's geometry on
            this node's, or ``None`` where it lies there already.
        pairs: Each node that draws a mesh in the prototype, its twin here, and the
            transform that lays the one's mesh on the other's: the node itself or, for a
            whole group, those it holds.
    """

    def __init__(self, host: AutoInstancerHost, node: Any, size: int = 1):
        self.node = node
        self.name, self.path = host.names(node)
        self.size = size
        self.relative_transform: Any = None
        self.pairs: List[Tuple[Any, Any, Any]] = []

    def __repr__(self) -> str:
        return f"<InstanceCandidate {self.path}>"


class InstanceGroup:
    """Nodes of one geometry: a prototype, and the members to become its instances."""

    def __init__(self, prototype: InstanceCandidate):
        self.prototype = prototype
        self.members: List[InstanceCandidate] = []

    def __repr__(self) -> str:
        return f"<InstanceGroup {self.prototype.path} members={len(self.members)}>"


class _PartSetting:
    """A setting the instancer's parts hold, read and changed on the instancer.

    Parameters:
        parts: The instancer's attributes that hold it.
    """

    def __init__(self, *parts: str):
        self._parts = parts

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, instancer: Any, owner: Optional[type] = None) -> Any:
        if instancer is None:
            return self
        return getattr(getattr(instancer, self._parts[0]), self._name)

    def __set__(self, instancer: Any, value: Any) -> None:
        for part in self._parts:
            setattr(getattr(instancer, part), self._name, value)


class AutoInstancerBase(LoggingMixin):
    """Convert matching meshes into instances; see the module docstring.

    A run changes neither how the scene draws nor how it moves, for keyed, rigged and
    hidden nodes too: an instance is the copy itself, its mesh alone exchanged. One that
    would lose something by it, or that fails, is left as it was and named with the reason
    (:attr:`last_run_summary`), and the rest go on. So is what would lose something by
    being taken apart or merged. A run is one undo step, and stops at the ambient
    ``ptk.CancelScope``: nothing is half made by that, and what was done undoes as one.

    Parameters:
        tolerance: The farthest a vertex may stand from its twin.
        scale_tolerance: Above 0, a copy of any uniform size is instanced too, its size on
            the instance's transform. ``None``: so with *separate_combined* (an
            assembly's copies are), not without (a resized prop stays its own).
        require_same_material: Only nodes that wear the same materials on the same faces
            match. Off, a copy wears the prototype's.
        check_uvs: Only meshes with the same UVs match. Off, a copy has the prototype's, and
            its texture can change.
        check_hierarchy: Match whole groups, not each mesh. *separate_combined* sets its
            own.
        separate_combined: Take combined meshes apart first, and put the parts that
            repeat back together as assemblies.
        combine_assemblies: With *separate_combined*, make each copy of a repeated
            assembly one mesh, so whole assemblies are instanced.
        combine_non_instanced: Merge what became no instance, for fewer draw calls. Not
            for nodes that move or are needed one by one (*is_static*,
            *needs_individual*).
        combine_by_material: Merge into one mesh a material.
        combine_by_distance: Merge only what stands close together.
        combine_distance_threshold: How close that is.
        verbose: Log what the run did.
        search_radius_mult: How far, in part sizes, an assembly reaches for a part.
        is_static: The nodes never move.
        needs_individual: Each node must stay one that can be addressed.
        will_be_lightmapped: The nodes get lightmaps.
        can_gpu_instance: The target renderer can GPU-instance.
        log_level: The logger's level.

    Attributes:
        last_run_summary: What the last run found and made
            (:meth:`InstanceGrouping.default_summary`).
    """

    #: The host adapter (:class:`AutoInstancerHost`) the scene is reached through.
    HOST: AutoInstancerHost = PureAutoInstancerHost()
    #: The class that compares geometry, bound to the host.
    MATCHER = GeometryMatcherBase
    #: The class that takes combined meshes apart, bound to the host.
    RECONSTRUCTOR = AssemblyReconstructorBase

    #: The strategies a group is instanced under. ``COMBINE`` too: shared geometry saves
    #: memory and stays editable as one, whatever draw calls the engine makes of it.
    #: Leaving such a group out let the pass over single meshes shred whole assemblies.
    CONVERTIBLE = (StrategyType.GPU_INSTANCE, StrategyType.COMBINE)

    tolerance = _PartSetting("matcher")
    scale_tolerance = _PartSetting("matcher")
    require_same_material = _PartSetting("matcher")
    check_uvs = _PartSetting("matcher")
    combine_assemblies = _PartSetting("reconstructor")
    search_radius_mult = _PartSetting("reconstructor")
    verbose = _PartSetting("matcher", "reconstructor")

    def __init__(
        self,
        tolerance: float = 0.001,
        scale_tolerance: Optional[float] = None,
        require_same_material: Union[bool, int] = True,
        check_uvs: bool = True,
        check_hierarchy: bool = False,
        separate_combined: bool = False,
        combine_assemblies: bool = True,
        combine_non_instanced: bool = True,
        combine_by_material: bool = True,
        combine_by_distance: bool = True,
        combine_distance_threshold: float = 10000.0,
        verbose: bool = True,
        search_radius_mult: float = 1.5,
        is_static: bool = True,
        needs_individual: bool = False,
        will_be_lightmapped: bool = False,
        can_gpu_instance: bool = True,
        log_level: str = "WARNING",
    ) -> None:
        super().__init__()
        self.set_log_level(log_level)
        self.check_hierarchy = check_hierarchy
        self.separate_combined = separate_combined
        self.combine_non_instanced = combine_non_instanced
        self.combine_by_material = combine_by_material
        self.combine_by_distance = combine_by_distance
        self.combine_distance_threshold = combine_distance_threshold

        self.strategy_config = StrategyConfig(
            is_static=is_static,
            needs_individual=needs_individual,
            will_be_lightmapped=will_be_lightmapped,
            can_gpu_instance=can_gpu_instance,
        )
        self.strategy_analyzer = InstancingStrategy(
            self.strategy_config, count_triangles=self.HOST.triangle_count
        )

        if scale_tolerance is None:
            scale_tolerance = 1.0 if separate_combined else 0.0
        self.matcher = self.MATCHER(
            tolerance=tolerance,
            scale_tolerance=scale_tolerance,
            require_same_material=require_same_material,
            check_uvs=check_uvs,
            verbose=verbose,
        )
        self.reconstructor = self.RECONSTRUCTOR(
            matcher=self.matcher,
            combine_assemblies=combine_assemblies,
            search_radius_mult=search_radius_mult,
            verbose=verbose,
        )
        self._reset()

    # ------------------------------------------------------------------ run summary
    @staticmethod
    def default_summary() -> Dict[str, object]:
        """A zeroed :attr:`last_run_summary`
        (:meth:`InstanceGrouping.default_summary` has its keys)."""
        return InstanceGrouping.default_summary(InstancingStrategy.MICRO_TRI_THRESHOLD)

    def _reset(self) -> None:
        """Forget what the last run read, found and left."""
        self.last_run_summary = InstanceGrouping.default_summary(
            self.strategy_analyzer.MICRO_TRI_THRESHOLD
        )
        self.matcher.clear_cache()
        self.reconstructor.edited = False
        self._left: Dict[Hashable, Tuple[str, str]] = {}  # name and reason, by identity
        self._shared: Set[Any] = set()  # the nodes that draw a shared mesh now
        self._followers: Dict[Any, List[Any]] = {}  # what was given a node's mesh
        self._grouping: List[Any] = []
        self._tied: Dict[bool, Dict[Any, str]] = {}  # of those, turned or not, once asked
        self._apart: Dict[Any, str] = {}  # what alone tells a node from another
        self._units: Set[Any] = set()  # the meshes made of whole assemblies

    def _leave(self, reasons: Dict[Any, str]) -> None:
        """Note why nodes are left as they are; the first reason a node is given stands."""
        for node, reason in reasons.items():
            name = self.HOST.names(node)[0]
            self._left.setdefault(self.HOST.identity(node), (name, reason))

    def _report_left(self, made: Sequence[Any]) -> None:
        """Say what was left, less what became an instance or was merged after all."""
        kept = self._shared.union(made)
        left = [
            {"name": name, "reason": reason}
            for identity, (name, reason) in self._left.items()
            for node in self.HOST.live([identity])
            if node not in kept
        ]
        left.sort(key=lambda entry: StrUtils.natural_sort_key(entry["name"]))
        self.last_run_summary["left"] = left
        if left:
            said = ", ".join(f"{entry['name']} ({entry['reason']})" for entry in left)
            self.logger.warning("Left as they are: %s", said)

    def _find_apart(self, combining: bool) -> List[Tuple[str, str, Hashable, Any]]:
        """What would be an instance but for its UVs or its shading, of a whole group the
        group alone: which of the two, its name, what finds it again and its counts."""
        host, shared = self.HOST, set(chain(*self._followers.values()))
        apart = []
        for node in host.live(self._apart):
            above = self._apart.keys() & set(host.ancestors(node))
            if node in shared or above or self._skipped(node, 2, combining)[0]:
                continue
            name, word = host.names(node)[0], self._apart[node]
            apart.append((word, name, host.identity(node), self._counts(node)))
        return sorted(apart, key=lambda entry: StrUtils.natural_sort_key(entry[1]))

    def _counts(self, node: Any) -> Any:
        """The counts of the mesh *node* draws now, or ``None``."""
        mesh = self.matcher.HOST.mesh(node)
        return None if mesh is None else self.matcher.HOST.counts(mesh)

    def _report_apart(self, apart: List[Tuple[str, str, Hashable, Any]]) -> None:
        """Say what :meth:`_find_apart` found before the rest was merged, and how many of
        those are gone into another mesh since, or have others in theirs."""
        summary = self.last_run_summary
        for word, name, identity, counts in apart:
            summary["apart"].setdefault(word, []).append(name)
            live = self.HOST.live([identity])
            if not live or self._counts(live[0]) != counts:
                combined = summary["apart_combined"]
                combined[word] = combined.get(word, 0) + 1

    @staticmethod
    def format_summary(summary: Dict[str, object], output_count: int) -> str:
        """What a run did, in words: ASCII lines, for a message box or a console.

        Parameters:
            summary: The run's :attr:`last_run_summary`.
            output_count: How many nodes the run returned.
        """
        return InstanceGrouping.format_summary(
            summary, output_count, InstancingStrategy.MICRO_TRI_THRESHOLD
        )

    # ------------------------------------------------------------------ the run
    @classmethod
    def run_once(
        cls,
        nodes: Optional[Sequence[Any]] = None,
        *,
        return_summary: bool = False,
        select: bool = False,
        progress_callback: Optional[Callable[..., Any]] = None,
        **config: Any,
    ) -> Union[List[Any], Tuple[List[Any], Dict[str, object]]]:
        """Build an instancer of *config* and :meth:`run` it, as one undo step.

        Parameters:
            nodes: :meth:`run`'s.
            return_summary: Return ``(made, summary)``, the run's
                :attr:`last_run_summary`.
            select: Select what the run made, and return what was selected.
            progress_callback: :meth:`run`'s.
            **config: The class's own parameters.
        """
        instancer = cls(**config)

        def edit() -> List[Any]:
            made = instancer.run(nodes, progress_callback)
            return cls.HOST.select(made) if select else made

        made = cls.HOST.one_undo("Auto Instance", edit)
        return (made, instancer.last_run_summary) if return_summary else made

    def run(
        self,
        nodes: Optional[Sequence[Any]] = None,
        progress_callback: Optional[Callable[..., Any]] = None,
    ) -> List[Any]:
        """Find the matching meshes and instance them, as one undo step.

        Parameters:
            nodes: What to work on. ``None``: the selection, or the whole scene.
            progress_callback: Called with ``(done, total, what is being done)`` as the
                run goes; the run stops where it answers ``False``.

        Returns:
            The prototypes and their instances, then the meshes the rest was merged into
            (*combine_non_instanced*).

        Raises:
            OperationCancelled: The run was stopped; its message says what that left
                (:meth:`InstanceGrouping.format_stopped`).
        """
        if nodes is None:
            nodes = self.HOST.scope()

        def edit() -> List[Any]:
            self._progress = progress_callback
            try:
                made = self._run([node for node in nodes if node is not None])
            except OperationCancelled as stopped:
                self.reconstructor.cleanup_empty_sources()  # they mean nothing now
                self.reconstructor.cleanup_empty_assembly_groups()
                said = InstanceGrouping.format_stopped(self.reconstructor.edited)
                raise OperationCancelled(said, stopped.scope, stopped.reason) from stopped
            finally:
                self._progress = None
            self.HOST.reveal(made)
            return made

        return self.HOST.one_undo("Auto Instance", edit)

    #: What a run in progress reports to (:meth:`run`).
    _progress: Optional[Callable[..., Any]] = None

    def _tell(self, stage: str, done: Optional[int] = None, total: int = 0) -> None:
        """Say how far the run is, some hundred times a *stage*, and stop it where a person
        asked for that."""
        if total and done and done * 100 // total == (done - 1) * 100 // total:
            CancelScope.check()
        else:
            CancelScope.report(self._progress, done, total or None, stage)

    def _run(self, nodes: List[Any]) -> List[Any]:
        """The body of :meth:`run`."""
        self._reset()
        check_hierarchy = self.check_hierarchy
        if self.separate_combined:
            # Taking meshes apart edits every one it is given.
            self._tell("Separating combined meshes")
            nodes = self._unlocked(self.HOST.tree(nodes))
            nodes = self.reconstructor.separate_combined_meshes(nodes)
            self._tell("Finding assemblies")
            nodes = self.reconstructor.reassemble_assemblies(nodes)
            if self.combine_assemblies:
                nodes = self.reconstructor.combine_reassembled_assemblies(nodes)
            check_hierarchy = not self.combine_assemblies
            # After the reassembly, which measures how the parts touch as they were. Not
            # without it: plain copies one of which was frozen or repivoted are kept
            # apart, and this would make them one.
            nodes = self.reconstructor.canonicalize_leaf_meshes(nodes)
            self._leave(self.reconstructor.left)

        groups = self.find_instance_groups(nodes, check_hierarchy=check_hierarchy)
        groups.sort(key=self._processing_order)

        # A copy below the micro threshold is cheaper merged than instanced, where the
        # rest is merged at all: all but a whole assembly, a unit of any size.
        combining = (
            self.combine_non_instanced
            and self.strategy_config.is_static
            and not self.strategy_config.needs_individual
        )
        made, report = self._process_groups(groups, check_hierarchy, combining)

        if self.separate_combined and not self.combine_assemblies:
            # The meshes of assemblies that did not match whole. What the instances hold
            # is shared already; what the prototypes hold may still find a match.
            instances = [node for entry in report for node in entry["instances"][1:]]
            leaves = self.find_instance_groups(
                self._leaf_meshes(nodes, made, instances), check_hierarchy=False
            )
            more, leaf_report = self._process_groups(leaves, False, combining)
            made += more
            report += leaf_report

        self.reconstructor.cleanup_empty_sources()
        apart = self._find_apart(combining)
        if combining:
            self._tell("Merging the rest")
            made += self._combine_non_instanced(nodes, made)
            self.reconstructor.cleanup_empty_assembly_groups()
        self._report_apart(apart)

        made = self.HOST.live(made)
        self._report_left(made)
        if self.verbose:
            self._log_report(report, len(groups))
        return made

    def _unlocked(self, nodes: List[Any]) -> List[Any]:
        """The live ones of *nodes* less what may not be edited; its meshes are noted."""
        editable = self.HOST.editable(nodes)
        held = set(self.HOST.live(nodes)).difference(editable)
        self._leave(
            {
                node: "locked or referenced"
                for node in held
                if self.matcher.mesh(node) is not None
            }
        )
        return editable

    def _processing_order(self, group: InstanceGroup) -> Tuple:
        """What holds most first, so a whole assembly goes before the groups its parts are
        in: an instance's frame may move, and by the parts' the assembly's transforms were
        read. Then the shallowest members, then the prototype's name."""
        nodes = [c.node for c in group.members] or [group.prototype.node]
        prototype = group.prototype
        return (
            -prototype.size,
            min(len(self.HOST.ancestors(node)) for node in nodes),
            StrUtils.natural_sort_key(prototype.name),
            prototype.path,
        )

    def _leaf_meshes(
        self, nodes: List[Any], done: Sequence[Any], made: Sequence[Any]
    ) -> List[Any]:
        """The nodes with a mesh among *nodes* and what is beneath them: nothing a caller
        did not hand in, none of *done*, and none of *made* or beneath them."""
        skip = {*self.HOST.live(done), *self.HOST.tree(made)}
        return [
            node
            for node in self.HOST.tree(nodes)
            if node not in skip and self.matcher.mesh(node) is not None
        ]

    def _combine_non_instanced(
        self, nodes: List[Any], instanced: Sequence[Any]
    ) -> List[Any]:
        """Merge what became no instance, and return the meshes made.

        An assembly is a unit, instanced or not: neither the mesh made of one nor a part
        still in its group is left over. Nor is what stands beneath a node that was
        instanced. Only what is kept in the same place is made one
        (:meth:`AutoInstancerHost.belongs`).
        """
        host = self.HOST
        left = self._leaf_meshes(nodes, (), instanced)
        units = {
            *host.instanced(left),
            *host.live(self.reconstructor.combined_assemblies),
        }
        groups = set(self.reconstructor.assembly_groups())
        left = [
            node
            for node in left
            if node not in units and groups.isdisjoint(host.ancestors(node))
        ]
        held = self.matcher.bound(left)
        held.update(host.unmergeable([node for node in left if node not in held]))
        self._leave(held)
        left = [node for node in left if node not in held]
        combined = []
        for alike in IterUtils.group_by_shared(left, lambda node: [host.belongs(node)]):
            if len(alike) > 1:
                CancelScope.check()
                self.reconstructor.edited = True
                combined += host.combine(
                    alike,
                    by_material=self.combine_by_material,
                    by_distance=self.combine_by_distance,
                    threshold=self.combine_distance_threshold,
                )
        if not combined:
            return []
        self.logger.info(
            "Combined %s non-instanced meshes into %s", len(left), len(combined)
        )
        return combined

    # ------------------------------------------------------------------ the groups
    def find_instance_groups(
        self,
        nodes: Optional[Sequence[Any]] = None,
        check_hierarchy: Optional[bool] = None,
    ) -> List[InstanceGroup]:
        """Group the nodes that draw the same geometry; a node alone is a group with no
        members.

        Parameters:
            nodes: What to group. ``None``: the selection, or the whole scene.
            check_hierarchy: Match whole groups; ``None``: as the instancer is set.
        """
        if nodes is None:
            nodes = self.HOST.scope()
        if check_hierarchy is None:
            check_hierarchy = self.check_hierarchy

        # What separating or an earlier run edited is read again. What is read now holds
        # while groups are processed: sharing a mesh moves no other's geometry.
        self.matcher.clear_cache()
        self._tied = {}

        nodes = self._unlocked(nodes)
        if check_hierarchy:  # a group goes with all it holds, or not at all
            beneath = self.HOST.tree(nodes)
            held = set(beneath).difference(self.HOST.editable(beneath))
            holders = {above for node in held for above in self.HOST.ancestors(node)}
            holders = holders.intersection(nodes)
            self._leave(dict.fromkeys(holders, "holding what is locked or referenced"))
            nodes = [node for node in nodes if node not in holders]
        self._grouping = nodes

        signed: Dict[Tuple, List[InstanceCandidate]] = defaultdict(list)
        for at, node in enumerate(nodes, 1):
            self._tell("Reading meshes", at, len(nodes))
            if check_hierarchy:
                signature = self.matcher.get_hierarchy_signature(node)
                size, meshes = self._counted(signature)
            else:
                signature = self.matcher.get_mesh_signature(node)
                size, meshes = 1, signature is not None
            if meshes:  # lights and empty groups sign alike, and have nothing to share
                signed[signature].append(InstanceCandidate(self.HOST, node, size))

        if self.combine_assemblies and not check_hierarchy:
            signed = InstanceGrouping.merge_similar_signatures(
                signed, logger=self.logger
            )
        self.logger.debug("%s unique signatures", len(signed))
        done, total = count(1), sum(map(len, signed.values()))
        groups = [
            group
            for candidates in signed.values()
            for group in self._grouped(
                candidates,
                check_hierarchy,
                lambda: self._tell("Comparing meshes", next(done), total),
            )
        ]
        self._leave({n: f"own {word}" for n, word in self.matcher.differences.items()})
        return groups

    @classmethod
    def _counted(cls, hierarchy_signature: Tuple) -> Tuple[int, int]:
        """How many nodes a hierarchy so signed has, and how many of them draw a mesh."""
        _, mesh, beneath = hierarchy_signature
        held = [cls._counted(child) for child, _ in beneath]
        nodes, meshes = map(sum, zip((1, mesh is not None), *held))
        return nodes, meshes

    def _grouped(
        self,
        candidates: List[InstanceCandidate],
        check_hierarchy: bool,
        settled: Callable[[], None] = CancelScope.check,
    ) -> Iterator[InstanceGroup]:
        """Group *candidates*, live and signed alike, by comparing them; *settled* is called
        for each once its group is known.

        The first is the prototype the rest are compared with; those that do not match it,
        or cannot take its mesh, are grouped among themselves. An instance comes first, so
        its set grows, then the order of names: a run repeated gives the same.
        """
        if len(candidates) == 1:
            settled()
            yield InstanceGroup(candidates[0])
            return
        instanced = self.HOST.instanced([candidate.node for candidate in candidates])
        left = sorted(
            candidates,
            key=lambda c: (
                c.node not in instanced,
                StrUtils.natural_sort_key(c.name),
                c.path,
            ),
        )
        while left:
            group, rest, left = InstanceGroup(left[0]), left[1:], []
            settled()
            for candidate in rest:
                if self._paired(group.prototype.node, candidate, check_hierarchy):
                    group.members.append(candidate)
                    settled()
                else:
                    left.append(candidate)
                    CancelScope.check()
            yield group

    def _paired(
        self, prototype: Any, candidate: InstanceCandidate, check_hierarchy: bool
    ) -> bool:
        """Whether *candidate* can become an instance of *prototype*, its
        :attr:`~InstanceCandidate.pairs` filled in where it can.

        A copy whose mesh was turned or moved within its frame has the frame moved for it,
        which what holds or follows that frame does not allow. What was given a mesh of
        *candidate*'s before goes with it.
        """
        matcher, node = self.matcher, candidate.node
        if check_hierarchy:
            same, transform = matcher.are_hierarchies_identical(
                prototype, node, is_root=True
            )
        else:
            same, transform = matcher.are_meshes_identical(prototype, node)
        if not same:
            if node not in self._apart:
                word = matcher.kept_apart_by(prototype, node, whole=check_hierarchy)
                if word:
                    self._apart[node] = word
            return False
        pairs = [(prototype, node, transform)]
        if check_hierarchy:
            pairs = list(matcher.mesh_pairs(prototype, node))
        pairs += [
            (own, follower, turned)
            for own, twin, turned in pairs
            for follower in self._followers.get(twin, ())
        ]
        held = {}
        for _, twin, moved in pairs:
            if moved is None:
                continue
            turned = self._turns(moved)
            if turned not in self._tied:
                nodes = [*self._grouping, *chain(*self._followers.values())]
                nodes = self.HOST.tree(nodes) if check_hierarchy else nodes
                nodes = [node for node in nodes if matcher.mesh(node) is not None]
                self._tied[turned] = self.HOST.ties(nodes, turned=turned)
            if twin in self._tied[turned]:
                held[twin] = self._tied[turned][twin]
        self._leave(held)
        if held:
            return False
        candidate.relative_transform, candidate.pairs = transform, pairs
        return True

    def _turns(self, transform: Any) -> bool:
        """Whether *transform* turns, beside moving and a uniform size."""
        import numpy as np

        linear = self.matcher.HOST.rows(transform)[:3, :3]
        linear = linear / np.cbrt(np.linalg.det(linear))
        return bool(abs(linear - np.eye(3)).max() > 1e-4)

    # ------------------------------------------------------------------ the instances
    def _process_groups(
        self, groups: List[InstanceGroup], check_hierarchy: bool, combining: bool
    ) -> Tuple[List[Any], List[Dict[str, Any]]]:
        """Instance each group its strategy converts.

        Parameters:
            combining: What becomes no instance is merged after, so a group below the
                strategy's micro threshold is left to that, unless it is an assembly's.

        Returns:
            ``(nodes, report)``: the prototypes and instances, and an entry a group:
            ``prototype`` (its name), ``instance_count`` and ``instances`` (the prototype
            first).
        """
        summary = self.last_run_summary
        self._units = set(self.HOST.live(self.reconstructor.combined_assemblies))
        done, total = 0, sum(len(group.members) for group in groups)
        made: List[Any] = []
        report: List[Dict[str, Any]] = []
        covered: Set[Any] = set()  # what stands beneath an instance
        for group in (
            now
            for group in groups
            for now in self._uncovered(group, covered, check_hierarchy)
        ):
            prototype = group.prototype
            node = prototype.node
            self._tell("Making instances", done, total)
            done += len(group.members)
            summary["matched_groups"] += 1
            alike = len(group.members) + 1
            reason, triangles = self._skipped(node, alike, combining)
            if reason:
                summary[self.SKIPPED[reason]] += 1
                skipped = dict(
                    name=prototype.name, reason=reason, count=alike, tris=triangles
                )
                summary["details"].append(skipped)
                if self.verbose:
                    self.logger.info("Not instanced: %s", skipped)
                continue

            instances, created = self._convert_group_to_instances(group)
            if not instances:
                continue
            if check_hierarchy:
                covered.update(self.HOST.tree(instances))
            instances.insert(0, node)
            made += instances
            summary["instanced_groups" if created else "shared_groups"] += 1
            summary["instances_created"] += created
            report.append(
                {
                    "prototype": prototype.name,
                    "instance_count": created,
                    "instances": instances,
                }
            )
        return made, report

    #: Why a group is not instanced, and where a run counts those.
    SKIPPED = {"kept_separate": "kept_separate_groups", "too_simple": "simple_groups"}

    def _skipped(
        self, node: Any, alike: int, combining: bool
    ) -> Tuple[Optional[str], int]:
        """Which of :attr:`SKIPPED` a group of *alike* nodes such as *node* is, or
        ``None``, and *node*'s triangles."""
        strategy = self.strategy_analyzer
        triangles = self.HOST.triangle_count(node)
        kind = strategy.evaluate(alike, triangle_count=triangles)
        if kind not in self.CONVERTIBLE:
            return "kept_separate", triangles
        simple = kind is StrategyType.COMBINE and triangles < strategy.MICRO_TRI_THRESHOLD
        if combining and simple and node not in self._units:
            return "too_simple", triangles
        return None, triangles

    def _uncovered(
        self, group: InstanceGroup, covered: Set[Any], check_hierarchy: bool
    ) -> Iterator[InstanceGroup]:
        """What is left of *group* after the whole groups before it, as groups that still
        have a member.

        Where its prototype went with one, the rest are grouped again: the transforms they
        hold are that one's. A member that others were given a mesh of since is paired
        again, to take them with it.
        """
        members = [member for member in group.members if member.node not in covered]
        prototype = group.prototype.node
        if prototype in covered:
            for group in self._grouped(members, check_hierarchy) if members else ():
                if group.members:
                    self.logger.debug(
                        "Prototype gone; promoted survivor %s", group.prototype
                    )
                    yield group
            return
        group.members = [
            member
            for member in members
            if self._followers.keys().isdisjoint(twin for _, twin, _ in member.pairs)
            or self._paired(prototype, member, check_hierarchy)
        ]
        if group.members:
            yield group

    def _convert_group_to_instances(self, group: InstanceGroup) -> Tuple[List[Any], int]:
        """Have each member draw what the prototype does, and return those that do and how
        many did not before. One that fails is noted; what a group of it shares by then is
        drawn the same."""
        instances, created = [], 0
        for member in group.members:
            CancelScope.check()
            mesh = self.matcher.mesh
            new = any(mesh(own) != mesh(twin) for own, twin, _ in member.pairs)
            try:
                for own, twin, transform in member.pairs:
                    if self.matcher.mesh(own) != self.matcher.mesh(twin):
                        self.reconstructor.edited = True
                        self.HOST.share(twin, own, transform)
                    self._shared.update((own, twin))
                    self._followers.setdefault(own, []).append(twin)
            except Exception as error:
                self._leave({member.node: str(error)})
                continue
            instances.append(member.node)
            created += new
        return instances, created

    def _log_report(self, report: List[Dict[str, Any]], group_count: int) -> None:
        self.logger.info(
            "AutoInstancer processed %s groups and created %s instances",
            group_count,
            sum(entry["instance_count"] for entry in report),
        )
        for entry in report:
            self.logger.info(
                " - %s → %s instances", entry["prototype"], entry["instance_count"]
            )
