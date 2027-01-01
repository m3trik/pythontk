# !/usr/bin/python
# coding=utf-8
import fnmatch
from difflib import SequenceMatcher
from typing import Any, Dict, List, Set, Callable, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

from .hierarchy_path import HierarchyPath


class DifferenceType(Enum):
    """Types of differences that can be found between hierarchies."""

    MISSING = "missing"
    EXTRA = "extra"
    MODIFIED = "modified"
    MOVED = "moved"


@dataclass
class HierarchyDifference:
    """Represents a single difference between hierarchies."""

    type: DifferenceType
    path: str
    details: Dict[str, Any] = field(default_factory=dict)
    item: Any = None

    def __str__(self) -> str:
        return f"{self.type.value}: {self.path} - {self.details}"


class HierarchyAnalyzer:
    """
    Analyzer for comparing hierarchical structures and identifying differences.

    This class provides comprehensive analysis capabilities for comparing
    two hierarchical structures and identifying various types of differences.
    """

    @staticmethod
    def compare_path_sets(
        current_paths: Set[str], reference_paths: Set[str]
    ) -> Dict[str, Set[str]]:
        """
        Compare two sets of hierarchical paths and categorize differences.

        Args:
            current_paths: Set of paths in current hierarchy
            reference_paths: Set of paths in reference hierarchy

        Returns:
            Dictionary with 'missing', 'extra', and 'common' path sets
        """
        return {
            "missing": reference_paths - current_paths,
            "extra": current_paths - reference_paths,
            "common": current_paths & reference_paths,
        }

    @staticmethod
    def analyze_hierarchy_differences(
        current_items: List[Any],
        reference_items: List[Any],
        path_extractor: Callable[[Any], str],
        attribute_extractors: Optional[Dict[str, Callable[[Any], Any]]] = None,
    ) -> List[HierarchyDifference]:
        """
        Perform comprehensive analysis of differences between hierarchies.

        Args:
            current_items: Items in current hierarchy
            reference_items: Items in reference hierarchy
            path_extractor: Function to extract path from item
            attribute_extractors: Functions to extract attributes for comparison

        Returns:
            List of detected differences
        """
        if attribute_extractors is None:
            attribute_extractors = {}

        differences = []

        # Build path mappings
        current_map = {path_extractor(item): item for item in current_items}
        reference_map = {path_extractor(item): item for item in reference_items}

        path_comparison = HierarchyAnalyzer.compare_path_sets(
            set(current_map), set(reference_map)
        )

        # Missing items (sorted — set iteration order is not deterministic)
        for missing_path in sorted(path_comparison["missing"]):
            differences.append(
                HierarchyDifference(
                    type=DifferenceType.MISSING,
                    path=missing_path,
                    details={"reason": "Path exists in reference but not in current"},
                    item=reference_map[missing_path],
                )
            )

        # Extra items
        for extra_path in sorted(path_comparison["extra"]):
            differences.append(
                HierarchyDifference(
                    type=DifferenceType.EXTRA,
                    path=extra_path,
                    details={"reason": "Path exists in current but not in reference"},
                    item=current_map[extra_path],
                )
            )

        # Compare attributes of common items
        for common_path in sorted(path_comparison["common"]):
            current_item = current_map[common_path]
            reference_item = reference_map[common_path]

            attribute_diffs = HierarchyAnalyzer._compare_item_attributes(
                current_item, reference_item, attribute_extractors
            )

            if attribute_diffs:
                differences.append(
                    HierarchyDifference(
                        type=DifferenceType.MODIFIED,
                        path=common_path,
                        details={"attribute_changes": attribute_diffs},
                        item=current_item,
                    )
                )

        return differences

    @staticmethod
    def _compare_item_attributes(
        current_item: Any,
        reference_item: Any,
        attribute_extractors: Dict[str, Callable[[Any], Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compare attributes of two items.

        Args:
            current_item: Item from current hierarchy
            reference_item: Item from reference hierarchy
            attribute_extractors: Functions to extract attributes

        Returns:
            Dictionary of attribute differences
        """
        differences = {}

        for attr_name, extractor in attribute_extractors.items():
            try:
                current_value = extractor(current_item)
                reference_value = extractor(reference_item)

                if current_value != reference_value:
                    differences[attr_name] = {
                        "current": current_value,
                        "reference": reference_value,
                    }
            except Exception as e:
                differences[attr_name] = {
                    "error": f"Failed to compare attribute: {str(e)}"
                }

        return differences

    @staticmethod
    def detect_moved_items(
        differences: List[HierarchyDifference],
        similarity_threshold: float = 0.8,
        path_separator: str = "|",
    ) -> List[HierarchyDifference]:
        """
        Detect items that may have been moved rather than deleted/added.

        Pairs MISSING with EXTRA differences by leaf-name similarity.
        Assignment is one-to-one and globally greedy: the most similar
        pair claims first, with path-text tiebreaks, so the result is
        deterministic regardless of input order. The input list is not
        modified — callers that want a refined view can drop the MISSING/
        EXTRA entries whose paths appear as a move's ``from_path`` /
        ``to_path`` (or use :meth:`HierarchyDiff.from_differences`).

        Args:
            differences: List of differences from analyze_hierarchy_differences
            similarity_threshold: Minimum similarity to consider items as moved
            path_separator: Character separating path components

        Returns:
            List of move differences, best match first
        """
        missing_diffs = [d for d in differences if d.type == DifferenceType.MISSING]
        extra_diffs = [d for d in differences if d.type == DifferenceType.EXTRA]
        if not missing_diffs or not extra_diffs:
            return []

        # Score every missing/extra leaf-name pairing above the threshold.
        candidates = []
        extra_names = [
            HierarchyPath.leaf(extra.path, path_separator) for extra in extra_diffs
        ]
        for m_idx, missing_diff in enumerate(missing_diffs):
            missing_name = HierarchyPath.leaf(missing_diff.path, path_separator)
            for e_idx, extra_name in enumerate(extra_names):
                similarity = SequenceMatcher(None, missing_name, extra_name).ratio()
                if similarity >= similarity_threshold:
                    candidates.append((similarity, m_idx, e_idx))

        candidates.sort(
            key=lambda c: (-c[0], missing_diffs[c[1]].path, extra_diffs[c[2]].path)
        )

        move_differences = []
        used_missing: Set[int] = set()
        used_extra: Set[int] = set()
        for similarity, m_idx, e_idx in candidates:
            if m_idx in used_missing or e_idx in used_extra:
                continue
            used_missing.add(m_idx)
            used_extra.add(e_idx)

            missing_diff = missing_diffs[m_idx]
            move_differences.append(
                HierarchyDifference(
                    type=DifferenceType.MOVED,
                    path=missing_diff.path,
                    details={
                        "from_path": missing_diff.path,
                        "to_path": extra_diffs[e_idx].path,
                        "similarity": similarity,
                    },
                    item=missing_diff.item,
                )
            )

        return move_differences

    # ------------------------------------------------------------------
    # Pairing passes over missing/extra PATH lists
    # ------------------------------------------------------------------
    # Each takes the pools still unexplained, pairs what it recognizes, and
    # returns ``(pairs, remaining_missing, remaining_extra)`` so a caller
    # chains them (reparented -> fuzzy renames -> suffix flattening, as both
    # DCC Hierarchy Syncs do) and each pass sees only what the ones before it
    # left.  Pure path-string logic; a host vetoes a pairing through a
    # predicate rather than a scene read here.

    @staticmethod
    def detect_reparented(
        missing: List[str],
        extra: List[str],
        compatible: Optional[Callable[[str, str], bool]] = None,
        path_separator: str = "|",
    ) -> Tuple[List[Dict[str, str]], List[str], List[str]]:
        """Pair items that exist in both pools under different parents.

        A leaf name found exactly once on each side is the same node moved:
        ``Grp|Leaf`` missing and ``Other|Leaf`` extra.  A leaf that repeats on
        either side is ambiguous and left alone.

        Parameters:
            missing: Reference paths absent from the current hierarchy.
            extra: Current paths absent from the reference.
            compatible: ``(reference_path, current_path) -> bool``; a host's
                veto for a pairing leaf identity alone cannot rule out (a
                missing mesh vs. a new empty group that shares its name).
                ``None`` accepts every pairing.
            path_separator: Character separating path components.

        Returns:
            ``(pairs, remaining_missing, remaining_extra)``; each pair is
            ``{"leaf", "reference_path", "current_path"}``.
        """
        missing_by_leaf: Dict[str, List[str]] = {}
        for p in missing:
            missing_by_leaf.setdefault(p.rsplit(path_separator, 1)[-1], []).append(p)
        extra_by_leaf: Dict[str, List[str]] = {}
        for p in extra:
            extra_by_leaf.setdefault(p.rsplit(path_separator, 1)[-1], []).append(p)

        pairs: List[Dict[str, str]] = []
        matched_missing: Set[str] = set()
        matched_extra: Set[str] = set()
        for leaf, m_paths in missing_by_leaf.items():
            e_paths = extra_by_leaf.get(leaf, [])
            if len(m_paths) != 1 or len(e_paths) != 1:
                continue
            if compatible is not None and not compatible(m_paths[0], e_paths[0]):
                continue
            pairs.append(
                {"leaf": leaf, "reference_path": m_paths[0], "current_path": e_paths[0]}
            )
            matched_missing.add(m_paths[0])
            matched_extra.add(e_paths[0])

        return (
            pairs,
            [p for p in missing if p not in matched_missing],
            [p for p in extra if p not in matched_extra],
        )

    @staticmethod
    def detect_fuzzy_renames(
        missing: List[str],
        extra: List[str],
        score_threshold: float = 0.7,
        path_separator: str = "|",
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        """Pair items that were renamed, by fuzzy leaf-name similarity.

        Each missing leaf takes its best-scoring extra leaf
        (:meth:`~pythontk.FuzzyMatcher.find_all_matches`); a path is claimed
        once, first come first served.  Identical leaves are not renames (the
        reparented pass owns those).

        Parameters:
            missing: Reference paths absent from the current hierarchy.
            extra: Current paths absent from the reference.
            score_threshold: Minimum similarity for a pairing.
            path_separator: Character separating path components.

        Returns:
            ``(pairs, remaining_missing, remaining_extra)``; each pair is
            ``{"target_name", "current_name", "score"}`` (target = the
            reference path).
        """
        from pythontk.str_utils.fuzzy_matcher import FuzzyMatcher

        pairs: List[Dict[str, Any]] = []
        if not (missing and extra):
            return pairs, list(missing), list(extra)

        def leaf(path: str) -> str:
            return path.rsplit(path_separator, 1)[-1]

        raw_matches = FuzzyMatcher.find_all_matches(
            [leaf(p) for p in missing],
            [leaf(p) for p in extra],
            score_threshold=score_threshold,
        )
        matched_missing: Set[str] = set()
        matched_extra: Set[str] = set()
        for query_leaf, (best_leaf, score) in raw_matches.items():
            if query_leaf == best_leaf:
                continue
            ref_path = next((p for p in missing if leaf(p) == query_leaf), None)
            cur_path = next((p for p in extra if leaf(p) == best_leaf), None)
            if (
                ref_path
                and cur_path
                and ref_path not in matched_missing
                and cur_path not in matched_extra
            ):
                pairs.append(
                    {"target_name": ref_path, "current_name": cur_path, "score": score}
                )
                matched_missing.add(ref_path)
                matched_extra.add(cur_path)

        return (
            pairs,
            [p for p in missing if p not in matched_missing],
            [p for p in extra if p not in matched_extra],
        )

    @staticmethod
    def detect_suffix_flattening(
        missing: List[str],
        extra: List[str],
        path_separator: str = "|",
    ) -> Tuple[List[Dict[str, Any]], List[str], List[str]]:
        """Pair names an exporter flattened by prepending the parent's name.

        ``BOOSTER_OFF_6_SWITCH`` -> ``OVERHEAD_CONSOLE_BOOSTERS_BOOSTER_OFF_6_SWITCH``
        (FBX name flattening): the pair shares its parent path, and the
        shorter leaf is a ``_``-delimited suffix of the longer.

        Parameters:
            missing: Reference paths absent from the current hierarchy.
            extra: Current paths absent from the reference.
            path_separator: Character separating path components.

        Returns:
            ``(pairs, remaining_missing, remaining_extra)``; each pair is
            ``{"target_name", "current_name", "score": 1.0}``.
        """
        pairs: List[Dict[str, Any]] = []
        if not (missing and extra):
            return pairs, list(missing), list(extra)

        def group_by_parent(paths):
            result: Dict[str, List[Tuple[str, str]]] = {}
            for p in paths:
                parent, _, leaf = p.rpartition(path_separator)
                result.setdefault(parent, []).append((leaf, p))
            return result

        extra_by_parent = group_by_parent(extra)
        matched_missing: Set[str] = set()
        matched_extra: Set[str] = set()
        for parent, m_items in group_by_parent(missing).items():
            e_items = extra_by_parent.get(parent)
            if not e_items:
                continue
            for m_leaf, m_path in m_items:
                if m_path in matched_missing:
                    continue
                for e_leaf, e_path in e_items:
                    if e_path in matched_extra or m_leaf == e_leaf:
                        continue
                    longer, shorter = (
                        (m_leaf, e_leaf)
                        if len(m_leaf) > len(e_leaf)
                        else (e_leaf, m_leaf)
                    )
                    if (
                        longer.endswith(shorter)
                        and longer[len(longer) - len(shorter) - 1] == "_"
                    ):
                        pairs.append(
                            {
                                "target_name": m_path,
                                "current_name": e_path,
                                "score": 1.0,
                            }
                        )
                        matched_missing.add(m_path)
                        matched_extra.add(e_path)
                        break

        return (
            pairs,
            [p for p in missing if p not in matched_missing],
            [p for p in extra if p not in matched_extra],
        )

    @classmethod
    def pair_differences(
        cls,
        missing: List[str],
        extra: List[str],
        fuzzy: bool = True,
        compatible: Optional[Callable[[str, str], bool]] = None,
        path_separator: str = "|",
    ) -> Dict[str, Any]:
        """Sort the paths two hierarchies do not share into what became of each.

        Moves pair first (:meth:`detect_reparented`), then renames
        (:meth:`detect_fuzzy_renames`), then names an exporter flattened
        (:meth:`detect_suffix_flattening`), each on what the pass before left.

        Parameters:
            missing: Reference paths absent from the current hierarchy.
            extra: Current paths absent from the reference.
            fuzzy: Pair renames by name similarity.
            compatible: A host's veto for a move (:meth:`detect_reparented`).
            path_separator: Character separating path components.

        Returns:
            ``missing`` and ``extra`` (the paths left unpaired), ``reparented``
            and ``fuzzy_matches`` (the pairs; a flattened name is a match), and
            the count of each: ``total_missing``, ``total_extra``,
            ``total_reparented``, ``total_fuzzy``.
        """
        reparented, missing, extra = cls.detect_reparented(
            missing, extra, compatible, path_separator
        )
        matches: List[Dict[str, Any]] = []
        if fuzzy:
            matches, missing, extra = cls.detect_fuzzy_renames(
                missing, extra, path_separator=path_separator
            )
        flattened, missing, extra = cls.detect_suffix_flattening(
            missing, extra, path_separator
        )
        matches = matches + flattened
        return {
            "missing": missing,
            "extra": extra,
            "reparented": reparented,
            "fuzzy_matches": matches,
            "total_missing": len(missing),
            "total_extra": len(extra),
            "total_reparented": len(reparented),
            "total_fuzzy": len(matches),
        }

    @staticmethod
    def categorize_differences(
        differences: List[HierarchyDifference], path_separator: str = "|"
    ) -> Dict[str, Dict[str, List[HierarchyDifference]]]:
        """
        Categorize differences by type and hierarchy level.

        Args:
            differences: List of differences to categorize
            path_separator: Character separating path components

        Returns:
            Nested dictionary organizing differences by type and level
        """
        categorized = {"by_type": {}, "by_level": {}, "by_root": {}}

        for diff in differences:
            categorized["by_type"].setdefault(diff.type.value, []).append(diff)

            level = HierarchyPath.depth(diff.path, path_separator)
            categorized["by_level"].setdefault(level, []).append(diff)

            root = (
                HierarchyPath.root(diff.path, path_separator)
                if diff.path
                else "unknown"
            )
            categorized["by_root"].setdefault(root, []).append(diff)

        return categorized

    @staticmethod
    def generate_diff_report(
        differences: List[HierarchyDifference],
        include_details: bool = True,
        max_items_per_category: Optional[int] = 10,
    ) -> str:
        """
        Generate a human-readable report of differences.

        Args:
            differences: List of differences to report
            include_details: Whether to include detailed information
            max_items_per_category: Maximum items to show per category;
                ``None`` lists every item (the full report a file carries)

        Returns:
            Formatted difference report string
        """
        if not differences:
            return "No differences found between hierarchies."

        categorized = HierarchyAnalyzer.categorize_differences(differences)

        report_lines = [
            "=" * 60,
            "HIERARCHY DIFFERENCE ANALYSIS REPORT",
            "=" * 60,
            f"Total differences found: {len(differences)}",
            "",
        ]

        # Summary by type
        report_lines.append("SUMMARY BY TYPE:")
        for diff_type, type_diffs in categorized["by_type"].items():
            report_lines.append(f"  {diff_type.upper()}: {len(type_diffs)} items")
        report_lines.append("")

        # Detailed breakdown
        if include_details:
            for diff_type, type_diffs in categorized["by_type"].items():
                report_lines.append(f"{diff_type.upper()} ITEMS:")

                for diff in type_diffs[:max_items_per_category]:
                    report_lines.append(f"  • {diff.path}")
                    for key, value in diff.details.items():
                        report_lines.append(f"    {key}: {value}")

                if (
                    max_items_per_category is not None
                    and len(type_diffs) > max_items_per_category
                ):
                    remaining = len(type_diffs) - max_items_per_category
                    report_lines.append(f"  ... and {remaining} more items")

                report_lines.append("")

        # Level distribution
        report_lines.append("DISTRIBUTION BY HIERARCHY LEVEL:")
        for level in sorted(categorized["by_level"]):
            report_lines.append(
                f"  Level {level}: {len(categorized['by_level'][level])} items"
            )

        report_lines.append("=" * 60)

        return "\n".join(report_lines)

    @staticmethod
    def export_differences_to_dict(
        differences: List[HierarchyDifference],
    ) -> Dict[str, Any]:
        """
        Export differences to a dictionary format for serialization.

        Args:
            differences: List of differences to export

        Returns:
            Dictionary representation of differences
        """
        return {
            "total_count": len(differences),
            "differences": [
                {"type": diff.type.value, "path": diff.path, "details": diff.details}
                for diff in differences
            ],
            "summary": {
                diff_type.value: len([d for d in differences if d.type == diff_type])
                for diff_type in DifferenceType
            },
        }

    @staticmethod
    def filter_differences(
        differences: List[HierarchyDifference],
        types: Optional[List[DifferenceType]] = None,
        path_patterns: Optional[List[str]] = None,
        exclude_patterns: Optional[List[str]] = None,
    ) -> List[HierarchyDifference]:
        """
        Filter differences based on type and path patterns.

        Args:
            differences: List of differences to filter
            types: List of difference types to include
            path_patterns: List of path patterns to include (supports wildcards)
            exclude_patterns: List of path patterns to exclude

        Returns:
            Filtered list of differences
        """
        filtered = differences

        if types:
            filtered = [d for d in filtered if d.type in types]

        if path_patterns:
            filtered = [
                d
                for d in filtered
                if any(fnmatch.fnmatch(d.path, pattern) for pattern in path_patterns)
            ]

        if exclude_patterns:
            filtered = [
                d
                for d in filtered
                if not any(
                    fnmatch.fnmatch(d.path, pattern) for pattern in exclude_patterns
                )
            ]

        return filtered


# --------------------------------------------------------------------------------------------

if __name__ == "__main__":
    ...

# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------
