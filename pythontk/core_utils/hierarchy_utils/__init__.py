# coding=utf-8
"""Hierarchies compared by delimited path, with no DCC: index, match, diff, report.

- ``HierarchyPath``: the path-string primitives (namespace cleaning, split and join,
  leaf, parent, tail), ``|`` for the path and ``:`` for namespaces by default, any
  delimiter by parameter.
- ``HierarchyIndexer``: tree indices built and queried.
- ``HierarchyMatching``: exact, tail-path and fuzzy match strategies.
- ``HierarchyAnalyzer``: two hierarchies diffed into typed difference records, moves
  included, and the pairing passes both hosts' Hierarchy Sync chain over the missing and
  extra paths (``pair_differences``).
- ``HierarchyDiff``: those records as a JSON-serializable report (``from_differences``).
- ``HierarchySyncSessionBase``: one Hierarchy Sync, from the reference it holds to the
  repair, over a host adapter (``HierarchySyncHost``).
"""
