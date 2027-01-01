# !/usr/bin/python
# coding=utf-8
"""Rig intent: a rig planned onto a target, each loss reported, the result measured against the source.

A rig converter written as ``source node type -> target construct`` is N x M and
never converges. This engine carries what a rigger MEANT instead: a target
receives a value computed by an operator from some sources. Five fixed record
shapes, one row for each operator, and a planner that decides — from data —
what a given target can actually build.

- :mod:`~pythontk.core_utils.engines.rig_graph.rig_model` is the document
  (:class:`RigGraph`, :class:`RigNode`, :class:`RigRecord`)
  and its validation, including the restricted expression grammar.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_ops` is what each op a record
  names means, reads, drives and says (:class:`RigOp`), stated once for both apps.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_expr` is a record's ``expr``
  as a value (:class:`RigExpr`): read from a host's driver, carried through
  units, and folded to the simplest form it computes.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_curve` is a driven key's curve:
  how far it reaches, and one held in a range.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_matrix` is a ``matrix``
  record's expression as data and back (:class:`RigMatrix`).
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_program` is the ``program``
  form (:class:`RigProgram`): logic with statements a record carries, its check,
  each value's type, and the reference run every builder is measured against.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_capability` is what ONE
  target can build (:class:`RigCapability`): the ops it has a builder for, and
  what of them it does not build.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_op_watch` tells whether a builder
  asks for all an op says (:class:`RigOpWatch`), by its host's own tests.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_plan` resolves the two into
  a pure :class:`PlanResult` — what to build and what to bake.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_report` is what happened to a
  record (:class:`ReportEntry`), said by the same code that causes it: the planner,
  the check, each builder.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_verify` measures what was
  built against the source's own samples (:class:`RigVerify`) and takes back
  what diverged, so "transferred" means the same thing in both directions.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_landing` measures how each
  node LANDED against how its source holds it (:class:`RigLanding`), so a
  builder turns a node an importer re-pointed back onto its source's axes
  before it builds, never building on a guess.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_transfer` is the ONE
  orchestration both bridges run (:class:`RigTransfer`): plan-and-build, verify,
  hand the survivors their channels, report.
- :mod:`~pythontk.core_utils.engines.rig_graph.rig_machinery` is the rule for
  what a BAKED rig leaves behind (:class:`RigMachinery`) — apparatus that drives
  nothing on the far side, named by a producer and dropped by a consumer.

Nothing here reaches a scene. Extraction lives in the source DCC's package and
building in the target's; both speak plain dicts, so the same planner serves
every direction and can run a PRE-FLIGHT with no DCC open at all.
"""

# Lazy-loaded via parent package - no explicit imports needed
