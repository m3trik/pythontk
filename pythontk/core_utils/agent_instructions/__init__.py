# !/usr/bin/python
# coding=utf-8
"""Agent instructions -- a codebase's rules for coding agents, kept as a checked tree.

* :mod:`._agent_instructions` -- ``AgentInstructions``: the layout (``AGENTS.md``
  rules, a ``CLAUDE.md`` stub beside each, shared packs vendored under a drift
  check and how each loads), its check and sync, what a session loads, the
  rules written twice, what holds each rule, and one section of the standard
  the rules cite.
* ``starter/`` -- the packs a codebase with none of its own starts from
  (``AgentInstructions.init``): rules that cite no standard and name no
  product. Generated, never edited here: each is the pack of the same name the
  workspace that publishes this package keeps, by a rule declared and checked
  there.

The root registers ``AgentInstructions`` (``from pythontk import AgentInstructions``);
this package path, the module's before it was a package, resolves the same class,
loading no module until it is first used (``lazy_exports``, CODE_STANDARD section 4).
"""

from pythontk.core_utils.module_resolver import lazy_exports

lazy_exports(globals(), {"_agent_instructions": "AgentInstructions"})
