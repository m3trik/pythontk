# !/usr/bin/python
# coding=utf-8
"""Tries tools over awkward scenes.

For whoever builds a tool: no product code imports it.

- :class:`Trial` runs a tool over awkward scenes and says what broke, and in which of them.
- :class:`TrialHost` is what a host application gives it; :class:`PureTrialHost` is the one of
  plain dicts. The library of an application has its own, and a ``Trial`` that uses it.
- :class:`TrialChecks` is what every such host judges alike: shape, UVs, motion.

The guards a test run itself stands behind are ``ptk.TestSandbox``.
"""

from pythontk.core_utils.module_resolver import lazy_exports

lazy_exports(
    globals(),
    {
        "trial": ["Trial"],
        "trial_report": ["TrialReport"],
        "trial_host": ["TrialHost", "PureTrialHost"],
        "trial_checks": ["TrialChecks"],
    },
)
