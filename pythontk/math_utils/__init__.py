# !/usr/bin/python
# coding=utf-8
"""Vectors, quaternions, key curves, easing, noise, morphs and their weights, safe expressions.

All classes are lazy-loaded via pythontk root package.
Import from pythontk directly: from pythontk import MathUtils

``MathUtils`` (``_math_utils.py``) is the facade: every public signature and
docstring. The two algorithm families with real bodies live in internal bases:
``_clustering`` (optimal assignment, k-means) and ``_curve_fit`` (Hermite
fitting and sample reduction). ``TriangleTree`` is the fast search for the
surface nearest each of many points. ``MotionCheck`` says whether objects still
move as they did, and ``KeyCurve.gap_from`` how far two curves play apart.
"""

# Lazy-loaded via parent package - no explicit imports needed


# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------
