# !/usr/bin/python
# coding=utf-8
"""Channel packing, atlases, KTX2, picture comparison, exposure equalizing, near-duplicate
curation, background masks.

All classes are lazy-loaded via pythontk root package.
Import from pythontk directly: from pythontk import ImgUtils

``ImgUtils`` (``_img_utils.py``) is the facade: format table, IO and the public
signatures + docstrings. Its bodies are split by job into internal bases:
``_codecs`` (per-format encoders), ``_image_header`` (sizes / integrity without
decoding), ``_channels``, ``_filters``, ``_atlas``, ``_rasterize`` and
``_color_space``.

``ImageCheck`` (``image_check.py``) says whether two pictures are the same for a
purpose, where not, and by how much; what it may find, and the limits it is held
to, are ``image_report.py``'s.
"""

# Lazy-loaded via parent package - no explicit imports needed


# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------
