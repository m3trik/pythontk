# !/usr/bin/python
# coding=utf-8
"""OpenUSD files: the dependency-free floor, and what composes over it.

* :mod:`._usd` -- ``UsdFile`` (format sniffing, USDZ inspection),
  ``UsdzPackager`` (spec-compliant ``.usdz`` writing) and ``UsdMeshWriter``
  (one textured mesh as a ``.usda`` text layer, the OBJ converters): no
  ``pxr``, so they run on any interpreter.

The root registers every name here (``ptk.UsdFile``); this package path
resolves the same objects, loading no module until one is first used
(``lazy_exports``, CODE_STANDARD section 4).
"""

from pythontk.core_utils.module_resolver import lazy_exports

lazy_exports(
    globals(),
    {"_usd": ["USD_EXTENSIONS", "UsdFile", "UsdzPackager", "UsdMeshWriter"]},
)
