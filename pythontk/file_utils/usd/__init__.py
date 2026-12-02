# !/usr/bin/python
# coding=utf-8
"""OpenUSD files: the dependency-free floor, and what composes over it.

The root registers every public name here (``ptk.UsdFile``), so this package
declares none of its own and importing it loads nothing:

    _usd -- ``UsdFile`` (format sniffing, USDZ inspection), ``UsdzPackager``
            (spec-compliant ``.usdz`` writing) and ``UsdMeshWriter`` (one
            textured mesh as a ``.usda`` text layer, the OBJ converters): no
            ``pxr``, so they run on any interpreter
"""
