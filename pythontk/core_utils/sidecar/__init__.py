# !/usr/bin/python
# coding=utf-8
"""Sidecar -- a document of one's own, riding a payload whose format has no form for it.

A generic vehicle: it knows no caller. A caller describes its document once,
as data, and passes that description to every call:

* :mod:`.sidecar_spec` -- ``SidecarSpec``: the template, a document's key,
  versions, sections and where it lies beside its payload.
* :mod:`.sidecar_section` -- ``SidecarSection``: one declared section, its
  word, owner, version and vocabulary.
* :mod:`.sidecar` -- ``Sidecar``: the document; read (inside the payload, else
  beside it), built, written, folded and refused by its template.

The classes are registered at the pythontk root; another package imports
``from pythontk import Sidecar, SidecarSpec, SidecarSection``,
never these module paths.
"""
