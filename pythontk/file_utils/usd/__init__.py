# !/usr/bin/python
# coding=utf-8
"""OpenUSD files: the dependency-free floor, and what composes over it.

The root registers every public name here (``ptk.UsdFile``), so this package
declares none of its own and importing it loads nothing:

    _usd -- ``UsdFile`` (format sniffing, USDZ inspection), ``UsdzPackager``
            (spec-compliant ``.usdz`` writing) and ``UsdMeshWriter`` (one
            textured mesh as a ``.usda`` text layer, the OBJ converters): no
            ``pxr``, so they run on any interpreter
    layers -- ``UsdLayers``: work on written layers that needs ``pxr`` (LOD
              variant sets, skinning methods, needless time samples, records
              on a prim, files read from elsewhere), over the interpreter's
              own USD: a host's, or the optional ``pythontk[usd]`` extra
    asset -- ``UsdAsset``: a CAD import's record written as one layered USD
             asset (interface, payload, look, geometry), over ``layers``
    materials -- ``UsdMaterials``: glTF materials (the ``materials`` record) as
                 ``UsdPreviewSurface`` networks, and read back
    joints -- ``UsdJoints``: what hangs on a joint (a rigid prop's joints as the
              hierarchy they are, a part beside the skeleton it rides, a
              skeleton that only carries blend shapes)
    objects -- ``UsdObjects``: an object and its data as the one object they are
               (one prim in the file, or one for a host's import)
    lights -- ``UsdLightPass``: each light of an exported layer made the light
              its statement states (``LightStatement``), in the stage's units;
              ``light_readers.json`` is the evidence for its convention
    delivery -- ``UsdDelivery``: a delivery as one ``.usdz`` package (the
                scene's records on ``data_export`` in a root layer over the
                host's layer, every file either names inside), and its
                records read back
"""
