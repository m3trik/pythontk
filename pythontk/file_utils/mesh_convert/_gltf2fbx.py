# !/usr/bin/python
# coding=utf-8
"""glTF -> FBX with no DCC in the loop: :meth:`MeshConvert.gltf_to_fbx`.

What the glTF says is :class:`~._gltf_scene.GltfScene`'s to read; this writes it.

For an application that reads FBX and no glTF: the FBX, and its images on disk
named for the map type they feed (``<material>_ORM.png``: a reader classifies by
file name). Maya takes a glTF through :mod:`._gltf2ma`, which holds what an FBX
cannot.

With ``records``, the FBX is the delivery the glTF is, as a Scene Exporter's
own: each record the glTF holds on a root ``data_export`` carrier, its materials
stated as the ``materials`` record beside them, every file a record names
embedded, its note at the head, and finished by the passes every FBX deliverable
takes (:meth:`MeshConvert.finish_fbx_deliverable`). Objects and takes keep the
glTF's own names, which its records name them by.

Carried: triangle / strip / fan primitives, welded back into shared control
points (glTF splits a vertex wherever an attribute differs; the source mesh did
not); the node hierarchy and mesh instancing; each node's custom properties (its
``extras``' texts, numbers and switches, but the records a module's carrier
holds); normals, every UV set and vertex color; core metallic-roughness materials and their textures (PNG / JPEG copied,
KTX2 decoded through KTX-Software's ``ktx``); skins (Skin / Cluster deformers and
a bind pose); morph targets (BlendShape deformers); cameras; each animation as a
take, the first the current one -- translation, rotation, scale, a morph target's
weight, and what ``KHR_node_visibility`` shows and hides as ``Visibility``; and
LOD groups (``MSFT_lod``: the levels back in the node tree as ``<base>_LOD<n>``
under a ``<base>`` LodGroup at the file's switch heights, :meth:`GlbLods.expand`:
the names engines read and the attribute DCCs read). Each ``KHR_lights_punctual``
light is an FBX light by :attr:`MeshConvert.FBX_LIGHT_CONVENTION` (from the one
rule, ``MeshConvert.fbx_light_values``): one a delivery's GLB holds on a turned
``<node>_light`` child (``_Lights.place``) is its node's own, as the FBX the
GLB was converted from held it; any other is its node's, turned from glTF's -Z
to FBX's -Y by a ``PostRotation`` as a camera is, or a ``<node>_light`` child's
where that turn would turn what the node holds. A camera a delivery's GLB
holds on a turned ``<node>_camera`` child (``_Fbx2Gltf.held_camera``) is its
node's own in the same way, unturned. Not carried, and reported by
name: a texture's tiling, a light's range, an animated property of a material or
a light, and point / line primitives. A file that requires a geometry-compression extension
(Draco, meshopt) is refused: decoding those needs a DCC.

glTF places a skinned mesh's vertices by its joints alone, ignoring the mesh
node's own transform, so that mesh lands at the FBX root at identity. Its
children still inherit the transform: a skinned node with children gets a
``<name>_pivot`` Null in its place in the hierarchy, carrying the node's
transform -- and its animation -- with the children linked under it.

glTF and FBX share a coordinate system (right-handed, Y up). Lengths are written
in centimeters with ``UnitScaleFactor`` 1, so a Maya scene in its default unit
takes the file 1:1 and the importer converts for any other -- no root node
carries a compensating scale.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional

from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils.mesh_convert._fbx_writer import (
    FbxDocument,
    FbxNode,
    FbxWriter,
)
from pythontk.file_utils.mesh_convert._gltf_scene import (
    GltfDocument,
    GltfMaterial,
    GltfMesh,
    GltfPlace,
    GltfScene,
    _Gltf,
)
from pythontk.file_utils.mesh_convert._lights import _Lights
from pythontk.math_utils.quaternion import Quaternion

logger = logging.getLogger(__name__)

#: Centimeters a glTF's meter is, what the file's lengths are in.
_UNIT = 100.0


class _GltfToFbx(FbxDocument):
    """One conversion: the FBX records of what a glTF says."""

    def __init__(
        self,
        doc: GltfDocument,
        *,
        texture_dir: str,
        include_animation: bool,
        fps: Optional[float],
        carry_records: bool = False,
    ):
        super().__init__(fps)
        self.scene = GltfScene(
            doc, texture_dir=texture_dir, include_animation=include_animation, fps=fps, delivery=carry_records
        )
        self.texture_dir, self.carry_records = texture_dir, carry_records

    @property
    def report(self) -> Dict[str, Any]:
        return self.scene.report

    # ------------------------------------------------------------ the run
    def build(self) -> None:
        scene = self.scene.read()
        self.shapes: Dict[Any, List[int]] = {}  # each mesh's blend shape channels, in target order
        self.geometry_ids = {key: self._geometry(key, mesh) for key, mesh in scene.geometries.items()}
        self.textures: Dict[str, int] = {}
        self.material_ids = {made.index: self._material(made) for made in scene.materials}
        self._models()
        if scene.held:
            self._carrier()
        self._skins()
        self._animation()

    # ------------------------------------------------------------ geometry
    def _geometry(self, key: Any, mesh: GltfMesh) -> int:
        """The ``Geometry`` of *mesh*, and its ``BlendShape`` deformer."""
        polys = mesh.corners[:]
        for at in range(2, len(polys), 3):  # a face's last corner is written as -(it + 1)
            polys[at] = -polys[at] - 1
        geo_id = self.new_id()
        geo = self.add_object(
            FbxNode(
                "Geometry",
                FbxWriter.i64(geo_id),
                f"{mesh.label}\x00\x01Geometry",
                "Mesh",
            ),
            "Geometry",
        )
        geo.add("GeometryVersion", 124)
        geo.add("Vertices", FbxWriter.array("d", mesh.points))
        geo.add("PolygonVertexIndex", FbxWriter.array("i", polys))
        layer = geo.add("LayerElementNormal", 0)
        layer.add("Version", 101)
        layer.add("Name", "")
        layer.add("MappingInformationType", "ByPolygonVertex")
        layer.add("ReferenceInformationType", "Direct")
        layer.add("Normals", FbxWriter.array("d", mesh.normals))
        for k, (values, index) in enumerate(mesh.uvs):
            layer = geo.add("LayerElementUV", k)
            layer.add("Version", 101)
            layer.add("Name", _Gltf.uv_set(k))
            layer.add("MappingInformationType", "ByPolygonVertex")
            layer.add("ReferenceInformationType", "IndexToDirect")
            layer.add("UV", FbxWriter.array("d", values))
            layer.add("UVIndex", FbxWriter.array("i", index))
        for k, (values, index) in enumerate(mesh.colors):
            layer = geo.add("LayerElementColor", k)
            layer.add("Version", 101)
            layer.add("Name", f"colorSet{k + 1}")
            layer.add("MappingInformationType", "ByPolygonVertex")
            layer.add("ReferenceInformationType", "IndexToDirect")
            layer.add("Colors", FbxWriter.array("d", values))
            layer.add("ColorIndex", FbxWriter.array("i", index))
        if mesh.slots:
            layer = geo.add("LayerElementMaterial", 0)
            layer.add("Version", 101)
            layer.add("Name", "")
            uniform = len(mesh.slots) == 1
            layer.add("MappingInformationType", "AllSame" if uniform else "ByPolygon")
            layer.add("ReferenceInformationType", "IndexToDirect")
            layer.add("Materials", FbxWriter.array("i", [0] if uniform else mesh.faces))
        layer = geo.add("Layer", 0)
        layer.add("Version", 100)
        kinds = ["LayerElementNormal"]
        kinds += ["LayerElementUV"] if mesh.uvs else []
        kinds += ["LayerElementColor"] if mesh.colors else []
        kinds += ["LayerElementMaterial"] if mesh.slots else []
        for kind in kinds:
            element = layer.add("LayerElement")
            element.add("Type", kind)
            element.add("TypedIndex", 0)
        for k in range(1, max(len(mesh.uvs), len(mesh.colors))):
            layer = geo.add("Layer", k)
            layer.add("Version", 100)
            for kind, count in (("LayerElementUV", len(mesh.uvs)), ("LayerElementColor", len(mesh.colors))):
                if k < count:
                    element = layer.add("LayerElement")
                    element.add("Type", kind)
                    element.add("TypedIndex", k)
        if mesh.targets:
            self.shapes[key] = self._shapes(geo_id, mesh)
        return geo_id

    def _shapes(self, geo_id: int, mesh: GltfMesh) -> List[int]:
        """*mesh*'s targets as the geometry's ``BlendShape`` deformer, a channel each;
        the channels' ids, in target order."""
        blend_id = self.new_id()
        blend = self.add_object(
            FbxNode("Deformer", FbxWriter.i64(blend_id), f"{mesh.label}\x00\x01Deformer", "BlendShape"),
            "Deformer",
        )
        blend.add("Version", 100)
        self.link(blend_id, geo_id)
        channels: List[int] = []
        for name, weight, moved in mesh.targets:
            percent = 100.0 * weight
            channel_id, shape_id = self.new_id(), self.new_id()
            channel = self.add_object(
                FbxNode(
                    "Deformer", FbxWriter.i64(channel_id), f"{name}\x00\x01SubDeformer", "BlendShapeChannel"
                ),
                "Deformer",
            )
            channel.add("Version", 100)
            channel.add("DeformPercent", percent)
            channel.add("FullWeights", FbxWriter.array("d", [100.0]))
            channel.add("Properties70").p("DeformPercent", "Number", "", "A", percent)
            shape = self.add_object(
                FbxNode("Geometry", FbxWriter.i64(shape_id), f"{name}\x00\x01Geometry", "Shape"), "Geometry"
            )
            points = sorted(moved)
            shape.add("Version", 100)
            shape.add("Indexes", FbxWriter.array("i", points))
            shape.add("Vertices", FbxWriter.array("d", [v * _UNIT for p in points for v in moved[p][0]]))
            shape.add("Normals", FbxWriter.array("d", [v for p in points for v in moved[p][1]]))
            self.link(shape_id, channel_id)
            self.link(channel_id, blend_id)
            channels.append(channel_id)
        return channels

    # ------------------------------------------------------------ materials
    def _material(self, made: GltfMaterial) -> int:
        """*made* as a lambert, what every reader of an FBX takes of one: its color, its
        glow, how far it lets light through, and the images of the first two and its normals."""
        mat_id = self.new_id()
        record = self.add_object(
            FbxNode(
                "Material", FbxWriter.i64(mat_id), f"{made.name}\x00\x01Material", ""
            ),
            "Material",
        )
        record.add("Version", 102)
        record.add("ShadingModel", "lambert")
        record.add("MultiLayer", 0)
        props = record.add("Properties70")
        props.p("DiffuseColor", "Color", "", "A", *[float(v) for v in made.base[:3]])
        props.p("DiffuseFactor", "Number", "", "A", 1.0)
        if any(made.emissive):
            props.p(
                "EmissiveColor", "Color", "", "A", *[float(v) for v in made.emissive]
            )
            props.p("EmissiveFactor", "Number", "", "A", 1.0)
        if made.opacity < 1.0:
            props.p("TransparentColor", "Color", "", "A", 1.0, 1.0, 1.0)
            props.p("TransparencyFactor", "Number", "", "A", 1.0 - made.opacity)
        into = {"base": "DiffuseColor", "normal": "NormalMap", "emissive": "EmissiveColor"}
        for slot, path in made.textures:
            if slot in into:
                if path not in self.textures:
                    self.textures[path] = self._texture(path)
                self.link(self.textures[path], mat_id, into[slot])
        return mat_id

    def _texture(self, path: str) -> int:
        """A Texture + Video pair for the file at *path*, its bytes inside in a
        delivery; returns the texture id."""
        stem = os.path.splitext(os.path.basename(path))[0]
        content = None
        if self.carry_records:
            with open(path, "rb") as fh:
                content = fh.read()
            path = os.path.basename(path)
        tex_id, video_id = self.new_id(), self.new_id()
        texture = self.add_object(
            FbxNode("Texture", FbxWriter.i64(tex_id), f"{stem}\x00\x01Texture", ""),
            "Texture",
        )
        texture.add("Type", "TextureVideoClip")
        texture.add("Version", 202)
        texture.add("TextureName", f"{stem}\x00\x01Texture")
        texture.add("Properties70").p("UseMaterial", "bool", "", "", 1)
        texture.add("Media", f"{stem}\x00\x01Video")
        texture.add("FileName", path)
        texture.add("RelativeFilename", path)
        texture.add("ModelUVTranslation", 0.0, 0.0)
        texture.add("ModelUVScaling", 1.0, 1.0)
        texture.add("Texture_Alpha_Source", "None")
        texture.add("Cropping", 0, 0, 0, 0)
        video = self.add_object(
            FbxNode("Video", FbxWriter.i64(video_id), f"{stem}\x00\x01Video", "Clip"),
            "Video",
        )
        video.add("Type", "Clip")
        video.add("Properties70").p("Path", "KString", "XRefUrl", "", path)
        video.add("UseMipMap", 0)
        video.add("Filename", path)
        video.add("RelativeFilename", path)
        if content is not None:
            video.add("Content", FbxWriter.raw(content))
        self.link(video_id, tex_id)
        return tex_id

    # ------------------------------------------------------------ models
    def _model(self, place: GltfPlace, parent_id: int) -> int:
        """*place* as a ``Model`` linked under *parent_id* (0: the root), with the node
        attribute any but a Mesh carries, and what a person gave it as user
        properties, as a DCC writes a custom attribute. Returns the model's id."""
        model_id = self.new_id()
        model = self.add_object(
            FbxNode("Model", FbxWriter.i64(model_id), f"{place.name}\x00\x01Model", place.kind),
            "Model",
        )
        model.add("Version", 232)
        props = model.add("Properties70")
        props.p("RotationActive", "bool", "", "", 1)
        props.p("InheritType", "enum", "", "", 1)
        props.p("DefaultAttributeIndex", "int", "Integer", "", 0)
        props.p("Lcl Translation", "Lcl Translation", "", "A", *[float(v) for v in place.place[0]])
        props.p("Lcl Rotation", "Lcl Rotation", "", "A", *[float(v) for v in place.place[1]])
        props.p("Lcl Scaling", "Lcl Scaling", "", "A", *[float(v) for v in place.place[2]])
        if place.kind == "Camera" and place.turned:
            # An FBX camera looks down its own +X, a glTF one down -Z; the turn
            # between them is the camera's, so its rotation stays the node's.
            props.p("PostRotation", "Vector3D", "Vector", "", 0.0, -90.0, 0.0)
        elif place.kind == "Light" and place.turned:
            # An FBX light shines along its own -Y, a glTF one along -Z: the
            # turn a GLB's light child takes from the one to the other.
            post = Quaternion.matrix_euler("xyz", Quaternion.to_matrix(_Lights.TURN))
            props.p("PostRotation", "Vector3D", "Vector", "", *(round(v, 9) + 0.0 for v in post))
        if not place.visible:
            props.p("Visibility", "Visibility", "", "A", 0.0)
        for key, value in (place.user or {}).items():
            if key == RecordIds.KEY and not self.scene.held:
                continue  # no record is in the file to point by it
            row = {bool: ("bool", ""), int: ("int", "Integer"), float: ("double", "Number"), list: ("Vector3D", "Vector")}.get(
                type(value), ("KString", "")
            )
            props.p(key, *row, "U", *(value if isinstance(value, list) else [int(value) if isinstance(value, bool) else value]))
        model.add("MultiLayer", 0)
        model.add("MultiTake", 0)
        model.add("Shading", True)
        model.add("Culling", "CullingOff")
        self.link(model_id, parent_id)
        if place.kind == "Mesh":
            return model_id
        attr_id = self.new_id()
        # A light's is named for its model, as a host's writer names it for its
        # shape: the FBX converter takes two of one name and type for one light.
        label = self._light_label(place.name) if place.kind == "Light" else ""
        attr = self.add_object(
            FbxNode(
                "NodeAttribute", FbxWriter.i64(attr_id), f"{label}\x00\x01NodeAttribute", place.kind
            ),
            "NodeAttribute",
        )
        if place.kind == "LimbNode":
            attr.add("Properties70").p("Size", "double", "Number", "", 33.333333)
            attr.add("TypeFlags", "Skeleton")
        elif place.kind == "LodGroup":
            # Its heights as percent thresholds, a DCC's own writer's spelling
            # (measured 2026-11-10).
            from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

            lod = attr.add("Properties70")
            for row in FbxMedia.lod_group_rows(place.heights):
                lod.p(*row)
        elif place.kind == "Camera":
            self._camera(attr, place.camera or {})
        elif place.kind == "Light":
            self._light(attr, place.light)
        else:
            attr.add("TypeFlags", "Null")
        self.link(attr_id, model_id)
        return model_id

    def _light_label(self, name: str) -> str:
        """*name*, or the first numbered one no light here has."""
        return _Gltf.unique(name, self.light_names)

    @staticmethod
    def _camera(attr: FbxNode, camera: dict) -> None:
        """The glTF *camera* as the ``Camera`` attribute *attr*."""
        lens = GltfScene.lens(camera)
        props = attr.add("Properties70")
        for key, value in (
            ("AspectWidth", 1000.0 * lens.aspect),
            ("AspectHeight", 1000.0),
            ("FilmWidth", lens.film[0]),
            ("FilmHeight", lens.film[1]),
            ("FilmAspectRatio", lens.aspect),
            ("NearPlane", lens.near),
            ("FarPlane", lens.far),
            ("OrthoZoom", lens.width / FbxWriter.ZOOM_WIDTH if lens.ortho else 1.0),
        ):
            props.p(key, "double", "Number", "", value)
        props.p("AspectRatioMode", "enum", "", "", 2)  # a fixed resolution's
        props.p("ApertureMode", "enum", "", "", 3)  # the angle is the focal length's
        props.p("GateFit", "enum", "", "", 2)  # the width's
        props.p("CameraProjectionType", "enum", "", "", 1 if lens.ortho else 0)
        props.p("FieldOfView", "FieldOfView", "", "A", lens.angle)
        props.p("FocalLength", "Number", "", "A", lens.focal)
        attr.add("TypeFlags", "Camera")
        attr.add("GeometryVersion", 124)

    @staticmethod
    def _light(attr: FbxNode, light: Dict[str, Any]) -> None:
        """The punctual *light* as the ``Light`` attribute *attr*, by
        :attr:`MeshConvert.FBX_LIGHT_CONVENTION` on this centimeter file, each
        row as the FBX SDK declares it (``FbxMedia.LIGHT_ROWS``)."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        props = attr.add("Properties70")
        for key, value in MeshConvert.fbx_light_values(light, 1.0 / _UNIT).items():
            values = value if isinstance(value, tuple) else (value,)
            # An enum and a switch are integers in the file, as the FBX SDK writes them.
            props.p(key, *FbxMedia.LIGHT_ROWS[key], *(int(v) if isinstance(v, int) else float(v) for v in values))
        attr.add("TypeFlags", "Light")
        attr.add("GeometryVersion", 124)

    def _carrier(self) -> None:
        """A root-level ``data_export`` carrier holding each record the delivery
        holds as it stands, its note (:meth:`MeshConvert.finish_fbx_deliverable`
        states it at the head) and its materials' record."""
        from pythontk.core_utils.engines.scene_export.scene_records import Scope

        texts = self._texts()
        still = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        self._model(GltfPlace(SceneStoreBase.name(Scope.DELIVERABLE), "Null", None, still, user=texts), 0)

    def _texts(self) -> Dict[str, str]:
        """Each record the delivery holds, as a carrier holds it."""
        return {key: r if isinstance(r, str) else json.dumps(r) for key, r in self.scene.held.items()}

    def _models(self) -> None:
        """Each place as a model, its mesh and the materials it wears linked to it."""
        self.model_ids: Dict[GltfPlace, int] = {}
        self.light_names: set = set()
        for place in self.scene.places:
            model_id = self._model(place, self.model_ids.get(place.parent, 0))
            self.model_ids[place] = model_id
            if place.mesh is not None:
                self.link(self.geometry_ids[place.mesh], model_id)
                for slot in self.scene.geometries[place.mesh].slots:
                    self.link(self.material_ids[slot], model_id)

    # ------------------------------------------------------------ skins
    def _skins(self) -> None:
        pose_nodes: Dict[int, List[float]] = {}
        still = [1.0 if i % 5 == 0 else 0.0 for i in range(16)]
        for key, mesh in self.scene.geometries.items():
            if mesh.skin is None:
                continue
            skin_id = self.new_id()
            deformer = self.add_object(
                FbxNode(
                    "Deformer",
                    FbxWriter.i64(skin_id),
                    f"{mesh.label}\x00\x01Deformer",
                    "Skin",
                ),
                "Deformer",
            )
            deformer.add("Version", 101)
            deformer.add("Link_DeformAcuracy", 50.0)
            self.link(skin_id, self.geometry_ids[key])
            for slot, joint, ibm in self.scene.binds(mesh.skin):
                link = _Gltf.inverse(ibm)
                pose_nodes[self.model_ids[joint]] = link
                weights = mesh.influences.get(slot)
                if not weights:
                    continue
                cluster_id = self.new_id()
                cluster = self.add_object(
                    FbxNode(
                        "Deformer",
                        FbxWriter.i64(cluster_id),
                        f"{joint.name}\x00\x01SubDeformer",
                        "Cluster",
                    ),
                    "Deformer",
                )
                cluster.add("Version", 100)
                cluster.add("UserData", "", "")
                cps = sorted(weights)
                cluster.add("Indexes", FbxWriter.array("i", cps))
                cluster.add("Weights", FbxWriter.array("d", [weights[c] for c in cps]))
                # Transform: the mesh in the joint's bind space (the mesh sits
                # at identity, so the inverse bind matrix itself). TransformLink:
                # the joint's bind-time world.
                cluster.add("Transform", FbxWriter.array("d", ibm))
                cluster.add("TransformLink", FbxWriter.array("d", link))
                self.link(cluster_id, skin_id)
                self.link(self.model_ids[joint], cluster_id)
            for place in self.scene.places:
                if place.mesh == key:
                    pose_nodes[self.model_ids[place]] = still
        if not pose_nodes:
            return
        pose_id = self.new_id()
        pose = self.add_object(
            FbxNode("Pose", FbxWriter.i64(pose_id), "BindPose\x00\x01Pose", "BindPose"),
            "Pose",
        )
        pose.add("Type", "BindPose")
        pose.add("Version", 100)
        pose.add("NbPoseNodes", len(pose_nodes))
        for model_id, matrix in pose_nodes.items():
            entry = pose.add("PoseNode")
            entry.add("Node", FbxWriter.i64(model_id))
            entry.add("Matrix", FbxWriter.array("d", matrix))

    # ------------------------------------------------------------ animation
    def _animation(self) -> None:
        """Each clip as a take."""
        scene = self.scene
        axes = ("d|X", "d|Y", "d|Z")
        properties = {
            "translation": ("Lcl Translation", "T"),
            "rotation": ("Lcl Rotation", "R"),
            "scale": ("Lcl Scaling", "S"),
        }
        keys = 0
        for clip in scene.clips:
            layer_id = self.take(clip.name, clip.start, clip.stop)
            for place, path, track in clip.places:
                keys += self.key_channels(layer_id, self.model_ids[place], *properties[path], axes, *scene.keys(path, track))
            for geometry, track in clip.weights.items():
                times, rows, constant = scene.weights(geometry, track)
                for k, channel_id in enumerate(self.shapes[geometry]):
                    column = [(100.0 * row[k],) for row in rows]
                    keys += self.key_channels(
                        layer_id, channel_id, "DeformPercent", "DeformPercent", ("d|DeformPercent",), times, column, constant
                    )
            for node, (times, flags, _held) in clip.shown.items():
                own = self.model_ids[scene.place_of[node]]
                for model_id in {own, self.model_ids.get(scene.moves(node), own)}:
                    keys += self.key_channels(
                        layer_id, model_id, "Visibility", "Visibility", ("d|Visibility",),
                        times, [(1.0 if v[0] else 0.0,) for v in flags], True,
                    )
            self.takes.append((clip.name, clip.start, clip.stop))
        if scene.clips:
            # A host takes one onto its timeline: the first, the file's current one.
            self.fps = scene.fps
            self.report["keys"] = keys

    # ------------------------------------------------------------ document
    def finish(self, dst: str) -> None:
        """The written FBX at *dst* as a delivery: its records pointing at its
        models by ids of this file, a clip for each take, its records' files and
        its materials' maps embedded, and the passes every FBX deliverable
        takes."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        FbxMedia.state_records(dst, self._texts())
        FbxMedia.hold_takes(dst, logger=logger)
        with TempArtifacts.scoped("gltf_to_fbx") as scratch:
            MeshConvert.finish_fbx_deliverable(
                dst,
                search_dirs=[self.texture_dir],  # a map no material slot of an FBX wires
                files=self.scene.write_record_files(scratch.dir_path()),
                logger=logger,
            )

    @classmethod
    def gltf_to_fbx(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        texture_dir: Optional[str] = None,
        include_animation: bool = True,
        fps: Optional[float] = None,
        overwrite: bool = False,
        report: Optional[Dict[str, Any]] = None,
        records: bool = False,
    ) -> str:
        src, dst, texture_dir = GltfDocument.paths(src, dst, ".fbx", texture_dir, overwrite)
        build = cls(
            GltfDocument(src),
            texture_dir=texture_dir,
            include_animation=include_animation,
            fps=fps,
            carry_records=records,
        )
        build.build()
        from pythontk import __version__

        FbxWriter.write(dst, build.records(f"pythontk {__version__} gltf_to_fbx"))
        if build.scene.held:
            build.finish(dst)
        logger.info(
            "gltf_to_fbx: %s -> %s (%d node(s), %d mesh(es), %d material(s), "
            "%d texture(s)%s).",
            os.path.basename(src),
            os.path.basename(dst),
            build.report.get("nodes", 0),
            build.report.get("meshes", 0),
            build.report.get("materials", 0),
            build.report.get("textures", 0),
            f", {build.report['keys']} key(s) at {build.report['fps']:g} fps"
            if build.report.get("keys")
            else "",
        )
        if report is not None:
            report.update(build.report)
        return dst
