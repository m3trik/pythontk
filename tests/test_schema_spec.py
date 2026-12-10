# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.SchemaSpec — dataclass-defined template schemas."""

import json
import unittest
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec, SchemaError


@dataclass
class Inner(SchemaSpec):
    alias: list = SchemaSpec.spec_field(
        help="Header aliases.", example=["A"], default_factory=list
    )


def _validate_resolver(value: Any) -> List[str]:
    if not isinstance(value, dict):
        return ["expected a mapping"]
    if value.get("method") not in ("x", "y"):
        return [f"method {value.get('method')!r} is not one of ['x', 'y']"]
    return []


@dataclass
class Demo(SchemaSpec):
    title: str = SchemaSpec.spec_field(
        help="The title.", required=True, example="hello"
    )
    count: int = SchemaSpec.spec_field(help="A number.", default=3)
    mode: str = SchemaSpec.spec_field(help="A choice.", choices=["a", "b"], default="a")
    inner: Inner = SchemaSpec.spec_field(
        help="Nested block.", nested=Inner, default_factory=Inner
    )
    resolver: Dict = SchemaSpec.spec_field(
        help="Polymorphic block.", validate=_validate_resolver, default=None
    )


class SchemaSpecValidateTest(unittest.TestCase):
    def test_valid_minimal(self):
        res = Demo.validate({"title": "x"})
        self.assertTrue(res.ok)
        self.assertEqual(res.warnings, [])

    def test_missing_required_is_error(self):
        res = Demo.validate({})
        self.assertFalse(res.ok)
        self.assertTrue(any("title" in e for e in res.errors))

    def test_unknown_key_is_warning_not_error(self):
        res = Demo.validate({"title": "x", "bogus": 1})
        self.assertTrue(res.ok)  # tolerated
        self.assertTrue(any("bogus" in w for w in res.warnings))

    def test_underscore_key_reserved_no_warning(self):
        res = Demo.validate({"title": "x", "_note": "hi"})
        self.assertTrue(res.ok)
        self.assertEqual(res.warnings, [])

    def test_bad_choice_is_error(self):
        res = Demo.validate({"title": "x", "mode": "z"})
        self.assertFalse(res.ok)
        self.assertTrue(any("mode" in e for e in res.errors))

    def test_custom_validator_runs_with_field_prefix(self):
        res = Demo.validate({"title": "x", "resolver": {"method": "q"}})
        self.assertFalse(res.ok)
        self.assertTrue(any(e.startswith("resolver:") for e in res.errors))

    def test_nested_errors_are_path_prefixed(self):
        res = Demo.validate({"title": "x", "inner": "notadict"})
        self.assertFalse(res.ok)
        self.assertTrue(any(e.startswith("inner:") for e in res.errors))

    def test_nested_warning_is_path_prefixed(self):
        res = Demo.validate({"title": "x", "inner": {"bogus": 1}})
        self.assertTrue(res.ok)
        self.assertTrue(any(w.startswith("inner.") for w in res.warnings))

    def test_not_a_mapping_is_error(self):
        res = Demo.validate(["not", "a", "dict"])
        self.assertFalse(res.ok)

    def test_raise_if_errors(self):
        with self.assertRaises(SchemaError):
            Demo.validate({}).raise_if_errors()
        Demo.validate({"title": "x"}).raise_if_errors()  # no raise


class SchemaSpecGenerateTest(unittest.TestCase):
    def test_skeleton_uses_examples_and_omits_unset_optionals(self):
        sk = Demo.skeleton()
        self.assertEqual(sk["title"], "hello")
        self.assertEqual(sk["count"], 3)
        self.assertEqual(sk["inner"], {"alias": ["A"]})  # nested skeleton
        self.assertNotIn("resolver", sk)  # unset optional omitted

    def test_skeleton_is_valid_against_its_own_schema(self):
        self.assertTrue(Demo.validate(Demo.skeleton()).ok)

    def test_describe_lists_fields(self):
        names = [d.name for d in Demo.describe()]
        self.assertEqual(names, ["title", "count", "mode", "inner", "resolver"])

    def test_markdown_contains_keys_and_nested_table(self):
        md = Demo.to_markdown(title="Demo Format")
        self.assertIn("Demo Format", md)
        self.assertIn("`title`", md)
        self.assertIn("One of: a, b.", md)  # choices surfaced
        self.assertIn("Inner", md)  # nested schema rendered


class RaiseOrWarnTest(unittest.TestCase):
    def test_raises_on_errors(self):
        with self.assertRaises(SchemaError):
            Demo.validate({}).raise_or_warn(prefix="demo: ")

    def test_warnings_tolerated_by_default(self):
        Demo.validate({"title": "x", "bogus": 1}).raise_or_warn()  # no raise

    def test_strict_raises_on_warnings(self):
        with self.assertRaises(SchemaError):
            Demo.validate({"title": "x", "bogus": 1}).raise_or_warn(strict=True)


class SchemaSpecRoundTripTest(unittest.TestCase):
    def test_from_dict_recurses_nested(self):
        obj = Demo.from_dict({"title": "x", "inner": {"alias": ["Q"]}})
        self.assertIsInstance(obj.inner, Inner)
        self.assertEqual(obj.inner.alias, ["Q"])

    def test_to_dict_omits_none_and_serialises_nested(self):
        obj = Demo.from_dict({"title": "x", "inner": {"alias": ["Q"]}})
        d = obj.to_dict()
        self.assertEqual(d["inner"], {"alias": ["Q"]})
        self.assertNotIn("resolver", d)  # None omitted

    def test_round_trip_dict_to_obj_to_dict(self):
        src = {"title": "x", "count": 9, "mode": "b", "inner": {"alias": ["Q"]}}
        out = Demo.from_dict(src).to_dict()
        for k, v in src.items():
            self.assertEqual(out[k], v)


class SchemaSpecRegressionTest(unittest.TestCase):
    """Regressions from the 2026-06-27 review: skeleton self-validity for *any*
    subclass, and no mutable aliasing across skeleton()/to_dict()/from_dict()."""

    def test_skeleton_self_valid_with_required_field_lacking_example(self):
        @dataclass
        class R(SchemaSpec):
            name: str = SchemaSpec.spec_field(
                help="Required, no example.", required=True
            )

        sk = R.skeleton()
        self.assertIn("name", sk)  # a required key must never be dropped
        self.assertTrue(R.validate(sk).ok)

    def test_skeleton_self_valid_with_choices_and_mismatched_example(self):
        @dataclass
        class C(SchemaSpec):
            mode: str = SchemaSpec.spec_field(
                help="Choice with a bad example.", choices=["p", "q"], example="zzz"
            )

        sk = C.skeleton()
        self.assertIn(sk["mode"], ["p", "q"])  # falls back to a valid choice
        self.assertTrue(C.validate(sk).ok)

    def test_skeleton_does_not_alias_mutable_example(self):
        @dataclass
        class M(SchemaSpec):
            tags: list = SchemaSpec.spec_field(example=["A", "B"], default_factory=list)

        sk1, sk2 = M.skeleton(), M.skeleton()
        self.assertIsNot(sk1["tags"], sk2["tags"])
        sk1["tags"].append("X")
        self.assertEqual(sk2["tags"], ["A", "B"])  # the other skeleton is intact
        self.assertEqual(M.skeleton()["tags"], ["A", "B"])  # class metadata intact

    def test_to_dict_output_is_independent_of_instance(self):
        @dataclass
        class MD(SchemaSpec):
            tags: list = SchemaSpec.spec_field(default_factory=list)

        obj = MD.from_dict({"tags": ["x"]})
        d = obj.to_dict()
        d["tags"].append("Z")
        self.assertEqual(obj.tags, ["x"])

    def test_from_dict_does_not_alias_source_dict(self):
        @dataclass
        class MD(SchemaSpec):
            tags: list = SchemaSpec.spec_field(default_factory=list)

        src = {"tags": ["x"]}
        MD.from_dict(src).tags.append("Z")
        self.assertEqual(src["tags"], ["x"])

    def test_markdown_skips_autogenerated_dataclass_docstring(self):
        @dataclass
        class NoDoc(SchemaSpec):
            a: str = SchemaSpec.spec_field(help="A field.", example="x")

        # @dataclass synthesises __doc__ = "NoDoc(a: str = None)" — that
        # constructor signature must not leak into the generated reference.
        self.assertNotIn("NoDoc(", NoDoc.to_markdown())

    def test_markdown_follows_a_spec_its_annotation_names(self):
        @dataclass
        class Leaf(SchemaSpec):
            """A leaf."""

            v: int = SchemaSpec.spec_field(help="A value.")

        @dataclass
        class Holder(SchemaSpec):
            """Holds leaves by annotation alone, as the JSON Schema does."""

            maybe: Optional[Leaf] = SchemaSpec.spec_field(help="A leaf, or null.")
            by_name: Dict[str, Leaf] = SchemaSpec.spec_field(
                help="Leaves by name.", default_factory=dict
            )

        # The JSON Schema defines the leaf for both fields; the Markdown
        # reference followed `nested=` alone and gave it no table.
        md = Holder.to_markdown()
        self.assertEqual(md.count("### Leaf"), 1, md)
        self.assertEqual(md.count("see *Leaf* below"), 2, md)

    def test_markdown_headings_stop_at_the_sixth_level(self):
        @dataclass
        class Deep(SchemaSpec):
            """Nested past what Markdown can head."""

            v: int = SchemaSpec.spec_field(help="A value.")

        self.assertTrue(Deep.to_markdown(_level=7).startswith("###### Deep"))

    def test_markdown_states_the_whole_first_paragraph(self):
        @dataclass
        class Wrapped(SchemaSpec):
            """A summary sentence long enough that it wraps onto
            a second line of the docstring.

            The body, which is not the summary."""

            a: str = SchemaSpec.spec_field(help="A field.")

        # The JSON Schema states the whole first paragraph; the Markdown
        # reference stated its first line alone, cutting the sentence.
        md = Wrapped.to_markdown()
        self.assertIn("wraps onto a second line of the docstring.", md)
        self.assertNotIn("The body", md)
        self.assertEqual(
            Wrapped.json_schema()["description"],
            "A summary sentence long enough that it wraps onto a second line "
            "of the docstring.",
        )


@dataclass
class Occupant(SchemaSpec):
    """One rack occupant."""

    label: str = SchemaSpec.spec_field(
        help="Front label.", required=True, example="DMM"
    )
    height_u: int = SchemaSpec.spec_field(help="Height in U.", default=1)


@dataclass
class Bay(SchemaSpec):
    """A rack bay holding an ordered list of occupants."""

    ru: int = SchemaSpec.spec_field(help="Rack units.", default=42)
    occupants: list = SchemaSpec.spec_field(
        help="Installed gear, bottom-up.",
        nested=[Occupant],
        default_factory=list,
    )


class SchemaSpecNestedListTest(unittest.TestCase):
    """List-of-nested support: ``nested=[Spec]`` for a key whose value is a
    list of sub-records (e.g. a rack bay's occupants)."""

    def test_from_dict_builds_list_of_instances(self):
        bay = Bay.from_dict(
            {
                "ru": 24,
                "occupants": [{"label": "Scope", "height_u": 8}, {"label": "DMM"}],
            }
        )
        self.assertEqual(len(bay.occupants), 2)
        self.assertTrue(all(isinstance(o, Occupant) for o in bay.occupants))
        self.assertEqual(bay.occupants[0].label, "Scope")
        self.assertEqual(bay.occupants[0].height_u, 8)

    def test_to_dict_serialises_list_of_instances(self):
        bay = Bay.from_dict({"occupants": [{"label": "Scope"}, {"label": "DMM"}]})
        d = bay.to_dict()
        self.assertEqual(
            d["occupants"],
            [{"label": "Scope", "height_u": 1}, {"label": "DMM", "height_u": 1}],
        )

    def test_round_trip(self):
        src = {"ru": 24, "occupants": [{"label": "Scope", "height_u": 8}]}
        out = Bay.from_dict(src).to_dict()
        self.assertEqual(out["occupants"], [{"label": "Scope", "height_u": 8}])

    def test_validate_recurses_each_element_with_indexed_path(self):
        res = Bay.validate({"occupants": [{"label": "ok"}, {"height_u": 2}]})
        self.assertFalse(res.ok)
        # the second element is missing its required 'label'
        self.assertTrue(
            any(e.startswith("occupants[1].") and "label" in e for e in res.errors)
        )

    def test_validate_rejects_non_list(self):
        res = Bay.validate({"occupants": {"label": "x"}})
        self.assertFalse(res.ok)
        self.assertTrue(any("expected a list" in e for e in res.errors))

    def test_validate_accepts_empty_list(self):
        self.assertTrue(Bay.validate({"occupants": []}).ok)

    def test_skeleton_emits_single_element_example_list(self):
        sk = Bay.skeleton()
        self.assertIsInstance(sk["occupants"], list)
        self.assertEqual(len(sk["occupants"]), 1)
        self.assertEqual(sk["occupants"][0]["label"], "DMM")

    def test_skeleton_is_valid_against_its_own_schema(self):
        self.assertTrue(Bay.validate(Bay.skeleton()).ok)

    def test_markdown_marks_list_and_renders_element_schema(self):
        md = Bay.to_markdown()
        self.assertIn("(list)", md)
        self.assertIn("Occupant", md)

    def test_malformed_nested_metadata_raises(self):
        @dataclass
        class Bad(SchemaSpec):
            items: list = SchemaSpec.spec_field(
                nested=[Occupant, Bay], default_factory=list
            )

        with self.assertRaises(SchemaError):
            Bad.validate({"items": []})


# -- payload shapes: typed fields and the JSON Schema -------------------------


@dataclass
class Leg(SchemaSpec):
    """One leg."""

    TYPED = True

    side: str = SchemaSpec.spec_field(
        help="Which side.", required=True, choices=("left", "right")
    )
    length: Optional[float] = SchemaSpec.spec_field(
        help="Metres, or null.", required=True
    )
    tip: Tuple[float, float, float] = SchemaSpec.spec_field(required=True)
    tags: Dict[str, int] = SchemaSpec.spec_field(default_factory=dict)
    mode: Literal["walk", "run"] = SchemaSpec.spec_field(default="walk")


@dataclass
class Body(SchemaSpec):
    """A body.

    Its legs, by their own schema.
    """

    TYPED = True

    count: int = SchemaSpec.spec_field(help="How many.", required=True)
    legs: List[Leg] = SchemaSpec.spec_field(
        help="The legs.", required=True, nested=[Leg], default_factory=list
    )
    lead: Optional[Leg] = SchemaSpec.spec_field(help="The leading leg.")


class TypedValidateTest(unittest.TestCase):
    """A TYPED schema holds every present value to its annotation."""

    VALID = {"count": 2, "legs": [{"side": "left", "length": 0.5, "tip": [0, 1, 2]}]}

    def test_a_valid_payload_passes(self):
        self.assertEqual(Body.validate(self.VALID).errors, [])

    def test_a_null_meets_its_optional(self):
        doc = {"count": 1, "legs": [{"side": "left", "length": None, "tip": [0, 0, 0]}]}
        self.assertEqual(Body.validate(doc).errors, [])

    def test_a_bool_is_never_a_number(self):
        res = Body.validate({"count": True, "legs": []})
        self.assertEqual(res.errors, ["count: expected integer, got boolean"])

    def test_an_int_is_a_float(self):
        doc = {"count": 1, "legs": [{"side": "right", "length": 3, "tip": [1, 2, 3]}]}
        self.assertTrue(Body.validate(doc).ok)

    def test_a_whole_number_is_an_integer(self):
        """JSON Schema's own rule: a number whose fractional part is zero is
        an integer (``2.0``), as a reader in another language reads it;
        ``2.0`` was refused here while that reader read it. One with a fraction, an infinity or a NaN is not, and a
        boolean never is. Added: 2026-12-04"""
        self.assertEqual(Body.validate(dict(self.VALID, count=2.0)).errors, [])
        for count in (2.5, float("inf"), float("nan")):
            with self.subTest(count=count):
                self.assertEqual(
                    Body.validate(dict(self.VALID, count=count)).errors,
                    ["count: expected integer, got number"],
                )

    def test_whole_numbers_reads_a_declared_integer_as_one(self):
        """``whole_numbers``: each whole number a field declares an integer
        held as one, in place -- what a reader indexing by it reads -- and
        everything else as it is: a float field's, a fraction, a key the
        spec does not declare, a value that is no mapping. Added: 2026-12-04"""
        leg = {"side": "left", "length": 3.0, "tip": [0.0, 1, 2], "tags": {"a": 1.0, "b": 1.5}}
        doc = {"count": 2.0, "legs": [leg], "lead": dict(leg, tags={"c": 4.0}), "extra": 4.0}
        self.assertIs(Body.whole_numbers(doc), doc)
        self.assertEqual(
            [type(v) for v in (doc["count"], leg["tags"]["a"], doc["lead"]["tags"]["c"])],
            [int, int, int],
        )
        self.assertEqual(leg["tags"]["b"], 1.5)
        self.assertEqual(
            [type(v) for v in (leg["length"], leg["tip"][0], doc["extra"])],
            [float, float, float],
        )
        self.assertEqual(Body.whole_numbers([1.0]), [1.0])
        self.assertEqual(Body.whole_numbers({"count": True}), {"count": True})

    def test_errors_are_located_through_nesting(self):
        doc = {
            "count": 1,
            "legs": [
                {
                    "side": "left",
                    "length": "far",
                    "tip": [0, "y", 2],
                    "tags": {"a": 1.5},
                }
            ],
        }
        self.assertEqual(
            Body.validate(doc).errors,
            [
                "legs[0].length: expected number, got string",
                "legs[0].tip[1]: expected number, got string",
                "legs[0].tags.a: expected integer, got number",
            ],
        )

    def test_a_fixed_tuple_counts_its_items(self):
        doc = {"count": 1, "legs": [{"side": "left", "length": 1, "tip": [0, 1]}]}
        self.assertIn("legs[0].tip: expected 3 items, got 2", Body.validate(doc).errors)

    def test_a_literal_admits_its_values_only(self):
        doc = dict(self.VALID, legs=[dict(self.VALID["legs"][0], mode="fly")])
        self.assertIn(
            "legs[0].mode: 'fly' is not one of ['walk', 'run']",
            Body.validate(doc).errors,
        )

    def test_an_annotated_schema_validates_without_nested_metadata(self):
        res = Body.validate(
            dict(self.VALID, lead={"side": "up", "length": 1, "tip": [0, 0, 0]})
        )
        self.assertEqual(
            res.errors, ["lead.side: 'up' is not one of ['left', 'right']"]
        )

    def test_unknown_keys_stay_warnings(self):
        res = Body.validate(dict(self.VALID, extra=1))
        self.assertTrue(res.ok)
        self.assertEqual(res.warnings, ["unknown key 'extra' (ignored)"])

    def test_an_untyped_schema_checks_no_types(self):
        self.assertTrue(Demo.validate({"title": 5, "count": "three"}).ok)


class PruneTest(unittest.TestCase):
    """``prune`` -- a payload with only what its schema declares, the shape a
    reader is promised (``RecordSpec.make`` ships every record so).
    Added: 2026-10-20"""

    LEG = {"side": "left", "length": 0.5, "tip": [0, 1, 2]}

    def test_each_key_the_schema_does_not_name_is_left_out_and_said(self):
        """Through a list of schemas and an optional one; an annotation key
        goes with the rest. What is left validates without a warning."""
        doc = {
            "count": 1,
            "extra": 1,
            "_note": "an annotation",
            "legs": [dict(self.LEG, colour="red")],
            "lead": dict(self.LEG, spare=True),
        }
        dropped = []
        pruned = Body.prune(doc, dropped)
        self.assertEqual(pruned, {"count": 1, "legs": [self.LEG], "lead": self.LEG})
        self.assertEqual(dropped, ["extra", "_note", "legs[0].colour", "lead.spare"])
        res = Body.validate(pruned)
        self.assertEqual((res.errors, res.warnings), ([], []))

    def test_a_mapping_of_schemas_prunes_each_value(self):
        @dataclass
        class Stable(SchemaSpec):
            """Bodies by name."""

            TYPED = True

            bodies: Dict[str, Body] = SchemaSpec.spec_field(
                required=True, default_factory=dict
            )

        dropped = []
        doc = {"bodies": {"a": {"count": 0, "legs": [], "x": 1}}}
        self.assertEqual(
            Stable.prune(doc, dropped), {"bodies": {"a": {"count": 0, "legs": []}}}
        )
        self.assertEqual(dropped, ["bodies.a.x"])

    def test_what_is_not_a_mapping_comes_back_as_it_is(self):
        """For ``validate`` to report: a pruner never repairs."""
        self.assertEqual(Body.prune([1, 2]), [1, 2])
        doc = {"count": 1, "legs": ["not a leg", None], "lead": 5}
        self.assertEqual(Body.prune(doc), doc)

    def test_the_payload_is_never_modified(self):
        doc = {"count": 1, "legs": [dict(self.LEG, x=1)], "y": 2}
        before = json.loads(json.dumps(doc))
        Body.prune(doc)
        self.assertEqual(doc, before)


class JsonSchemaTest(unittest.TestCase):
    """``json_schema`` -- the declaration as the document other languages read."""

    def test_annotation_schema_reads_a_plain_annotation_by_the_same_rules(self):
        from typing import List, Optional

        self.assertEqual(
            SchemaSpec.annotation_schema(Optional[int]),
            {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        )
        self.assertEqual(SchemaSpec.annotation_schema(object), {})
        # JSON carries a path as its text.
        from pathlib import Path

        self.assertEqual(SchemaSpec.annotation_schema(Path), {"type": "string"})
        legs = SchemaSpec.annotation_schema(List[Leg])
        self.assertEqual(legs["items"], {"$ref": "#/$defs/Leg"})
        self.assertEqual(legs["$defs"]["Leg"], Body.json_schema()["$defs"]["Leg"])
        # The spec's class claim stays inside the generator: the result is JSON.
        json.dumps(legs)

    def test_the_document_names_its_dialect_title_and_first_paragraph(self):
        doc = Body.json_schema()
        self.assertEqual(doc["$schema"], SchemaSpec.JSON_SCHEMA_DIALECT)
        self.assertEqual(doc["title"], "Body")
        self.assertEqual(doc["description"], "A body.")
        self.assertEqual(doc["required"], ["count", "legs"])

    def test_field_types_come_from_the_annotations(self):
        leg = Body.json_schema()["$defs"]["Leg"]["properties"]
        self.assertEqual(
            leg["length"],
            {
                "anyOf": [{"type": "number"}, {"type": "null"}],
                "description": "Metres, or null.",
            },
        )
        self.assertEqual(
            leg["tip"],
            {
                "type": "array",
                "prefixItems": [{"type": "number"}] * 3,
                "minItems": 3,
                "maxItems": 3,
            },
        )
        self.assertEqual(
            leg["tags"], {"type": "object", "additionalProperties": {"type": "integer"}}
        )
        self.assertEqual(leg["mode"], {"type": "string", "enum": ["walk", "run"]})
        self.assertEqual(
            leg["side"],
            {"type": "string", "enum": ["left", "right"], "description": "Which side."},
        )

    def test_nested_schemas_are_defined_once_and_referenced(self):
        doc = Body.json_schema()
        self.assertEqual(sorted(doc["$defs"]), ["Leg"])
        self.assertEqual(doc["properties"]["legs"]["items"], {"$ref": "#/$defs/Leg"})
        self.assertEqual(
            doc["properties"]["lead"]["anyOf"],
            [{"$ref": "#/$defs/Leg"}, {"type": "null"}],
        )

    def test_the_document_is_json(self):
        json.dumps(Body.json_schema())
        json.dumps(Demo.json_schema())  # a template schema too

    def test_a_typed_annotation_contradicting_nested_is_refused(self):
        @dataclass
        class Liar(SchemaSpec):
            """Says two things."""

            TYPED = True
            legs: List[Inner] = SchemaSpec.spec_field(
                nested=[Leg], default_factory=list
            )

        with self.assertRaises(SchemaError):
            Liar.json_schema()

    def test_two_schemas_of_one_name_are_refused(self):
        def make():
            @dataclass
            class Leg(SchemaSpec):
                """A different leg."""

                name: str = SchemaSpec.spec_field(required=True)

            return Leg

        other = make()

        @dataclass
        class Both(SchemaSpec):
            """Two legs of one name."""

            a: Leg = SchemaSpec.spec_field(nested=Leg)
            b: Any = SchemaSpec.spec_field(nested=other)

        with self.assertRaises(SchemaError):
            Both.json_schema()


@dataclass
class Plane(SchemaSpec):
    """A plane."""

    TYPED = True
    name: str = SchemaSpec.spec_field(help="Its node.", required=True)
    silhouette: Optional[str] = SchemaSpec.spec_field(
        help="The silhouette map.", readers=("glb",)
    )


@dataclass
class Ground(SchemaSpec):
    """Planes on the ground."""

    TYPED = True
    planes: List[Plane] = SchemaSpec.spec_field(
        help="Every plane.", nested=[Plane], default_factory=list
    )


class ExtensionFieldTest(unittest.TestCase):
    """A field only some readers use names them (``readers``): the schema says
    so, and a reader's view of the schema leaves out the extensions of others.
    Added: 2026-11-04"""

    def test_an_extension_names_its_readers_in_the_schema(self):
        prop = Plane.json_schema()["properties"]["silhouette"]
        self.assertEqual(prop["x-readers"], ["glb"])
        self.assertNotIn("x-readers", Plane.json_schema()["properties"]["name"])

    def test_a_readers_view_leaves_out_the_extensions_of_others(self):
        self.assertNotIn("silhouette", Plane.json_schema(reader="engine")["properties"])
        self.assertIn("silhouette", Plane.json_schema(reader="glb")["properties"])
        self.assertIn("name", Plane.json_schema(reader="engine")["properties"])

    def test_a_nested_extension_is_left_out_too(self):
        nested = Ground.json_schema(reader="engine")["$defs"]["Plane"]["properties"]
        self.assertEqual(sorted(nested), ["name"])

    def test_an_extension_cannot_be_required(self):
        with self.assertRaises(SchemaError):
            SchemaSpec.spec_field(required=True, readers=("glb",))

    def test_the_markdown_names_an_extensions_readers(self):
        self.assertIn("Read only by glb.", Plane.to_markdown())

    def test_a_definition_only_an_extension_uses_leaves_a_readers_view(self):
        @dataclass
        class Atlas(SchemaSpec):
            """An atlas rect."""

            TYPED = True
            x: Optional[float] = SchemaSpec.spec_field(help="Left.")

        @dataclass
        class Packed(SchemaSpec):
            """A packed plane."""

            TYPED = True
            name: str = SchemaSpec.spec_field(help="Its node.", required=True)
            atlas: Optional[Atlas] = SchemaSpec.spec_field(
                help="Its rect.", readers=("glb",)
            )

        self.assertNotIn("$defs", Packed.json_schema(reader="engine"))
        self.assertEqual(sorted(Packed.json_schema(reader="glb")["$defs"]), ["Atlas"])

    def test_a_bare_reader_name_is_one_reader(self):
        @dataclass
        class Bare(SchemaSpec):
            """A field read by one reader, named bare."""

            TYPED = True
            mark: Optional[str] = SchemaSpec.spec_field(help="A mark.", readers="glb")

        self.assertEqual(Bare.json_schema()["properties"]["mark"]["x-readers"], ["glb"])


@dataclass
class Keyed(SchemaSpec):
    """A shape whose JSON keys are no Python names (an open standard's own)."""

    TYPED = True
    kind: str = SchemaSpec.spec_field(help="Its kind.", required=True)
    shadow_enable: Optional[bool] = SchemaSpec.spec_field(
        help="Casts shadows.", key="shadow:enable"
    )
    cone_angle: Optional[float] = SchemaSpec.spec_field(
        help="The half angle.", key="shaping:cone:angle", example=30.0
    )
    sample_count: Optional[int] = SchemaSpec.spec_field(
        help="Samples.", key="sample:count"
    )


class DeclaredKeyTest(unittest.TestCase):
    """A field declares the JSON key it is read and written by (``key``) where
    that key is no Python name: every derived form speaks the key alone.
    Added: 2026-12-04"""

    def test_the_json_schema_names_the_declared_key(self):
        properties = Keyed.json_schema()["properties"]
        self.assertIn("shadow:enable", properties)
        self.assertNotIn("shadow_enable", properties)
        self.assertEqual(properties["shaping:cone:angle"]["anyOf"][0], {"type": "number"})

    def test_validate_reads_the_declared_key(self):
        res = Keyed.validate({"kind": "a", "shadow:enable": "yes"})
        self.assertIn("shadow:enable: expected boolean, got string", res.errors)
        res = Keyed.validate({"kind": "a", "shadow_enable": True})
        self.assertTrue(res.ok)
        self.assertIn("unknown key 'shadow_enable' (ignored)", res.warnings)

    def test_a_round_trip_goes_through_the_declared_key(self):
        data = {"kind": "a", "shadow:enable": False, "shaping:cone:angle": 30.0}
        obj = Keyed.from_dict(data)
        self.assertIs(obj.shadow_enable, False)
        self.assertEqual(obj.cone_angle, 30.0)
        self.assertEqual(obj.to_dict(), data)

    def test_the_skeleton_and_the_reference_use_the_declared_key(self):
        self.assertEqual(Keyed.skeleton()["shaping:cone:angle"], 30.0)
        self.assertTrue(Keyed.validate(Keyed.skeleton()).ok)
        self.assertIn("shadow:enable", [d.name for d in Keyed.describe()])
        self.assertIn("| `shadow:enable` |", Keyed.to_markdown())

    def test_prune_and_whole_numbers_read_the_declared_key(self):
        pruned = Keyed.prune({"kind": "a", "sample:count": 2, "sample_count": 3})
        self.assertEqual(pruned, {"kind": "a", "sample:count": 2})
        whole = Keyed.whole_numbers({"kind": "a", "sample:count": 3.0})
        self.assertIsInstance(whole["sample:count"], int)

    def test_two_fields_on_one_key_are_refused(self):
        @dataclass
        class Clash(SchemaSpec):
            """Two fields, one key."""

            a: Optional[int] = SchemaSpec.spec_field(key="b")
            b: Optional[int] = SchemaSpec.spec_field()

        with self.assertRaises(SchemaError):
            Clash.validate({})


@dataclass
class Ranged(SchemaSpec):
    """A shape whose numbers fall in a range (an open standard's own)."""

    TYPED = True
    level: Optional[float] = SchemaSpec.spec_field(
        help="A level.", bounds={"minimum": 0, "exclusiveMaximum": 1}
    )
    angle: Optional[float] = SchemaSpec.spec_field(
        help="An angle.", key="cone:angle", bounds={"exclusiveMinimum": 0, "maximum": 180}
    )


class BoundsTest(unittest.TestCase):
    """A number's range is declared once, in JSON Schema's own keywords
    (``bounds``): ``validate`` holds a value to it and the JSON Schema carries
    it, so a reader in another language holds the same range. Added: 2026-12-05"""

    def test_a_value_inside_its_range_or_at_an_inclusive_end_fits(self):
        for data in ({"level": 0}, {"level": 0.999}, {"cone:angle": 180}, {"cone:angle": 1e-9}, {}):
            with self.subTest(data=data):
                self.assertEqual(Ranged.validate(data).errors, [])

    def test_a_value_outside_its_range_is_an_error_naming_the_end(self):
        for data, said in (
            ({"level": -0.5}, "minimum 0"),
            ({"level": 1.0}, "below 1"),
            ({"cone:angle": 0.0}, "above 0"),
            ({"cone:angle": 180.5}, "maximum 180"),
        ):
            with self.subTest(data=data):
                errors = Ranged.validate(data).errors
                self.assertEqual(len(errors), 1, errors)
                self.assertIn(said, errors[0])
                self.assertTrue(errors[0].startswith(next(iter(data))), errors)

    def test_a_number_that_is_not_finite_is_in_no_range(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                errors = Ranged.validate({"level": value}).errors
                self.assertEqual(len(errors), 1, errors)
                self.assertIn("finite", errors[0])

    def test_a_value_that_is_no_number_is_the_type_checks_alone(self):
        errors = Ranged.validate({"level": "high"}).errors
        self.assertEqual(errors, ["level: expected number, got string"])
        self.assertEqual(Ranged.validate({"level": None}).errors, [])

    def test_the_json_schema_carries_the_range(self):
        properties = Ranged.json_schema()["properties"]
        self.assertEqual((properties["level"]["minimum"], properties["level"]["exclusiveMaximum"]), (0, 1))
        self.assertEqual((properties["cone:angle"]["exclusiveMinimum"], properties["cone:angle"]["maximum"]), (0, 180))
        json.dumps(Ranged.json_schema())

    def test_a_keyword_that_is_no_range_is_refused_where_it_is_declared(self):
        with self.assertRaises(SchemaError):
            SchemaSpec.spec_field(help="x", bounds={"min": 0})


if __name__ == "__main__":
    unittest.main()
