# !/usr/bin/python
# coding=utf-8
"""The channels of a ``.ma`` that are muted (:class:`MaMutes`): their keys are there, and play nothing."""

from typing import Any, Dict, List

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.math_utils.key_curve import KeyCurve


class MaMutes:
    """Maya's *Mute Channel*: a ``mute`` node between a channel and what sets it, which holds
    the channel at a number while it is on.

    A muted channel stands still, so a reading lifts its node out before anything else is read
    (:meth:`lift`): the channel holds that number, and its keys are told apart.

    Example:
        >>> rows = MaMutes.lift(text, values)   # [{"node": ..., "plug": "translateX", "curve": ...}]
        >>> MaMutes.write(text, values, node, "translateX", curve)
        True
    """

    NODE = "mute"

    @classmethod
    def lift(cls, text: MaText, values: MaEval) -> List[Dict[str, Any]]:
        """Take each ``mute`` node out of *text*: a channel one mutes stands at the number it is
        held at, any other is set by what the node let through. Returns the keys that are muted,
        each the ``node`` and ``plug`` they are of and the ``curve`` node that holds them."""
        rows: List[Dict[str, Any]] = []
        for mute in [node for node in text.nodes.values() if node.type == cls.NODE]:
            fed, on, held = values.source(mute, "input"), bool(values.get(mute, "mute")), values.number(mute, "hold")
            curve = values.keyed(mute, "input")
            for uid, plug in list(mute.outs.get("output", ())):
                node = text.nodes[uid]
                text.unwire([(node, plug)])
                if not on and fed is not None:
                    text.wire(*fed, node, plug)
                    continue
                values.store(node, plug, held)
                if on and curve is not None:
                    rows.append({"node": node, "plug": plug, "curve": curve})
            text.drop(mute.id)
        values.forget()
        return rows

    @classmethod
    def write(cls, text: MaText, values: MaEval, node: MaNode, plug: str, curve: KeyCurve, axes: str = "") -> bool:
        """Mute *plug* of *node* where it stands, over the keys *curve* (in the file's units), as
        Maya's own command does; False, with nothing changed, where something sets it already or
        *curve* has no key. *axes*: what of a turn told of other axes is keyed (``MaEval.KEYED_AXES``)."""
        attr = MaText.leaf(plug)
        if values.source(node, plug) is not None or not curve.keys:
            return False
        parts = MaParts(text)
        keys = text.make(parts.curves_as(node, attr), f"{node.name}_{attr}")
        parts.key(keys, curve)
        if axes:
            text.give(keys, MaEval.KEYED_AXES, axes)
        held = float(values.number(node, plug))
        mute = text.make(cls.NODE, MaText.named_after(f"mute_{{}}_{attr}", node.name), None, 'setAttr ".ihi" 0')
        text.put(mute, "h", held)
        text.put(mute, "m", True)
        text.wire(keys, "o", mute, "i")
        text.wire(mute, "o", node, plug)
        return True


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass
