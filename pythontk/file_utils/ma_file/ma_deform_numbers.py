# !/usr/bin/python
# coding=utf-8
"""Each number of what deforms a mesh, as a channel a rig graph drives (:class:`MaDeformNumbers`)."""

import re
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_model import RigNode
from pythontk.file_utils.ma_file.ma_nonlinear import MaNonLinear
from pythontk.file_utils.ma_file.ma_shape_weights import MaShapeWeights
from pythontk.file_utils.ma_file.ma_text import MaNode


class MaDeformNumbers:
    """Which numbers a deformer of a mesh has, and what a rig graph calls each: one of the node
    that draws the mesh (``RigNode.STATED``), as a blend shape's weight is (``MaShapeWeights``).
    An angle is told in degrees, as the graph tells any.

    Example:
        >>> MaDeformNumbers.plug("pull", "envelope")
        'stated.deformers:pull:envelope'
        >>> MaDeformNumbers.word("stated.deformers:pull:envelope")
        'pull:envelope'
    """

    DEFORMERS = "deformers"
    ENVELOPE = "envelope"
    #: What every kind of deformer has, and is switched off by as it plays or stands
    #: (``MaDeforms.OFF``); and whether one is off, of what plays that, in the words of a graph's
    #: ``expr``, or works (``MaDeforms.works``).
    STATE, IDLE = "nodeState", "0.5 <= ({}) < 2.5"
    ON = f"not {IDLE}"
    #: The kinds that have an envelope and no more numbers of their own that play; a ``nonLinear`` has
    #: its settings too (:meth:`of`).
    EASED = ("skinCluster", "cluster", "ffd", "deltaMush", "wire")
    #: What a ``softMod`` has that plays: how far it reaches, beside its envelope.
    SOFT = ("falloffRadius", ENVELOPE)
    #: Every number one of them may have.
    SETTINGS = frozenset((*SOFT, *MaNonLinear.SETTINGS, STATE))
    #: What another app calls the step that is a skin's envelope: the skin has a name of its own.
    SKIN = "Skin Envelope"
    #: ``{how the name of a deformer that nobody named begins, as Maya numbers it: what the other app
    #: names one}``.
    UNNAMED = {"Lattice": "Lattice", "SimpleDeform": "SimpleDeform", "skinCluster": "Armature"}

    @classmethod
    def plug(cls, name: str, setting: str) -> str:
        """The channel the number *setting* of the deformer a mesh knows by *name* is."""
        return f"{RigNode.STATED}.{cls.DEFORMERS}:{name}:{setting}"

    @classmethod
    def word(cls, channel: str) -> str:
        """``<name>:<setting>`` of a *channel* (:meth:`plug`); empty for any other."""
        stem = f"{RigNode.STATED}.{cls.DEFORMERS}:"
        return channel[len(stem) :] if channel.startswith(stem) else ""

    @classmethod
    def said(cls, channel: str) -> str:
        """The same (:meth:`word`), or ``<weight>:nodeState`` where a *channel* is the node state of a
        blend shape: a graph knows that one by each weight it switches (``MaShapeWeights.plug``), as
        the other app switches each shape, whatever it holds of what they came from.

        Example:
            >>> [MaDeformNumbers.said(MaShapeWeights.plug("smile", *of)) for of in ((), ("nodeState",))]
            ['', 'smile:nodeState']
        """
        weight = MaShapeWeights.word(channel)
        return weight if weight.endswith(f":{cls.STATE}") else cls.word(channel)

    @classmethod
    def has(cls, node: MaNode, plug: str) -> bool:
        """Whether *plug* of *node* is a number of a deformer: of a blend shape, one that all of its
        weights go by, and its node state."""
        return node.type in (*cls.EASED, "nonLinear", "softMod") and plug in cls.SETTINGS or node.type == "blendShape" and plug in (cls.ENVELOPE, cls.STATE)

    @classmethod
    def called(cls, name: str) -> str:
        """What another app calls the deformer *name*."""
        return cls.UNNAMED.get(re.sub(r"\d*$", "", name), name)

    @classmethod
    def words(cls, names: Iterable[str]) -> List[str]:
        """What a graph calls each deformer of one mesh, of their *names* from the first on, by
        both apps alike.

        Example:
            >>> MaDeformNumbers.words(["rig:pull", "rig_pull", "Lattice2"])
            ['rig_pull', 'rig_pull_', 'Lattice']
        """
        return MaShapeWeights.words(map(cls.called, names))

    @classmethod
    def of(cls, values: Any, steps: Sequence[MaNode]) -> Dict[str, Tuple[MaNode, str]]:
        """``{a channel: (the deformer, its attribute)}`` of each number of *steps*, what deforms
        one mesh from the first on. A skin's envelope is a step of its own past it (:attr:`SKIN`)."""
        held = []
        for step in steps:
            bend = MaNonLinear.of(values, step, part=True) if step.type == "nonLinear" else None
            settings = (*bend.KINDS[bend.kind], cls.ENVELOPE) if bend is not None else cls.SOFT if step.type == "softMod" else (cls.ENVELOPE,) if step.type in cls.EASED else ()
            if step.type == "skinCluster":
                held += [(step.name, step, (cls.STATE,)), (cls.SKIN, step, settings)]
            elif settings:
                held.append((step.name, step, (*settings, cls.STATE)))
        words = cls.words(name for name, *_held in held)
        return {cls.plug(word, setting): (step, setting) for word, (_name, step, settings) in zip(words, held) for setting in settings}
