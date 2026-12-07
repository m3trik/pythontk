# !/usr/bin/python
# coding=utf-8
"""Takes that end on the NEXT take's setup: one rule, whichever file states
them (:meth:`FbxFile.take_setup_jumps`, :meth:`GlbReader.take_setup_jumps`)."""

from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Sequence, Tuple

#: A channel of a take: ``(target, property, component)``.
Channel = Tuple[str, str, str]


class Take(NamedTuple):
    """One take, read frame by frame."""

    name: str
    #: Its length in frames.
    frames: int
    #: Each channel's value a number of frames into the take.
    channels: Mapping[Channel, Callable[[int], Any]]


class TakeSetups:
    """The rule, over takes a file's reader samples."""

    @staticmethod
    def jumps(
        takes: Sequence[Take],
        reach: int,
        differs: Callable[[Channel, Any, Any], bool],
    ) -> List[Dict[str, Any]]:
        """A target whose last change in a take is a jump -- held before it,
        held after it to the take's end -- onto the value the take after it
        starts from, its new pose showing for *reach* frames at most.

        Parameters:
            takes: The takes, in the order they play.
            reach: The most frames a jumped-to pose may show and still be
                read as the next take's setup.
            differs: Whether two values of a channel are apart.

        Returns:
            One ``{take, next, target, frame, shown, properties}`` per take and
            target: *frame* counted from the take's start, *shown* how many
            frames the pose shows before the take ends, *properties* the ones
            that jump (sorted).
        """
        found: List[Dict[str, Any]] = []
        for take, after in zip(takes, takes[1:]):
            jumps: Dict[str, Dict[str, Any]] = {}
            for channel, at in take.channels.items():
                onward = after.channels.get(channel)
                if onward is None:
                    continue
                # The take's last change, sought no further back than a pose
                # may show: an earlier one is the take's own action.
                last = next(
                    (
                        i
                        for i in range(take.frames, max(take.frames - reach, 1) - 1, -1)
                        if differs(channel, at(i), at(i - 1))
                    ),
                    None,
                )
                if last is None or last < 2:
                    continue
                if differs(channel, at(last - 1), at(last - 2)):
                    continue  # moving into it: a move, not a jump
                if differs(channel, at(last), onward(0)):
                    continue  # lands elsewhere: the take's own
                target, prop, _component = channel
                entry = jumps.setdefault(target, {"last": last, "properties": set()})
                entry["last"] = min(entry["last"], last)
                entry["properties"].add(prop)
            for target, entry in jumps.items():
                found.append(
                    {
                        "take": take.name,
                        "next": after.name,
                        "target": target,
                        "frame": entry["last"],
                        "shown": take.frames - entry["last"],
                        "properties": sorted(entry["properties"]),
                    }
                )
        return found
