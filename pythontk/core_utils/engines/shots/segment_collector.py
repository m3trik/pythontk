# !/usr/bin/python
# coding=utf-8
"""What the shot sequencer's panel draws, gathered from its shots' segments.

Which shots' segments are drawn, which objects get a row, and which key times a
row ticks: read from the segment dicts alone.  A DCC adapter subclasses
:class:`SegmentCollector` and adds what reads its curves (attribute labels, a
curve's preview).
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

__all__ = ["SegmentCollector"]

# Frames within which a segment starts on a key that was moved out of its shot.
_MOVED_OUT_EPS = 0.5


class SegmentCollector:
    """The segments, objects and key ticks of the visible shots."""

    @staticmethod
    def collect_segments(
        sequencer, shot, visible_shots, segment_cache, shifted_out_keys, logger
    ) -> tuple:
        """The segments of the visible shots, and the objects that get a row.

        Object-level tracks always ignore holds: a hold is an attribute row's
        detail.  The active shot is read again each time (its keys may have
        just moved), the others from the cache.

        Parameters:
            sequencer: The ``ShotSequencer`` asked for each shot's segments.
            shot: The active shot.
            visible_shots: The shots drawn, the active one among them.
            segment_cache: ``{shot_id: segments}``, filled in place.
            shifted_out_keys: ``{object: {time, ...}}``, the keys moved out of
                the active shot: a segment that starts on one is not drawn in it.
            logger: Hears what was collected, at debug level.

        Returns:
            ``({shot_id: segments}, objects)``; a pinned member has a row with
            no segment.
        """
        segments_by_shot: dict = {}
        all_objects: set = set()
        pinned = (
            sequencer.store.pinned_objects if sequencer and sequencer.store else set()
        )
        for vs in visible_shots:
            if vs.shot_id == shot.shot_id or vs.shot_id not in segment_cache:
                segment_cache[vs.shot_id] = sequencer.collect_object_segments(
                    vs.shot_id, ignore_holds=True
                )
            segs = segments_by_shot[vs.shot_id] = segment_cache[vs.shot_id]
            all_objects.update(seg["obj"] for seg in segs)
            all_objects.update(o for o in vs.objects if o in pinned)

        def moved_out(seg) -> bool:
            obj, t = seg.get("obj"), seg.get("start")
            gone = t is not None and any(
                abs(t - ex) < _MOVED_OUT_EPS for ex in shifted_out_keys.get(obj, ())
            )
            if gone:
                logger.debug(
                    "[SYNC] excluding shift-moved-out segment: obj=%s time=%s", obj, t
                )
            return gone

        active = segments_by_shot.get(shot.shot_id, [])
        if shifted_out_keys:
            active = [seg for seg in active if not moved_out(seg)]
            segments_by_shot[shot.shot_id] = active
        logger.debug(
            "[SYNC] shot=%s range=(%s,%s) total_segments=%s objects=%s",
            shot.shot_id,
            shot.start,
            shot.end,
            len(active),
            sorted(all_objects),
        )
        for seg in active:
            logger.debug(
                "[SYNC]   obj=%s start=%s end=%s dur=%s attr=%s",
                *(seg.get(k) for k in ("obj", "start", "end", "duration", "attr")),
            )
        return segments_by_shot, all_objects

    @staticmethod
    def active_object_set(shot, segments_by_shot) -> set:
        """The objects with a segment in the active shot: a member whose keys
        there are flat is not one."""
        return {seg["obj"] for seg in segments_by_shot.get(shot.shot_id, [])}

    @staticmethod
    def summary_times(
        segments,
        claimed_times: Callable[[Any], Optional[Iterable[float]]],
        keyed_at: Callable[[Any, float], bool],
    ) -> list:
        """Every key time an object row ticks in the flat key style.

        The segments' own ``keyframes`` (already collected upstream), minus
        the shot system's claimed bound samples: a time drops only when every
        curve of its segment that is keyed there holds it as a claimed sample.
        A claim on one channel beside an animator key on another keeps the
        tick -- the object has a real key there.

        Parameters:
            segments: Segment dicts of one object (``curves``, ``keyframes``).
            claimed_times: ``curve -> [time, ...]``, the samples the shot
                system created on that curve (the ledger).
            keyed_at: ``(curve, t) -> bool``, whether that curve carries a key
                at *t* (the DCC collector's ``has_key_at``).

        Returns:
            Ascending, de-duplicated times.
        """
        out: set = set()
        for seg in segments:
            curves = list(seg.get("curves") or [])
            claims = {id(c): list(claimed_times(c) or ()) for c in curves}
            for t in seg.get("keyframes") or ():
                claimers = [
                    c for c in curves if any(abs(t - h) <= 1e-3 for h in claims[id(c)])
                ]
                if not claimers or any(
                    keyed_at(c, t) for c in curves if all(c is not k for k in claimers)
                ):
                    out.add(float(t))
        return sorted(out)
