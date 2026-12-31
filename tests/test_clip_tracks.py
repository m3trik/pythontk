# coding=utf-8
"""Clips on tracks by two laws (``ClipTracks``): what each plays, and one said as the other. Each
law's numbers are measured in an app that plays by it."""

import unittest
from dataclasses import replace

import pythontk as ptk
from pythontk import ClipTracks, CurveKey, KeyCurve, LaidClip


def clip(name, start, end, track="1", **more):
    return LaidClip(name, start, 1.0, 11.0, (end - start) / 10.0, track=track, **more)


def line(*keys):
    return KeyCurve([CurveKey(time, value, interpolation="linear") for time, value in keys])


EASED = KeyCurve([CurveKey(0.0, 1.0, out_handle=(1 / 3, 0.0)), CurveKey(1.0, 0.0, in_handle=(-1 / 3, 0.0))])
WALK, RUN = clip("walk", 20, 30), clip("run", 25, 35)
#: Averaged clips, by what they are of.
CASES = {
    "one": [WALK],
    "in a row": [WALK, clip("run", 40, 50)],
    "end to end": [WALK, clip("run", 30, 40)],
    "a crossfade": [WALK, RUN],
    "at once, half way": [replace(WALK, fade="step"), RUN],
    "the first to its end": [replace(WALK, fade="left"), RUN],
    "the next from its start": [replace(WALK, fade="right"), RUN],
    "by a curve": [replace(WALK, fade=EASED), RUN],
    "two tracks": [WALK, replace(RUN, track="2")],
    "two tracks, the lower later": [replace(WALK, track="2"), RUN],
    "one within another": [clip("walk", 20, 60), clip("wave", 30, 40, "2")],
    "keyed weights": [clip("walk", 20, 60, weight=line((20, 1), (30, 1), (33, 0), (37, 0), (40, 1), (60, 1))), clip("wave", 30, 40, "2", weight=line((30, 0), (33, 1), (37, 1), (40, 0)))],
    "a weight": [WALK, replace(RUN, track="2", weight=0.25)],
    "three tracks": [WALK, clip("run", 23, 33, "2"), clip("wave", 26, 36, "3")],
    "a crossfade beside a track": [WALK, RUN, clip("wave", 22, 32, "2")],
    "back and forth": [WALK, clip("run", 40, 50, "2"), clip("wave", 60, 70)],
    "a chain of crossfades": [WALK, RUN, clip("wave", 32, 42), clip("end", 40, 50)],
    "repeated": [LaidClip("walk", 20.0, 1.0, 11.0, repeat=2.5, track="1")],
    "ending together": [WALK, clip("run", 25, 30, "2")],
}


class ClipTracksTest(unittest.TestCase):
    def test_averaged_tracks_as_measured(self):
        plays = lambda clips, frame, *among: {i: round(share, 6) for i, share in ClipTracks.averaged(clips, frame, among or None).items()}  # noqa: E731
        fade = CASES["a crossfade"]
        self.assertEqual([plays(fade, frame) for frame in (0, 24, 27.5, 30, 99)], [{0: 1.0}, {0: 1.0}, {0: 0.5, 1: 0.5}, {1: 1.0}, {1: 1.0}])
        self.assertEqual(plays(fade, 27.5, 1), {1: 1.0})  # of a channel the other has not
        self.assertEqual(plays(CASES["a weight"], 27.0), {0: 0.8, 1: 0.2})
        self.assertEqual(plays(CASES["a crossfade beside a track"], 26.0), {0: 0.4, 1: 0.1, 2: 0.5})
        self.assertEqual(plays(CASES["ending together"], 50.0), {0: 0.5, 1: 0.5})  # as they last played
        none = [replace(held, weight=0.0) for held in CASES["two tracks"]]
        self.assertEqual(plays(none, 27.0), {0: 0.5, 1: 0.5})
        self.assertIsNone(ClipTracks.averaged([clip("walk", 20, 60), clip("run", 30, 40)], 35.0))  # one within another

    def test_stacked_tracks_as_measured(self):
        """One that goes 0 to 10 over one that goes 20 to 40, an even slope each."""
        under, over = clip("run", 25, 35), clip("walk", 20, 30, lane=1)

        def value(strips, frame):
            shares = ClipTracks.stacked(strips, frame)
            goes = [20.0 + 2.0 * min(max(frame - 25.0, 0.0), 10.0), min(max(frame - 20.0, 0.0), 10.0)]
            return round(sum(share * goes[i] for i, share in shares.items() if i is not None), 3)

        frames = (10, 20, 22, 25, 28, 30, 33, 45)
        self.assertEqual([value([under, replace(over, blend_out=5.0)], f) for f in frames], [0.0, 0.0, 2.0, 5.0, 18.8, 30.0, 36.0, 40.0])
        self.assertEqual([value([under, replace(over, blend_in=5.0)], f) for f in frames], [20.0, 20.0, 12.8, 5.0, 8.0, 10.0, 10.0, 10.0])
        past = replace(over, influence=line((15, 0), (20, 1), (30, 0.5), (35, 0)))  # past its ends it counts as it does there
        self.assertEqual([value([under, past], f) for f in frames], [0.0, 0.0, 3.8, 8.75, 15.2, 20.0, 23.0, 25.0])
        self.assertEqual(ClipTracks.stacked([replace(under, holds="NOTHING")], 40.0), {None: 1.0})

    def test_each_averaged_case_is_strips_that_play_so_and_home_again(self):
        for name, clips in CASES.items():
            whole = frozenset(range(len(clips)))
            for kinds in ([whole], [whole, whole, {len(clips) - 1}]):
                with self.subTest(name, kinds=len(kinds)):
                    strips, plays = ClipTracks.stack(clips, kinds)
                    self.assertIn(whole, plays)
                    order = [next(i for i in whole if clips[i].clip == strip.clip) for strip in strips]
                    for frame in [step / 4.0 for step in range(0, 320)]:
                        one, two = ClipTracks.averaged(clips, frame), ClipTracks.stacked(strips, frame)
                        for i in whole:
                            self.assertAlmostEqual(one.get(i, 0.0), two.get(order.index(i), 0.0), delta=2e-4, msg=f"{clips[i].clip} at {frame}")
                    laid = [{order.index(i) for i in kind} for kind in plays]
                    home = ClipTracks.average(strips, laid, (0, 80))
                    self.assertEqual([(held.clip, held.track) for held in home], [(clips[i].clip, clips[i].track) for i in order])
                    for held, i in zip(home, order):
                        self.assertAlmostEqual(held.start, clips[i].start, delta=2 * ClipTracks.PAST)
                        self.assertAlmostEqual(held.full, clips[i].full, delta=2 * ClipTracks.PAST)
                    again = ClipTracks.stack(home, laid)[0]
                    self.assertEqual([(held.clip, held.lane, held.start, held.stop, held.blend_in, held.blend_out) for held in again], [(held.clip, held.lane, held.start, held.stop, held.blend_in, held.blend_out) for held in strips])

    def test_a_crossfade_is_a_blend_in_and_clips_in_a_row_one_track(self):
        told = lambda name: [(strip.clip, strip.lane, strip.blend_in, strip.influence) for strip in ClipTracks.stack(CASES[name], [{0, 1}])[0]]  # noqa: E731
        self.assertEqual(told("a crossfade"), [("walk", 0, 0.0, None), ("run", 1, 5.0, None)])
        self.assertEqual(told("in a row"), [("walk", 0, 0.0, None), ("run", 0, 0.0, None)])
        self.assertEqual(told("end to end"), [("walk", 0, 0.0, None), ("run", 0, 0.0, None)])

    def test_a_channel_no_strips_play_so_is_told(self):
        """Before the second starts, what the first has not stands at that one's first frame,
        and what both have goes on with the first: no two strips do both, whichever lies over."""
        whole, last = frozenset((0, 1)), frozenset((1,))
        strips, plays = ClipTracks.stack(CASES["in a row"], [whole, whole, last])
        self.assertEqual((len(strips), plays), (2, {whole}))
        self.assertEqual(ClipTracks.stack(CASES["a crossfade"], [whole, last])[1], {whole, last})  # here the later one lies under

    def test_strips_a_person_laid_are_clips_that_play_so(self):
        plays = lambda clips, frame: {i: round(share, 6) for i, share in ClipTracks.averaged(clips, frame).items() if share}  # noqa: E731
        row = [LaidClip("walk", 1.0, 1.0, 11.0, repeat=2.0, track="1"), replace(clip("run", 30, 50), holds="FORWARD")]
        home = ClipTracks.average([row[0], replace(row[1], holds=ClipTracks.FORWARD)], [{0, 1}], (1, 60))
        self.assertEqual([(held.start, held.full, held.repeat, held.scale, held.weight) for held in home], [(1.0, 21.0, 2.0, 1.0, 1.0), (30.0, 50.0, 1.0, 2.0, 1.0)])
        # one that ended stands under another's fade: it is held as long as that takes
        under, over = clip("walk", 1, 11), replace(clip("wave", 20, 40, "2", lane=1), blend_in=5.0, holds=ClipTracks.FORWARD)
        home = ClipTracks.average([under, over], [{0, 1}], (1, 60))
        self.assertEqual((home[0].before, home[0].after, home[1].before, home[1].after), (0.0, 14.0, 0.0, 0.0))
        self.assertEqual([plays(home, frame) for frame in (5, 15, 21, 24, 30, 50)], [{0: 1.0}, {0: 1.0}, {0: 0.8, 1: 0.2}, {0: 0.2, 1: 0.8}, {1: 1.0}, {1: 1.0}])

    def test_strips_no_clips_play_so_are_told(self):
        gap = [replace(clip("walk", 10, 20), holds=ClipTracks.NOTHING)]
        self.assertIsNone(ClipTracks.average(gap, [{0}], (1, 60)))  # past its ends nothing plays
        self.assertEqual(len(ClipTracks.average(gap, [{0}], (10, 20))), 1)  # which no frame of the scene shows
        self.assertIsNone(ClipTracks.average([replace(clip("walk", 1, 60), end=30.0)], [{0}], (1, 60)))
        self.assertIsNone(ClipTracks.average([clip("walk", 1, 60)], [set()], (1, 60)))

    def test_nothing_laid_is_nothing(self):
        self.assertEqual(ptk.ClipTracks.stack([], []), ([], set()))
        self.assertIsNone(ptk.ClipTracks.average([], [], (1, 60)))


if __name__ == "__main__":
    unittest.main()
