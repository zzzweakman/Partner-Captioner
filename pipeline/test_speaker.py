"""Conservative changes on synthetic turns. No media, weights or third-party packages needed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "speaker"))
from propose import decide_from_evidence

A, B = "PersonA", "PersonB"


class SpeakerTests(unittest.TestCase):
    def setUp(self):
        self.j = dict(
            id="x",
            fps=24,
            N=72,
            turns=[
                dict(segment_id=str(i), start_seconds=i, end_seconds=i + 1, speaker=s, text=None)
                for i, s in enumerate((A, B, B))
            ],
        )
        self.pack = dict(
            source_id="x",
            fps=25,
            turn_clock=[[0, 1], [1, 2], [2, 3]],
            curves={
                "face_av": {A: [3] * 25 + [-1] * 25 + [0.8] * 25, B: [-1] * 25 + [4] * 25 + [-0.4] * 25}
            },
            voice_similarity=[[1, 0, 0.6], [0, 1, 0.1], [0.6, 0.1, 1]],
        )
        self.direct = {p: [1] * 72 for p in (A, B)}

    def run_vote(self, vote=None):
        return decide_from_evidence(self.j, self.pack, self.direct, [None, None, vote])

    def test_leave_out_current_turn(self):
        decisions = self.run_vote()
        self.assertNotIn(A, decisions[0]["voice_matches"])
        self.assertEqual(decisions[2]["method"], "voice_assist")
        self.assertEqual(decisions[2]["suggested"], A)
        self.assertEqual(self.j["turns"][2]["speaker"], B)
        self.assertEqual(decisions[2]["status"], "needs_review")

    def test_unseen_or_weak(self):
        self.direct[A][48:] = [1] * 4 + [0] * 20
        self.assertFalse(self.run_vote()[2]["changed"])
        self.assertEqual(self.run_vote(A)[2]["method"], "crosscheck")
        self.direct[A][48:] = [0] * 24
        self.assertFalse(self.run_vote(A)[2]["changed"])

    def test_overlap_and_external(self):
        for who in ("OffscreenWoman", "unknown"):
            self.j["turns"][2]["speaker"] = who
            self.assertFalse(self.run_vote(A)[2]["changed"])
        self.j["turns"][2]["speaker"] = B
        self.j["turns"][2]["start_seconds"] = self.pack["turn_clock"][2][0] = 1.9
        self.assertFalse(self.run_vote(A)[2]["comparable"])

    def test_stale_clock(self):
        self.pack["turn_clock"][0][0] = 0.2
        with self.assertRaisesRegex(ValueError, "Stale speaker evidence"):
            self.run_vote()

    def test_voice_cannot_break_tie(self):
        self.pack["voice_similarity"][2][1] = 0.55
        self.assertFalse(self.run_vote(A)[2]["changed"])
