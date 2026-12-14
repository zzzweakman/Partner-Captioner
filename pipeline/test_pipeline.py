"""Small offline regressions for the properties required by the DiT data loader."""

import unittest

from common import PEOPLE
from describe import reconcile
from evaluate import edit_distance, matches, words
from export import activity, events, role_names, speech
from phrases import phrases


class PipelineTests(unittest.TestCase):
    def test_clock(self):
        j = {"case": "demo", "fps": 24, "N": 72}
        rows = events(j, "PersonA", [[0, "PersonA turns."], [1.024, "PersonA sits."]])
        self.assertEqual(
            [(e["start_frame"], e["end_frame_exclusive"]) for e in rows], [(0, 25), (25, 72)]
        )
        for bad in [
            [[1, "PersonA reacts."]],
            [[0, "PersonA turns."], [0.002, "PersonA smiles."]],
            [[0, "PersonB smiles."]],
        ]:
            with self.assertRaises(ValueError):
                events(j, "PersonA", bad)

    def test_overlap_and_external(self):
        s = speech(
            [
                [0, 0.1, "unknown", None],
                [0.2, 1.2, "PersonA", "One."],
                [1, 1.5, "PersonB", "Two."],
                [2, 3, "OffscreenWoman", "Hi."],
            ],
            3,
        )
        self.assertTrue(s[0]["start_truncated"])
        for p in PEOPLE:
            a = activity(p, s, [], 3)
            self.assertEqual(a[0]["state"], "unknown")
            self.assertTrue(
                any(v["start_seconds"] <= 1.1 < v["end_seconds"] and v["state"] == "speech" for v in a)
            )
            self.assertEqual(a[-1]["state"], "silent")
            self.assertEqual(a[-1]["end_seconds"], 3)
        self.assertEqual(
            len(events(dict(case="demo", fps=24, N=72), "PersonA", [[0, "PersonA listens."]])), 1
        )

    def test_gap_needs_corroboration(self):
        a = dict(text="Hi. Bye.", words=[[0, 0.4, "Hi"], [1, 1.4, "Bye"]])
        o = dict(turns=[["V1", "Hi."], ["V2", "Mhm."], ["V1", "Bye."]], voices={})
        c = dict(gaps=[[0.4, 1, "Oh."]], pitch_energy=[[0.6, 120, -20]])
        self.assertEqual(len(phrases(a, o, c)), 2)
        c["gaps"][0][2] = "Hmm."
        self.assertEqual(phrases(a, o, c)[1]["text"], "Mhm.")
        c["pitch_energy"] = []
        self.assertEqual(len(phrases(a, o, c)), 2)

    def test_no_speaker_flip_on_missing_landmarks(self):
        obj = dict(
            result=dict(
                speech=[[0, 1, "Offscreen", "Hi.", ""], [1, 2, "PersonA", "Yes.", ""]], review=[]
            ),
            candidates=[{"mouth": {}, "f0_Hz": 120}, {"mouth": {"PersonA": None}, "f0_Hz": 122}],
        )
        self.assertEqual(reconcile(obj)["speech"][1][2], "PersonA")

    def test_scoring(self):
        self.assertEqual(matches([1, 1.5], [1.2]), (1, 0.2))
        self.assertEqual(matches([1, 2], [1.5, 2.5]), (2, 1.0))
        self.assertEqual(edit_distance(words("He’s here."), words("he's there!")), 1)
        self.assertEqual(
            role_names("A short pause, A's mouth and B range"),
            "A short pause, PersonA's mouth and PersonB range",
        )


if __name__ == "__main__":
    unittest.main()
