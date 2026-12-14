"""Final visual pass. Keep the speech clock separate from the action clock."""

import json
import re
import sys
from copy import deepcopy

from common import PEOPLE, args, identity, loc, read
from fuse import cues
from qwen4 import apply, infer


def reconcile(binding):
    # Keep raw model responses unchanged. Report every heuristic override.
    result = deepcopy(binding["result"])
    speech = result["speech"]
    items = binding["candidates"]
    changes = []
    for k, (row, item) in enumerate(zip(speech, items)):
        a, b, who, text, _ = row
        lips = item["mouth"]
        if (
            a == 0
            and b < 0.2
            and all(x and x["coverage"] >= 0.7 and x["opening_range"] <= 3 for x in lips.values())
        ):
            row[2:] = ["unknown", None, "Isolated short onset with little articulation on either face."]
        if k and who in PEOPLE and speech[k - 1][2].startswith("Offscreen"):
            prev = speech[k - 1]
            f = item.get("f0_Hz")
            g = items[k - 1].get("f0_Hz")
            tracked = lips[who]
            if (
                0 <= a - prev[1] <= 0.25
                and tracked
                and tracked["coverage"] >= 0.8
                and tracked["peak"] <= 3
                and f
                and g
                and max(f, g) <= 1.55 * min(f, g)
            ):
                row[2] = prev[2]
                row[4] = (
                    "Adjacent offscreen voice, similar pitch range and closed lips on the proposed visible speaker."
                )
        if row[2] != who or row[3] != text:
            changes.append(f"{a:g}–{b:g} s. Check {who} → {row[2]}. {row[4]}")
        if row[3] and re.fullmatch(r"m+h+m+[.!?]?", row[3], re.IGNORECASE):
            row[3] = "Mm-hmm."
    result["review"].extend(changes)
    return result


def describe(opt, j, full=False):
    binding = reconcile(read(loc(opt, "bind_audio", j)))
    q, k, w, o = [read(loc(opt, m, j))["result"] for m in ("qwen4", "keye", "wemm", "omni_audio")]
    lip = read(loc(opt, "lips", j))
    motion = read(loc(opt, "motion", j))
    observations = dict(
        voice_hints=binding["voices"],
        speech_intervals=[x[:3] for x in binding["speech"]],
        sound_candidates=w["sounds"],
        background=[w["ambience"], o["sounds"]],
        visual=q,
        additional_visual=k,
        traces={p: [[round(i * 0.25, 2), *v] for i, v in enumerate(cues(lip, p)) if v] for p in PEOPLE},
        motion_candidates={p: sorted(motion[p]["peaks"]) for p in PEOPLE},
    )
    guide = ""
    if not full:
        # Keep only the action candidates from the auxiliary model; its
        # appearance and scene guesses must not drive identity or location.
        observations["additional_visual"] = {
            p: k[p]["events"]
            if isinstance(k.get(p), dict) and isinstance(k[p].get("events"), list)
            else []
            for p in PEOPLE
        }
        guide = """
The primary visual proposal usually has the most reliable setting. Examine the actual geometry before changing it. Omit speculative details. Use additional_visual only to spot possible gestures, ignoring identity swaps. Describe where the people are in short natural sentences without referring to the frame number. Each appearance is a complete sentence. Avoid restating the same pose at a new boundary. Reaching a pose and holding that pose belong in one event until the next actual change. Avoid a cut simply because motion stops. Preserve small visible face and hand reactions in the appropriate person's description.
"""
    prompt = (
        identity(j)
        + guide
        + """
You are inspecting a silent video with separate sound observations to guide two-person video reconstruction. Verify details directly against original frames. Treat the appended data as fallible observations only. Incorrect face assignments, invented gestures and wrong times are common in visual drafts. Discard guesses.
Write a single JSON object with keys PersonA, PersonB, setting, sounds, review. Each person has four keys:
position: One short sentence starting with the exact ID immediately followed by where the person sits, stands or walks in the first frame. Use natural screen position, no percentages.
appearance: One sentence about visible face, hair and clothes only. No action or speech.
voice: One grammatical sentence about audible qualities of their own voice or null. Omit numbers and unconfirmed traits. Limit claims for brief replies to the audible syllables.
events: Ordered arrays [start_seconds, description]. Time zero starts each person's first event. No final endpoint. Usually 2–5 intervals per person. Each description must begin with that person's ID. Use 15–35 words to combine changes of gaze, head, eyebrows, expression, hands, body and maintained posture over the interval in chronological order. Use screen left/right, visible movement and precise objects. Do not mention dialogue, intentions or observations about sounds in events. Verify object contact carefully.
Let each person's own main action define their boundaries. Look at onset of turning, lowering, lifting or returning, not the motion peak. Include quiet reactions. Ignore changes in speaker or the other person's movements as cut points. Do not cut out the tail of a continuous gesture. Inspect original frames near EACH change and choose the onset to the nearest 0.125 s if possible. The traces are rows [time, mouth opening range, maximum opening, head direction proxy (positive faces screen right), downward nose position]. Missing rows mean missing detections. Check for actual changes in direction or vertical movement. motion_candidates are noisy visual differences only.
setting: Two short sentences on shared environment, camera framing, light, audible ambience and mood. Include only credible sound evidence. sounds: only corroborated non-speech human sounds [start_seconds,end_seconds,person ID,description] or an empty list. review: short list of concrete uncertainties. No extra keys, markdown, timecodes in prose or model names.
"""
        + json.dumps(observations, ensure_ascii=False, separators=(",", ":"))
    )
    r = infer(j, prompt, fps=8, budget=12500)
    d = r["result"]
    for p in PEOPLE:
        d[p]["appearance"] = d[p]["position"].strip() + " " + d[p]["appearance"].strip()
    r["binding"] = binding
    return r


if __name__ == "__main__":
    full = "--full-keye" in sys.argv
    if full:
        sys.argv.remove("--full-keye")
    opt = args()
    apply(opt, "describe" if full else "visual_review", lambda j: describe(opt, j, full))
