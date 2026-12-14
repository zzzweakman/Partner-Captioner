"""Align two transcripts by shared words. All clocks come from the mix."""

import re
from difflib import SequenceMatcher
from statistics import median


def token(x):
    return re.sub("[^a-z0-9]", "", x.lower())


def aligned(left, right):
    # Match identical words only. Avoid projecting a voice through a deletion.
    for a, b, n in SequenceMatcher(None, left, right, autojunk=False).get_matching_blocks():
        for i in range(n):
            yield a + i, b + i


def phrases(asr, omni, acoustic):
    words = asr["words"]
    turns = omni["turns"]
    stream = [(k, token(w)) for k, (_, phrase) in enumerate(turns) for w in phrase.split() if token(w)]
    keys = [token(w) for _, _, w in words]
    links = dict(aligned(keys, [w for _, w in stream]))
    label = {a: stream[b][0] for a, b in links.items()}
    raw = asr["text"].split()
    marked = {i: raw[k] for i, k in aligned(keys, list(map(token, raw)))}
    times = acoustic["pitch_energy"]

    def pack(a, b, text, turn, source):
        pitch = [f for t, f, db in times if f and a <= t + 0.1 < b]
        rec = dict(start=a, end=b, text=text, clock=source)
        if pitch:
            rec["f0_Hz"] = round(median(pitch))
        if turn is not None:
            voice = turns[turn][0]
            rec.update(omni_voice=voice, voice_cues=omni["voices"].get(voice))
        return rec

    groups = []
    for i, (a, b, w) in enumerate(words):
        prev = marked.get(i - 1, "")
        stop = prev.endswith((".", "?", "!", "…")) and prev.lower() not in ("mr.", "mrs.", "ms.", "dr.")
        new_voice = i in label and i - 1 in label and label[i] != label[i - 1]
        gap = a - words[i - 1][1]
        # An isolated function word with a one-tick alignment is a poor clause boundary.
        tiny = bool(groups) and words[i - 1][1] - words[groups[-1][0]][0] < 0.12 and gap <= 0.5
        if not groups or (gap >= 0.399 and not tiny) or stop or new_voice:
            groups.append([])
        groups[-1].append(i)
    output = []
    for g in groups:
        a, b = words[g[0]][0], words[g[-1]][1]
        if a == b and len(g) == 1 and g[-1] + 1 < len(words):
            b = min(words[g[-1] + 1][0], a + 0.12)
        if b <= a:
            continue
        text = " ".join(marked.get(i, words[i][2]) for i in g)
        turn = next((label[i] for i in g if i in label), None)
        output.append(pack(a, b, text, turn, "ASR"))
    # Recover a missing short standalone response only if bounded by matching
    # turns, heard independently in the gap, and voiced in the full mix.
    for k, (_, text) in enumerate(turns):
        if k in label.values() or len(text.split()) > 2:
            continue
        before = [words[i][1] for i, v in label.items() if v < k]
        after = [words[i][0] for i, v in label.items() if v > k]
        if not before or not after:
            continue
        for a, b, probe in acoustic["gaps"]:
            if a < max(before) or b > min(after):
                continue

            def same_sound(x):
                w = token(x)
                return "hum" if re.fullmatch("[mh]{2,}", w) else w

            if not token(text) or same_sound(text) != same_sound(probe):
                continue
            # Windows crossing either boundary may belong to a neighboring word.
            voiced = [t for t, f, db in times if f and a <= t and t + 0.2 <= b + 0.001]
            if not voiced:
                continue
            output.append(
                pack(min(voiced), round(max(voiced) + 0.2, 3), text, k, "gap+Omni (approximate)")
            )
            break
    return sorted(output, key=lambda r: r["start"])
