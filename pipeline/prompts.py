import json

from common import identity


def visual(j):
    return (
        identity(j)
        + """
Inspect the full video without audio. Describe both people throughout, including when listening. Use only observed facts. Use short, precise English.
Return one JSON object, with no markdown:
{"PersonA":{"appearance":"position, hair, face, clothing","events":[[0,"PersonA ..."],[3.2,"PersonA ..."]]},"PersonB":{"appearance":"...","events":[[0,"PersonB ..."]]},"setting":"shared location, framing, light, atmosphere"}
Replace the sample times and text. Each pair is [start_seconds,description], with the next start defining the end. Start each track at 0. Let each person's own main movement or reversal define the cuts, usually 2 to 5 intervals for a short clip. Combine gaze, head, face, hands and posture in temporal order. Mention direction as screen left or screen right. Distinguish looking away, returning, extending an arm, holding a pose and lowering it. Do not split for speech or each blink. Retain quiet visible reactions. Describe visible evidence only, no quotes, dialogue, intentions or guessed contact. Each event starts with the person's literal ID PersonA or PersonB, 12 to 30 words."""
    )


def acoustic(j, appearance, asr=None):
    prompt = (
        identity(j)
        + "Visual anchors: "
        + json.dumps(appearance)
        + """
Listen carefully. Transcribe the entire English conversation from the soundtrack, including short replies and clipped words. Determine who speaks each utterance by matching the voice and mouth motion. Allow an offscreen speaker if the voice does not fit either person's mouth. Estimate timestamps for whole phrases in seconds. Stop each phrase at silence.
Give JSON only. Use these four keys:
voices is an object keyed by PersonA and PersonB. Describe each person's actual voice tone and pitch briefly, or use null if inaudible.
speech is a list of arrays. Each array contains start time, end time, speaker ID, verbatim phrase, then brief evidence. Use the speaker IDs PersonA, PersonB, OffscreenWoman, OffscreenMan or unknown.
sounds is a list of arrays with start time, end time, speaker ID and a short description of any clear nonverbal vocalization. Use an empty list if none.
ambience is a few words about the audible background.
"""
    )
    if asr:
        prompt += (
            "These auto-recognized words may be wrong or missing. Check brief gaps and cut-off speech, and correct from audio. Group words into utterances. ASR: "
            + asr["text"]
            + "\nWord onset estimates: "
            + " ".join(f"{a:.2f} {w}" for a, b, w in asr["words"])
        )
    return prompt
