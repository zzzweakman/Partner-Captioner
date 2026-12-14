"""Propose speaker edits only. No case branches, transcripts as evidence or gold annotations."""

from statistics import mean

from inputs import GROUP, PEOPLE, file, read, samples, save


def bounds(r, hz, n):
    return max(0, round(r["start_seconds"] * hz)), min(n, round(r["end_seconds"] * hz))


def evidence(j, signal, pack, direct):
    if pack["source_id"] != j["id"] or pack["turn_clock"] != [
        [r["start_seconds"], r["end_seconds"]] for r in j["turns"]
    ]:
        raise ValueError("Stale speaker evidence. Run extract again.")
    proposals = []
    for i, r in enumerate(j["turns"]):
        a, b = r["start_seconds"], r["end_seconds"]
        u, v = bounds(r, j["fps"], j["N"])
        x, y = bounds(r, pack["fps"], len(pack["curves"][signal]["PersonA"]))
        raw = pack["curves"][signal]
        part = {p: raw[p][x:y] for p in PEOPLE}
        if y <= x or v <= u:
            # Sub-frame blips never trigger a change. Keep their frame for inspection.
            x = max(0, min(x, len(raw[PEOPLE[0]]) - 1))
            y = x + 1
            u = max(0, min(u, j["N"] - 1))
            v = u + 1
            part = {p: raw[p][x:y] for p in PEOPLE}
        visible = {p: mean(direct[p][u:v]) for p in PEOPLE}
        scores = {p: mean(part[p]) for p in PEOPLE}
        winner, other = sorted(PEOPLE, key=lambda p: -scores[p])
        support = mean(own > opponent and own > 0 for own, opponent in zip(part[winner], part[other]))
        margin = scores[winner] - scores[other]
        # Do not force two faces to account for non-visible voices or overlaps.
        overlap = any(
            max(a, t["start_seconds"]) < min(b, t["end_seconds"])
            for k, t in enumerate(j["turns"])
            if k != i
        )
        comparable = r["speaker"] in PEOPLE and not overlap and b - a >= 0.50
        eligible = comparable and visible[winner] >= 0.60
        strong = eligible and scores[winner] >= 1.0 and margin >= 2.0 and support >= 0.60
        chosen = winner if strong else r["speaker"]
        proposals.append(
            dict(
                segment_id=r["segment_id"],
                text=r["text"],
                start_seconds=a,
                end_seconds=b,
                original=r["speaker"],
                suggested=chosen,
                visible={p: round(t, 3) for p, t in visible.items()},
                scores={p: round(t, 3) for p, t in scores.items()},
                winner=winner,
                support=round(support, 3),
                method="clear" if strong else "keep",
                eligible=eligible,
                comparable=comparable,
            )
        )
    return proposals, pack["voice_similarity"]


def silent_opinion(j, r):
    # Use the staged silent re-read only where it covers most of this turn.
    for path in sorted((GROUP / "adjudication").glob(j["id"] + "_*.json")):
        if path.stem.rsplit("_", 1)[0] != j["id"]:
            continue
        s = read(path)
        common = min(s["end"], r["end_seconds"]) - max(s["start"], r["start_seconds"])
        if common > 0.5 * (r["end_seconds"] - r["start_seconds"]):
            return s["result"]["speaker"]
    return None


def decide(j, signal="face_av", use_voice=True, sim_min=0.30, margin_min=0.10, crosscheck=True):
    pack = read(file(j, "evidence"))
    boxes = read(file(j, "boxes"))
    if boxes["source_id"] != j["id"]:
        raise ValueError("Stale boxes")
    direct = {p: [int(bool(box and box[3])) for box in boxes["coords"][p]] for p in PEOPLE}
    votes = [silent_opinion(j, r) for r in j["turns"]]
    return decide_from_evidence(
        j, pack, direct, votes, signal, use_voice, sim_min, margin_min, crosscheck
    )


def decide_from_evidence(
    j,
    pack,
    direct,
    votes,
    signal="face_av",
    use_voice=True,
    sim_min=0.30,
    margin_min=0.10,
    crosscheck=True,
):
    rows, sim = evidence(j, signal, pack, direct)
    # Non-recursive and leave-one-turn-out. A suggestion made from voice can never seed another.
    bank = {
        p: [i for i, r in enumerate(rows) if r["method"] == "clear" and r["winner"] == p]
        for p in PEOPLE
    }
    for i, row in enumerate(rows):
        candidates = {}
        for p in PEOPLE:
            usable = [k for k in bank[p] if k != i]
            if not usable:
                continue
            k = max(usable, key=lambda k: sim[i][k])
            candidates[p] = dict(index=k, similarity=sim[i][k])
        row["voice_matches"] = candidates
        row["silent_crop"] = votes[i] if crosscheck else None
        if not use_voice or len(candidates) < 2 or not row["comparable"] or row["method"] == "clear":
            continue
        p, q = sorted(PEOPLE, key=lambda p: -row["scores"][p])
        own = candidates[p]["similarity"]
        gap = own - candidates[q]["similarity"]
        if (
            row["scores"][p] > 0
            and row["scores"][p] - row["scores"][q] >= 1.0
            and row["support"] >= 0.50
            and own >= sim_min
            and gap >= margin_min
        ):
            if row["eligible"]:
                row.update(suggested=p, method="voice_assist")
            elif crosscheck and row["visible"][p] > 0 and row["silent_crop"] == p:
                row.update(suggested=p, method="crosscheck")
    for row in rows:
        row["changed"] = row["suggested"] != row["original"]
        row["status"] = "needs_review" if row["changed"] or row["method"] == "keep" else "agrees"
    return rows


def run():
    for j in samples():
        turns = decide(j)
        report = dict(source_id=j["id"], case=j["case"], group=j["group"], turns=turns)
        save(file(j, "proposals"), report)
        print(
            j["case"],
            [
                (r["start_seconds"], r["original"], r["suggested"], r["method"])
                for r in turns
                if r["changed"]
            ],
        )


if __name__ == "__main__":
    run()
