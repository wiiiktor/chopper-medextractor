"""Chopper x MedExtractor test suite (run on a FREE GPU). Usage: eval_suite.py NOTES.jsonl OUT.json [long]
'long' = each note gets ANOTHER patient's summary inserted as a "PRIOR ADMISSION (2023)" record (before or
after, seeded): ~17k tokens, and that record's values are distractors. Gold stays the current admission.
Arms: trunc, split, bm25_field (top-6 sentences per field), dense_field (bge-small, top-6 sentences per field),
chop_field_cs0/1/2 (chopper chops per field, +-N sentences), chop_small_cs1 (0.14B chopper),
chop_budget (one MedExtractor pass: chops pooled round-robin by field until 1,800 tokens), oracle."""
import json, random, re, sys, time
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer
from chopper_rag import Chopper
from chopper_rag.core import widen_chops
import bm25s
from sentence_transformers import SentenceTransformer
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_prefilter import FIELDS, MD, CH, schema, score, sections, norm

BUDGET = 1800


def sent_split(secs):
    out = []  # (section index, start, end)
    for i, s in enumerate(secs):
        for m in re.finditer(r"[^.!?\n]+[.!?]?", s):
            if m.group().strip():
                out.append((i, m.start(), m.end()))
    return out


def ctx_of(secs, spans):
    spans = sorted(set(spans)); merged = []
    for i, a, b in spans:
        if merged and merged[-1][0] == i and a <= merged[-1][2]:
            merged[-1] = (i, merged[-1][1], max(b, merged[-1][2]))
        else:
            merged.append((i, a, b))
    return "\n".join(secs[i][a:b].strip() for i, a, b in merged) or "No information."


def main():
    notes = [json.loads(l) for l in open(sys.argv[1])]
    notes = [n for n in notes if not n["missing"]]
    long_mode = len(sys.argv) > 3 and sys.argv[3] == "long"
    tk = AutoTokenizer.from_pretrained(MD)
    me = AutoModel.from_pretrained(MD, trust_remote_code=True).to("cuda").eval()
    ntok = lambda s: len(tk(s, add_special_tokens=False)["input_ids"])
    chops = {}
    for v in ["base", "small"]:
        c = Chopper.from_pretrained(variant=v)
        c._best_window_scores = lambda *a, **k: None   # chopping only: skip the best-window ranking re-read
        chops[v] = c
    dense = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
    arms = ["trunc", "split", "bm25_field", "dense_field", "chop_field_cs0", "chop_field_cs1", "chop_field_cs2",
            "chop_small_cs1", "chop_budget", "oracle"]
    R = {a: [] for a in arms}; T = {a: 0.0 for a in arms}; K = {a: [] for a in arms}
    rng = random.Random(7)

    def per_field(note, fs, ctxs, arm, t_pre):
        t1 = time.time(); p = {f[0]: me.extract(c, [f])[f[0]] for f, c in zip(fs, ctxs)}
        torch.cuda.synchronize(); T[arm] += t_pre + time.time() - t1
        R[arm].append(score(note, p)); K[arm].append(sum(ntok(c) for c in ctxs))

    for k, note in enumerate(notes):
        fs, qs = schema(note); secs = sections(note); names = list(note["sections"])
        if long_mode:
            other = notes[(k + 1 + rng.randrange(len(notes) - 1)) % len(notes)]
            prior = "PRIOR ADMISSION RECORD (2023), for reference only:\n" + other["text"].replace(", 2025", ", 2023").replace(", 2026", ", 2023")
            if rng.random() < 0.5:
                secs = [prior] + secs; names = ["PRIOR"] + names
            else:
                secs = secs + [prior]; names = names + ["PRIOR"]
        text = "\n\n".join(secs)
        t0 = time.time(); p = me.extract(text, fs); torch.cuda.synchronize(); T["trunc"] += time.time() - t0
        R["trunc"].append(score(note, p)); K["trunc"].append(min(ntok(text), 2048))
        # split
        t0 = time.time(); chunks, cur = [], ""
        for s in secs:
            for piece in [s[i:i + 5000] for i in range(0, len(s), 5000)]:
                if cur and ntok(cur + "\n\n" + piece) > CH:
                    chunks.append(cur); cur = piece
                else:
                    cur = (cur + "\n\n" + piece) if cur else piece
        chunks.append(cur)
        outs = me.extract(chunks, fs, with_spans=True); m = {}
        for n, t, _ in fs:
            if t.startswith("list"):
                vals = []
                for o in outs:
                    for v in o[n]:
                        if all(" ".join(norm(v["text"])) != " ".join(norm(w)) for w in vals): vals.append(v["text"])
                m[n] = vals
            else:
                c = [o[n] for o in outs if o[n]["text"] is not None]
                m[n] = min(c, key=lambda v: v["p_null"])["text"] if c else None
        torch.cuda.synchronize(); T["split"] += time.time() - t0
        R["split"].append(score(note, m)); K["split"].append(sum(ntok(c) for c in chunks))
        # sentence retrievers
        sents = sent_split(secs); stext = [secs[i][a:b] for i, a, b in sents]
        t0 = time.time()
        ret = bm25s.BM25(); ret.index(bm25s.tokenize(stext, show_progress=False), show_progress=False)
        ctxs = []
        for f, q in zip(fs, qs):
            ids, _ = ret.retrieve(bm25s.tokenize([q + " " + f[2]], show_progress=False), k=min(6, len(stext)), show_progress=False)
            ctxs.append(ctx_of(secs, [sents[j] for j in ids[0]]))
        per_field(note, fs, ctxs, "bm25_field", time.time() - t0)
        t0 = time.time()
        E = dense.encode(stext, batch_size=128, normalize_embeddings=True, convert_to_numpy=True)
        Q = dense.encode([q for q in qs], normalize_embeddings=True, convert_to_numpy=True)
        ctxs = [ctx_of(secs, [sents[j] for j in np.argsort(-(E @ qv))[:6]]) for qv in Q]
        per_field(note, fs, ctxs, "dense_field", time.time() - t0)
        # chopper
        for v, arm_cs in [("base", [0, 1, 2]), ("small", [1])]:
            t0 = time.time(); raw = [chops[v].run(q, secs).chops for q in qs]; torch.cuda.synchronize(); tc = time.time() - t0
            # run() already widened by the variant's context_sentences (0); widen here per arm
            for cs in arm_cs:
                arm = f"chop_field_cs{cs}" if v == "base" else f"chop_small_cs{cs}"
                t1 = time.time()
                ctxs = [ctx_of(secs, [(c.passage_index, c.start, c.end) for c in widen_chops(r, secs, cs)]) for r in raw]
                per_field(note, fs, ctxs, arm, tc + time.time() - t1)
            if v == "base":   # budget: round-robin over fields, best chop first, widened by 1 sentence
                t1 = time.time()
                ranked = [sorted(widen_chops(r, secs, 1), key=lambda c: -c.score) for r in raw]
                pick, used, depth = [], 0, 0
                while used < BUDGET and any(depth < len(r) for r in ranked):
                    for r in ranked:
                        if depth < len(r):
                            c = r[depth]; n_ = ntok(secs[c.passage_index][c.start:c.end])
                            if used + n_ <= BUDGET:
                                pick.append((c.passage_index, c.start, c.end)); used += n_
                    depth += 1
                ctx = ctx_of(secs, pick); p = me.extract(ctx, fs); torch.cuda.synchronize()
                T["chop_budget"] += tc + time.time() - t1
                R["chop_budget"].append(score(note, p)); K["chop_budget"].append(ntok(ctx))
        # oracle
        po = {f[0]: me.extract(secs[names.index(s)], [f])[f[0]] for f, (n, t, d, q, s) in zip(fs, FIELDS)}
        R["oracle"].append(score(note, po))
        if k % 10 == 0:
            print(k, {a: round(float(np.mean([np.mean(list(r.values())) for r in v])), 3) for a, v in R.items()}, flush=True)
    res = {"n_notes": len(notes), "long": long_mode}
    acc = {a: np.array([np.mean(list(r.values())) for r in v]) for a, v in R.items()}
    boot = np.random.default_rng(0).integers(0, len(notes), (2000, len(notes)))
    for a in arms:
        res[a] = {"overall": float(acc[a].mean()),
                  "per_field": {n: float(np.mean([r[n] for r in R[a]])) for n, *_ in FIELDS},
                  "sec_per_note": T[a] / len(notes) if T[a] else None,
                  "tokens_read": float(np.mean(K[a])) if K[a] else None}
    for a in ["split", "bm25_field", "dense_field"]:
        d = acc["chop_field_cs1"] - acc[a]; bd = d[boot].mean(1)
        res[f"chop_cs1_minus_{a}"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]}
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(json.dumps({a: (round(res[a]["overall"], 3), res[a]["tokens_read"], res[a]["sec_per_note"]) for a in arms}))
    print("SUITE DONE")


if __name__ == "__main__":
    main()
