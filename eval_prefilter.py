"""Chopper as a pre-filter for MedExtractor Liquid on long notes (~8.5k tokens, limit 2,048).
Usage: eval_prefilter.py NOTES.jsonl OUT.json
Arms: trunc (MedExtractor alone, truncated), split (section chunks <=CH tokens, merged),
chop_union (chopper chops for all fields -> one MedExtractor pass), chop_field (one pass per field on its own chops),
oracle (the section that holds each fact, per field)."""
import json, os, re, sys, time
import torch
from transformers import AutoModel, AutoTokenizer
from chopper_rag import Chopper

MD = os.environ.get("MEDEXT_MODEL", "lion-ai/medextractor-liquid")  # HF id or a local copy
CH = 1500

FIELDS = [  # name, type, description, chopper question, section holding the gold value
    ("age", "number", "patient age in years", "How old is the patient?", "History of present illness"),
    ("admission_date", "date", "date of admission", "When was the patient admitted to the hospital?", "History of present illness"),
    ("allergy", "text", "substance the patient is allergic to", "What is the patient allergic to?", "Allergies"),
    ("smoking_status", "text", "patient's smoking status", "Does the patient smoke? What is the smoking status?", "Social history"),
    ("ejection_fraction", "text", "left ventricular ejection fraction measured during this admission",
     "What was the ejection fraction on the echocardiogram during this admission?", "Imaging"),
    ("procedure", "text", "procedure the patient underwent", "What procedure did the patient undergo?", "Procedures"),
    ("stopped_drugs", "list[text]", "drugs discontinued during this admission", "Which drugs were stopped during this admission?", "Hospital course"),
    ("discharge_diagnosis", "text", "principal discharge diagnosis", "What is the principal discharge diagnosis?", "Discharge diagnosis"),
    ("discharge_drugs", "list[text]", "medications at discharge", "Which medications is the patient discharged on?", "Discharge medications"),
    ("dose", "text", "dose of {d}", "What is the dose of {d} at discharge?", "Discharge medications"),
    ("follow_up_date", "date", "date of the follow-up appointment", "When is the follow-up appointment?", "Follow-up and discharge instructions"),
    ("cancer", "text", "cancer of the patient (not relatives)", "Does the patient have cancer?", "Family history"),
]


def norm(s):
    return re.sub(r"[^a-z0-9% ]", " ", (s or "").lower()).split()


def match(g, p):
    if p is None or not str(p).strip():
        return False
    gd, pd = re.findall(r"\d+", g), re.findall(r"\d+", p)
    if gd and re.fullmatch(r"[\d%. ]+", g.strip()):  # numbers: same digits
        return gd[0] in pd
    gs, ps = " ".join(norm(g)), " ".join(norm(p))
    return bool(ps) and (ps in gs or gs in ps)


def gold_of(note, name):
    g = note["gold"]
    return {"stopped_drugs": [g["stopped_drug"]], "dose": g["dose"]}.get(name, g.get(name))


def schema(note):
    d = note["gold"]["dose_drug"]
    return [(n, t, desc.format(d=d)) for n, t, desc, q, s in FIELDS], [q.format(d=d) for n, t, desc, q, s in FIELDS]


def score(note, pred):
    out = {}
    for n, t, *_ in FIELDS:
        g, p = gold_of(note, n), pred.get(n)
        if t.startswith("list"):
            p = p or []
            tp = sum(any(match(x, y) for y in p) for x in g)
            fp = sum(not any(match(x, y) for x in g) for y in p)
            pr = tp / max(len(p), 1); rc = tp / len(g)
            out[n] = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        elif g is None:
            out[n] = float(p is None)
        else:
            out[n] = float(match(g, p))
    return out


def sections(note):
    o = note["section_offsets"] + [len(note["text"])]
    return [note["text"][o[i]:o[i + 1]].strip() for i in range(len(o) - 1)]


def main():
    notes = [json.loads(l) for l in open(sys.argv[1])]
    notes = [n for n in notes if not n["missing"]]
    tk = AutoTokenizer.from_pretrained(MD)
    me = AutoModel.from_pretrained(MD, trust_remote_code=True).to("cuda").eval()
    ch = Chopper.from_pretrained(context_sentences=1)
    ntok = lambda s: len(tk(s, add_special_tokens=False)["input_ids"])
    arms = {a: [] for a in ["trunc", "split", "chop_union", "chop_field", "oracle"]}
    tim = {a: 0.0 for a in arms}; toks = {a: [] for a in arms}
    for k, note in enumerate(notes):
        fs, qs = schema(note); secs = sections(note); text = note["text"]
        # trunc
        t0 = time.time(); p = me.extract(text, fs); torch.cuda.synchronize(); tim["trunc"] += time.time() - t0
        arms["trunc"].append(score(note, p)); toks["trunc"].append(min(ntok(text), 2048))
        # split: pack sections into chunks <= CH tokens
        t0 = time.time(); chunks, cur = [], ""
        for s in secs:
            if cur and ntok(cur + "\n\n" + s) > CH:
                chunks.append(cur); cur = s
            else:
                cur = (cur + "\n\n" + s) if cur else s
        chunks.append(cur)
        outs = me.extract(chunks, fs, with_spans=True); merged = {}
        for n, t, _ in fs:
            if t.startswith("list"):
                vals = []
                for o in outs:
                    for v in o[n]:
                        if all(" ".join(norm(v["text"])) != " ".join(norm(w)) for w in vals): vals.append(v["text"])
                merged[n] = vals
            else:
                c = [o[n] for o in outs if o[n]["text"] is not None]
                merged[n] = min(c, key=lambda v: v["p_null"])["text"] if c else None
        torch.cuda.synchronize(); tim["split"] += time.time() - t0
        arms["split"].append(score(note, merged)); toks["split"].append(sum(ntok(c) for c in chunks))
        # chopper: per-field chops (each chop widened by 1 sentence)
        t0 = time.time(); per, top = [], []
        for q in qs:
            r = ch.run(q, secs)
            per.append([(c.passage_index, c.start, c.end) for c in r.chops]); top.append([(c.passage_index, c.start, c.end) for c in sorted(r.chops, key=lambda c: -c.score)[:2]])
        tc = time.time() - t0
        # union of the top-2 chops per field, merged per section, in document order
        spans = sorted({s for p_ in top for s in p_})
        merged_sp = []
        for i, a, b in spans:
            if merged_sp and merged_sp[-1][0] == i and a <= merged_sp[-1][2]:
                merged_sp[-1] = (i, merged_sp[-1][1], max(b, merged_sp[-1][2]))
            else:
                merged_sp.append((i, a, b))
        ctx = "\n".join(secs[i][a:b] for i, a, b in merged_sp)
        t1 = time.time(); p = me.extract(ctx, fs); torch.cuda.synchronize()
        tim["chop_union"] += tc + time.time() - t1
        arms["chop_union"].append(score(note, p)); toks["chop_union"].append(ntok(ctx))
        # per field
        t1 = time.time()
        ctxs = ["\n".join(secs[i][a:b] for i, a, b in p_) or "No information." for p_ in per]
        pf = {}
        for (f, c) in zip(fs, ctxs):
            pf[f[0]] = me.extract(c, [f])[f[0]]
        torch.cuda.synchronize(); tim["chop_field"] += tc + time.time() - t1
        arms["chop_field"].append(score(note, pf)); toks["chop_field"].append(sum(ntok(c) for c in ctxs))
        # oracle: the gold section per field
        po = {}
        for f, (n, t, d, q, s) in zip(fs, FIELDS):
            po[n] = me.extract(secs[note["sections"].index(s)], [f])[n]
        arms["oracle"].append(score(note, po))
        if k % 10 == 0:
            print(k, {a: round(sum(sum(r.values()) / len(r) for r in v) / len(v), 3) for a, v in arms.items()}, flush=True)
    res = {"n_notes": len(notes), "mean_note_tokens": sum(ntok(n["text"]) for n in notes) / len(notes)}
    for a, v in arms.items():
        res[a] = {"overall": sum(sum(r.values()) / len(r) for r in v) / len(v),
                  "per_field": {n: sum(r[n] for r in v) / len(v) for n, *_ in FIELDS},
                  "sec_per_note": tim[a] / len(v) if tim[a] else None,
                  "tokens_read": sum(toks[a]) / len(toks[a]) if toks[a] else None}
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print(json.dumps({a: (round(res[a]["overall"], 3), res[a]["tokens_read"]) for a in arms}))
    print("EVAL DONE")


if __name__ == "__main__":
    main()
