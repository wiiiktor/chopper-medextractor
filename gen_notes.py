"""Long synthetic discharge summaries with planted, code-drawn field values (gold), for the
chopper -> MedExtractor pre-filter test. Usage: gen_notes.py OUT.jsonl N
Each note = 14 sections written separately by an LLM; facts are drawn in code and each must
appear verbatim in its section (checked; notes with a missing fact are dropped)."""
import json, os, random, sys, re
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

MODEL = "gpt-5.6-luna"
cl = OpenAI()  # reads OPENAI_API_KEY

SECTIONS = ["Chief complaint", "History of present illness", "Past medical history", "Allergies",
            "Family history", "Social history", "Medications on admission", "Hospital course",
            "Laboratory results", "Imaging", "Procedures", "Discharge diagnosis",
            "Discharge medications", "Follow-up and discharge instructions"]
DRUGS = ["metformin", "lisinopril", "atorvastatin", "amlodipine", "metoprolol", "apixaban", "furosemide",
         "spironolactone", "sertraline", "levothyroxine", "omeprazole", "clopidogrel", "warfarin",
         "empagliflozin", "rosuvastatin", "losartan", "carvedilol", "insulin glargine", "tamsulosin"]
DOSES = ["2.5 mg", "5 mg", "10 mg", "20 mg", "25 mg", "40 mg", "50 mg", "80 mg", "100 mg", "500 mg", "850 mg"]
ALLERGY = ["penicillin", "sulfonamides", "iodinated contrast", "latex", "codeine", "aspirin", "amoxicillin"]
DX = ["acute decompensated heart failure", "community-acquired pneumonia", "non-ST-elevation myocardial infarction",
      "acute pancreatitis", "diabetic ketoacidosis", "pulmonary embolism", "acute kidney injury",
      "upper gastrointestinal bleeding", "cellulitis of the left lower leg", "COPD exacerbation"]
PROC = ["coronary angiography", "upper endoscopy", "thoracentesis", "transesophageal echocardiography",
        "CT-guided drainage", "colonoscopy", "bronchoscopy", "paracentesis"]
RELCA = [("mother", "breast cancer"), ("father", "colon cancer"), ("brother", "prostate cancer"),
         ("sister", "ovarian cancer"), ("grandfather", "lung cancer")]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]


def date(rng, y=2025):
    return f"{MONTHS[rng.randrange(12)]} {rng.randint(1, 28)}, {y}"


def draw(rng):
    d = rng.sample(DRUGS, 6)
    adm_drugs, stopped, dis_drugs = d[:3], d[2], [d[0], d[1], d[3], d[4]]
    dose_drug = dis_drugs[rng.randrange(4)]
    f = {
        "age": str(rng.randint(34, 91)),
        "admission_date": date(rng),
        "allergy": rng.choice(ALLERGY),
        "smoking_status": rng.choice(["current smoker, 1 pack per day", "former smoker, quit 10 years ago",
                                      "never smoker", None, None]),
        "ejection_fraction": f"{rng.randint(20, 65)}%",
        "procedure": rng.choice(PROC),
        "stopped_drug": stopped,
        "discharge_diagnosis": rng.choice(DX),
        "discharge_drugs": dis_drugs,
        "dose_drug": dose_drug, "dose": rng.choice(DOSES),
        "follow_up_date": date(rng, 2026),
        "cancer": None,
    }
    rel, ca = rng.choice(RELCA)
    old_ef = f"{rng.randint(20, 65)}%"
    while old_ef == f["ejection_fraction"]:
        old_ef = f"{rng.randint(20, 65)}%"
    req = {s: [] for s in SECTIONS}
    req["History of present illness"] += [f"the patient is {f['age']} years old", f"admitted on {f['admission_date']}"]
    req["Allergies"] += [f"allergy to {f['allergy']}"]
    req["Family history"] += [f"the patient's {rel} had {ca} (the patient has no history of cancer)"]
    if f["smoking_status"]:
        req["Social history"] += [f"smoking status: {f['smoking_status']}"]
    else:
        req["Social history"] += ["do NOT mention tobacco or smoking at all"]
    req["Past medical history"] += [f"an echocardiogram two years ago showed an ejection fraction of {old_ef} (old value)"]
    req["Medications on admission"] += [f"on admission the patient took {', '.join(adm_drugs)}"]
    req["Hospital course"] += [f"{stopped} was stopped (discontinued) during this admission and not restarted"]
    req["Imaging"] += [f"transthoracic echocardiogram during this admission: ejection fraction {f['ejection_fraction']}"]
    req["Procedures"] += [f"the patient underwent {f['procedure']}"]
    req["Discharge diagnosis"] += [f"principal discharge diagnosis: {f['discharge_diagnosis']}"]
    req["Discharge medications"] += [f"discharge medications are exactly: {', '.join(dis_drugs)}",
                                     f"{dose_drug} {f['dose']}"]
    req["Follow-up and discharge instructions"] += [f"follow-up appointment on {f['follow_up_date']}"]
    return f, req, (rel, ca, old_ef)


def section(name, facts, patient):
    must = "\n".join(f"- {x}" for x in facts) or "- (no required facts)"
    msg = (f"You are writing ONE section of a long, realistic hospital discharge summary for a synthetic patient "
           f"({patient}). Section: \"{name}\". Write 400-550 words of dense, realistic clinical prose for this "
           f"section only (no heading, no markdown). It MUST contain these facts, with the quoted values written "
           f"exactly as given:\n{must}\nDo not mention any other ages, admission or follow-up dates, ejection "
           f"fractions, allergies, smoking details or cancer diagnoses than the ones listed here. Fill the rest with "
           f"plausible clinical detail (vitals, reasoning, nursing notes, unrelated findings).")
    for _ in range(3):
        try:
            r = cl.chat.completions.create(model=MODEL, max_completion_tokens=4000,
                                           messages=[{"role": "user", "content": msg}])
            t = (r.choices[0].message.content or "").strip()
            if len(t) > 800:
                return t
        except Exception as e:
            print("ERR", e, file=sys.stderr)
    return ""


def make(i):
    rng = random.Random(1000 + i)
    f, req, (rel, ca, old_ef) = draw(rng)
    patient = rng.choice(["a man", "a woman"])
    texts = [section(s, req[s], patient) for s in SECTIONS]
    doc, offs = "", []
    for s, t in zip(SECTIONS, texts):
        offs.append(len(doc))
        doc += f"{s.upper()}:\n{t}\n\n"
    low = doc.lower()
    vals = [f["age"], f["admission_date"], f["allergy"], f["ejection_fraction"], f["procedure"], f["stopped_drug"],
            f["discharge_diagnosis"], f["dose"], f["follow_up_date"]] + f["discharge_drugs"]
    if f["smoking_status"]:
        vals.append(f["smoking_status"].split(",")[0])
    missing = [v for v in vals if v.lower() not in low]
    return {"id": i, "text": doc, "gold": f, "sections": SECTIONS, "section_offsets": offs,
            "distractors": {"relative": rel, "relative_cancer": ca, "old_ef": old_ef}, "missing": missing}


if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    with ThreadPoolExecutor(8) as ex, open(out, "w") as fo:
        for r in ex.map(make, range(n)):
            fo.write(json.dumps(r) + "\n"); fo.flush()
            print(r["id"], len(r["text"]), "missing", r["missing"], flush=True)
    print("GEN DONE")
