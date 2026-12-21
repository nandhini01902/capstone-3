"""Synthetic multi-visit medical record generator (Deliverable 1: labeled dataset).

Each *document* is a file of consecutive pages that belong to several visits.
Ground truth: ``visit_ids[i]`` is the visit index of page i (0,1,2,... in order).

The generator deliberately includes the hard cases a real boundary model meets:
  * consecutive visits with the same provider/facility
  * consecutive visits on the same date (e.g. ED note + lab report)
  * first pages with no header (bad fax / scan)
  * continuation pages with and without running headers
  * "Page x of N" in several formats, missing, or file-global (no reset signal)
  * OCR noise (character substitutions / dropped characters)

NO REAL PHI IS USED. To use real data, write a JSONL file with the same schema
(see README) and pass --data path/to/file.jsonl.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

FIRST = ["James", "Maria", "Chen", "Aisha", "Rahul", "Olga", "Samuel", "Priya", "Lucas", "Fatima",
         "Noah", "Elena", "Kwame", "Hana", "Diego", "Sofia", "Omar", "Mei", "Liam", "Zara"]
LAST = ["Smith", "Garcia", "Wang", "Khan", "Patel", "Ivanova", "Okafor", "Nguyen", "Silva", "Haddad",
        "Brown", "Rossi", "Kim", "Mensah", "Lopez", "Tanaka", "Cohen", "Dubois", "Singh", "Muller"]
FACILITIES = ["St. Mary Medical Center", "Riverside General Hospital", "Lakeview Clinic",
              "North Valley Health", "Unity Community Hospital", "Pinecrest Specialty Care",
              "Harborview Medical Group", "Summit Regional Hospital"]
PROVIDERS = ["Dr. A. Thompson", "Dr. B. Alvarez", "Dr. C. Nakamura", "Dr. D. Okoye", "Dr. E. Fischer",
             "Dr. F. Banerjee", "Dr. G. Laurent", "Dr. H. Petrov", "Dr. I. Mbeki", "Dr. J. Costa"]

# doc type -> (title, page-count range, vocabulary)
DOC_TYPES = {
    "progress": ("PROGRESS NOTE", (1, 3),
                 "patient reports pain improvement medication adherence follow up blood pressure "
                 "assessment plan exercise diet counseling stable chronic management refill".split()),
    "discharge": ("DISCHARGE SUMMARY", (2, 6),
                  "admitted hospital course discharge instructions diagnosis procedure inpatient "
                  "condition at discharge medications reconciliation follow-up appointment length of stay".split()),
    "radiology": ("RADIOLOGY REPORT", (1, 3),
                  "imaging contrast findings impression lesion opacity comparison study radiologist "
                  "technique CT MRI ultrasound views normal unremarkable".split()),
    "lab": ("LABORATORY RESULTS", (1, 4),
            "specimen collected hemoglobin glucose creatinine sodium potassium reference range flag "
            "panel culture result units mg/dL mmol/L".split()),
    "operative": ("OPERATIVE REPORT", (2, 5),
                  "preoperative diagnosis anesthesia incision closure sutures estimated blood loss "
                  "specimens complications procedure performed surgeon assistant".split()),
    "ed": ("EMERGENCY DEPARTMENT NOTE", (1, 4),
           "chief complaint triage vitals arrival acuity examination ECG troponin disposition "
           "observation emergency presenting symptoms onset".split()),
    "consult": ("CONSULTATION NOTE", (1, 3),
                "referred consultation opinion recommendations history of present illness review of "
                "systems thank you for referring specialist evaluation".split()),
}
# clinical words shared by EVERY document type (makes topic similarity less decisive)
GLOBAL = ("patient pain blood pressure history medication review assessment symptoms normal findings "
          "treatment follow up diagnosis therapy clinical care evaluation noted stable".split())
COMMON = ("the patient was seen and evaluated today history examined noted regarding with without "
          "and of to for in on is was reviewed discussed will continue per").split()


def _ocr_noise(text: str, rng: random.Random, rate: float) -> str:
    if rate <= 0:
        return text
    subs = {"o": "0", "l": "1", "e": "c", "a": "o", "i": "l", "S": "5", "B": "8"}
    out = []
    for ch in text:
        r = rng.random()
        if r < rate * 0.6 and ch in subs:
            out.append(subs[ch])
        elif r < rate:
            continue  # dropped char
        else:
            out.append(ch)
    return "".join(out)


def _body(rng: random.Random, topic_words: list[str], vocab: list[str], n_words: int,
          topic_p: float = 0.40, global_p: float = 0.0) -> str:
    words = []
    for _ in range(n_words):
        r = rng.random()
        if r < topic_p:
            words.append(rng.choice(topic_words))
        elif r < topic_p + 0.25:
            words.append(rng.choice(vocab))
        elif r < topic_p + 0.25 + global_p:
            words.append(rng.choice(GLOBAL))
        else:
            words.append(rng.choice(COMMON))
    # make lines of ~10 words
    lines = [" ".join(words[i:i + 10]) for i in range(0, len(words), 10)]
    return "\n".join(lines)


def _marker(style: str, x: int, n: int) -> str:
    if style == "of":
        return f"Page {x} of {n}"
    if style == "slash":
        return f"{x}/{n}"
    if style == "pg":
        return f"Pg {x} of {n}"
    return ""


def make_document(doc_id: int, rng: random.Random, *, ocr_rate: float = 0.01,
                  marker_dropout: float = 0.20, header_dropout: float = 0.10,
                  same_provider_p: float = 0.35, same_date_p: float = 0.12,
                  same_type_p: float = 0.0, topic_p: float = 0.40, global_p: float = 0.0,
                  min_visits: int = 2, max_visits: int = 8) -> dict:
    patient = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    mrn = f"{rng.randint(10**6, 10**7 - 1)}"
    dob = f"{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}/{rng.randint(1935, 2005)}"
    n_visits = rng.randint(min_visits, max_visits)
    file_global_numbering = rng.random() < 0.15  # no reset signal in this file
    marker_style = rng.choices(["of", "slash", "pg", "none"], [0.55, 0.15, 0.1, 0.2])[0]

    # visit metadata
    visits, prev = [], None
    year = rng.choice([2022, 2023, 2024])
    for v in range(n_visits):
        dtype = prev["dtype"] if (prev and rng.random() < same_type_p) else rng.choice(list(DOC_TYPES))
        if prev and rng.random() < same_provider_p:
            facility, provider = prev["facility"], prev["provider"]
        else:
            facility, provider = rng.choice(FACILITIES), rng.choice(PROVIDERS)
        if prev and rng.random() < same_date_p:
            date = prev["date"]
        else:
            m, d = rng.randint(1, 12), rng.randint(1, 28)
            date = (year, m, d)
            if prev and date < prev["date"]:
                date = (prev["date"][0], min(12, prev["date"][1] + rng.randint(0, 2)), rng.randint(1, 28))
        title, (lo, hi), vocab = DOC_TYPES[dtype]
        topic = list(prev["topic"]) if (prev and prev["dtype"] == dtype and rng.random() < 0.5) \
            else rng.sample(vocab, k=min(5, len(vocab)))
        visits.append(dict(dtype=dtype, title=title, facility=facility, provider=provider,
                           date=date, n_pages=rng.randint(lo, hi), vocab=vocab, topic=topic))
        prev = visits[-1]
        year = date[0]

    pages, visit_ids = [], []
    total_pages = sum(v["n_pages"] for v in visits)
    gp = 0
    for vi, v in enumerate(visits):
        for p in range(v["n_pages"]):
            gp += 1
            mdy = f"{v['date'][1]:02d}/{v['date'][2]:02d}/{v['date'][0]}"
            lines = []
            if p == 0:
                if rng.random() >= header_dropout:
                    lines += [v["facility"], v["title"],
                              f"Patient: {patient}   MRN: {mrn}   DOB: {dob}",
                              f"Date of Service: {mdy}", f"Provider: {v['provider']}", "-----"]
                else:  # bad scan: title only, or nothing at all
                    if rng.random() < 0.5:
                        lines += [v["title"], "-----"]
            else:
                r = rng.random()
                if r < 0.55:
                    lines += [f"{v['facility']} | Patient: {patient} MRN: {mrn}", "-----"]
                elif r < 0.75:
                    lines += [f"Patient: {patient}  Continued  {mdy}", "-----"]
            n_words = rng.randint(90, 170)
            lines.append(_body(rng, v["topic"], v["vocab"], n_words, topic_p, global_p))
            if marker_style != "none" and rng.random() >= marker_dropout:
                if file_global_numbering:
                    lines.append(_marker(marker_style, gp, total_pages))
                else:
                    lines.append(_marker(marker_style, p + 1, v["n_pages"]))
            text = _ocr_noise("\n".join(lines), rng, ocr_rate)
            pages.append(text)
            visit_ids.append(vi)
    return {"doc_id": doc_id, "pages": pages, "visit_ids": visit_ids}


# Difficulty presets. "hard" is closer to messy real scans; tune freely.
PRESETS = {
    "easy": dict(),
    "medium": dict(ocr_rate=0.02, marker_dropout=0.30, header_dropout=0.18, same_provider_p=0.45,
                   same_date_p=0.20, same_type_p=0.25, global_p=0.15),
    "hard": dict(ocr_rate=0.03, marker_dropout=0.40, header_dropout=0.30, same_provider_p=0.55,
                 same_date_p=0.30, same_type_p=0.40, topic_p=0.25, global_p=0.25),
}


def drifted(preset: str) -> dict:
    """Simulated upstream change (worse scans, fewer page counters, more headerless first pages)."""
    kw = dict(PRESETS[preset])
    kw["ocr_rate"] = kw.get("ocr_rate", 0.01) * 2.0
    kw["marker_dropout"] = min(0.8, kw.get("marker_dropout", 0.2) + 0.25)
    kw["header_dropout"] = min(0.6, kw.get("header_dropout", 0.1) + 0.12)
    return kw


def make_dataset(n_docs: int, seed: int = 0, start_id: int = 0, difficulty: str = "easy", **kw) -> list[dict]:
    rng = random.Random(seed)
    params = {**PRESETS[difficulty], **kw}
    return [make_document(start_id + i, rng, **params) for i in range(n_docs)]


def save_jsonl(docs: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")


def load_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-docs", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--difficulty", default="hard", choices=list(PRESETS))
    ap.add_argument("--out", type=Path, default=Path("data/synthetic.jsonl"))
    a = ap.parse_args()
    ds = make_dataset(a.n_docs, a.seed, difficulty=a.difficulty)
    save_jsonl(ds, a.out)
    print(f"wrote {len(ds)} docs, {sum(len(d['pages']) for d in ds)} pages -> {a.out}")
