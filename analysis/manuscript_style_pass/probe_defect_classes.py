"""Probe the manuscript for the author's 30 defect classes. REPORTS ONLY, never edits.

Each class in `writing-style/joon-hong-editing.md` is named, given a probe that over-fires by
design, and run over every body sentence so the COUNT is measured rather than guessed. A class
with no mechanical probe is marked manual and read by hand; a zero count is a result and is
printed.

RUN: .venv/bin/python analysis/manuscript_style_pass/probe_defect_classes.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT / "scripts/manuscript"))
from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"

doc = Docx(DOC)
paras = [(p.index, p.style, p.text.strip()) for p in doc.listing() if p.text.strip()]
assert paras, "listing() returned nothing, so every count below would read as clean"

CAPTION = re.compile(r"^(Figure \d|Supplementary Table \d)")
FRONT = re.compile(r"^(\d Department|The Religious Orders|We thank|J\.H\.H\.|Data collection)")

body = [(i, t) for i, st, t in paras
        if st in ("BodyText", "FirstParagraph") and not CAPTION.match(t) and not FRONT.match(t)]
caps = [(i, t) for i, st, t in paras if CAPTION.match(t)]
heads = [(i, t) for i, st, t in paras if st.startswith("Heading") or st == "Title"]

SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


def sents(pairs):
    out = []
    for i, t in pairs:
        for s in SPLIT.split(t):
            s = s.strip()
            if s:
                out.append((i, s))
    return out


BODY = sents(body)
CAPS = sents(caps)
print(f"body paragraphs {len(body)}  body sentences {len(BODY)}  "
      f"caption paragraphs {len(caps)}  caption sentences {len(CAPS)}  headings {len(heads)}")
print()

PROBES = [
    (1, "restated tail: clause opening so / which is / and it is / meaning that",
     r",\s*(so|which is|and it is|meaning that)\b", "body"),
    (3, "category covering something the data does not hold",
     r"\bcovering\b|\bcomprising\b|\bnamely\b", "body"),
    (6, "overreaching provenance or access claim",
     r"\bgoverned by\b|\bdata-use\b|\bopenly\b|\bpublic release\b|\brequires a data-use\b", "body"),
    (11, "imaginary reviewer",
     r"\bwould mean\b|\bwould be\b|\bwould give\b|\bcannot reach\b|\ba reader\b|\ba reviewer\b|"
     r"\bat its weakest\b|\bwould compare\b|\bwould reverse\b|\bwould have\b|\bhonest comparator\b|"
     r"\bis the powered form\b|\band as nothing stronger\b|\bwould register\b|\bwould also\b", "body"),
    (12, "history of the work",
     r"\ban earlier\b|\bthis project has\b|\bpreviously\b|\boriginally\b|\binitially\b|"
     r"\bgot wrong\b|\bwas retired\b|\bwere both implemented\b|\bno longer\b|\bearlier attempt\b",
     "body"),
    (14, "analogy phrase as a sentence frame",
     r"\bin a second sense\b|\bdraws the same line\b|\bmakes that concrete\b|"
     r"\bhas no box of its own\b|\bnarrows the distance\b|\bcome apart\b|\brests on\b|"
     r"\bin a sense\b|\bthink of\b|\bis a window\b|\bpaints a picture\b|\bsame line\b", "body"),
    (16, "withholding a number you have",
     r"\bseveral\b|\ba few dozen\b|\ba smaller set\b|\bthe largest\b|\bsome donors\b|"
     r"\bmany donors\b|\bnumerous\b|\ba handful\b|\bvarious\b", "body"),
    (17, "caveat spam as self-defence",
     r"\bwe examined\b|\bstudies examined here\b|\bwe are aware of\b|\bto our knowledge\b|"
     r"\bit is a preprint\b|\bwe found no\b|\bevery source we read\b|\bremains true of\b|"
     r"\bwent unexplained\b|\bthat we found\b", "body"),
    (19, "post-hoc framing dressed as intent",
     r"\bat a granularity that\b|\bat a taxonomic level that\b|\bdesigned to\b|\bwe set out to\b|"
     r"\bwe aimed to\b|\blevel that separates\b", "body"),
    (22, "grant or press-release register",
     r"\bat scale\b|\blandscape\b|\bleverage\b|\bparadigm\b|\bjourney\b|\bunlock\b|"
     r"\bpave the way\b|\bcutting-edge\b|\bnovel insight\b|\bshed light\b|\bholistic\b|"
     r"\bstate-of-the-art\b|\brobustly\b", "any"),
    (26, "false enumeration",
     r"\bA second (approach|design|study|line)\b|\bA third\b|\bTwo designs\b|\bFirstly\b|"
     r"\bSecondly\b|\bThirdly\b|\bthe second approach\b", "body"),
    (27, "unbounded universal",
     r"\beach of these\b|\bevery\b|\ball (of )?(the )?(five|seven|ten|three|four|sixteen)\b|"
     r"\bmostly\b|\balways\b|\bnever\b|\bin all cases\b", "body"),
    (29, "meta-clause naming an evidence relation",
     r"\bcontains an instance\b|\bis an example of\b|\ba case of\b|\brestated for\b|"
     r"\bnonetheless\b|\bit is worth\b|\bit is important to note\b|\bworth stating\b|"
     r"\bworth noting\b|\bis worth asking\b", "body"),
]

for cid, name, rx, scope in PROBES:
    pat = re.compile(rx, re.I)
    pool = BODY + CAPS if scope == "any" else BODY
    hits = [(i, s) for i, s in pool if pat.search(s)]
    print(f"--- class {cid}: {name}  ->  {len(hits)} hit(s)")
    for i, s in hits:
        m = pat.search(s)
        print(f"    [{i:4d}] ...{s[max(0, m.start() - 45):m.end() + 60]}...")
    print()

print("--- class 9: body sentences over 45 words")
long = [(i, s, len(s.split())) for i, s in BODY if len(s.split()) > 45]
print(f"    {len(long)} hit(s)")
for i, s, n in sorted(long, key=lambda r: -r[2]):
    print(f"    [{i:4d}] {n:3d}w  {s[:160]}")
print()

print("--- class 15: citation-bearing sentences, read for whether the next sentence uses them")
CIT = re.compile(r"\([A-Z][^)]*?\d{4}[a-z]?\)")
cits = [(i, s) for i, s in BODY if CIT.search(s)]
print(f"    {len(cits)} citation-bearing sentence(s)")
for i, s in cits:
    print(f"    [{i:4d}] {s[:150]}")
print()

print("--- class 10: every heading, read as someone outside the field")
for i, t in heads:
    print(f"    [{i:4d}] {t}")
print()

print("--- class 20: expansion long-form reuse after first definition")
PAIRS = [
    ("Alzheimer's disease", "AD"),
    ("single-nucleus RNA sequencing", "snRNA-seq"),
    ("Religious Orders Study and Rush Memory and Aging Project", "ROSMAP"),
    ("Seattle Alzheimer's Disease Brain Cell Atlas", "SEA-AD"),
    ("medial ganglionic eminence", "MGE"),
    ("caudal ganglionic eminence", "CGE"),
    ("Gene Ontology", "GO"),
    ("coefficient of determination", "R2"),
    ("principal component", "PC1"),
    ("TAR DNA-binding protein", "TDP-43"),
]
alltext = "\n".join(t for _, t in body)
for long_form, short in PAIRS:
    n_long = len(re.findall(re.escape(long_form), alltext, re.I))
    n_short = len(re.findall(r"\b" + re.escape(short) + r"\b", alltext))
    print(f"    {long_form!r:62s} long {n_long:3d}  short {n_short:3d}")
print()

print("--- class 24: terms glossed once, counted downstream")
TERMS = ["moderation", "moderate", "attribution", "pseudobulk", "in silico ablation",
         "cross-attention", "Splatter", "supercluster", "estimand", "residual",
         "abundance-preserving", "selection premium", "cognitive resilience", "removal",
         "prognostic", "predictive", "product term", "resistance", "quantile matching",
         "shortcut", "calibration", "recalibrat"]
for term in TERMS:
    n = len(re.findall(re.escape(term), alltext, re.I))
    print(f"    {term!r:30s} {n:3d}")
print()

print("--- class 23 / 25: first sentence of each Results and Discussion paragraph, in order")
for i, t in body:
    if i < 14 or i > 77:
        continue
    first = SPLIT.split(t)[0]
    print(f"    [{i:4d}] {first[:145]}")
print()

print("--- class 2 / 18: last sentence of each Introduction and Discussion paragraph")
for i, t in body:
    if not (5 <= i <= 12 or 62 <= i <= 77):
        continue
    last = SPLIT.split(t)[-1]
    print(f"    [{i:4d}] {last[:145]}")
