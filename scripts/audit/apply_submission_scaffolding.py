"""Build the submission scaffolding, writing what is knowable and marking what is not.

WHAT WAS MISSING. The document ran Title, Abstract, Introduction with no author block, and ended
with no declarations of any kind. Searching the whole manuscript for "Funding", "Competing
interests", "Author contributions", "Ethics", "Affiliation", "Acknowledg" and "Consent" returned
zero hits for every one. Data and code availability was the exception and is already thorough, as a
Methods subsection carrying every Synapse accession, so it is left where it is.

WHAT IS WRITTEN IN FULL. The ethics statement, because the cohorts' arrangements are documented and
consistent across their published record: both studies are approved by an Institutional Review
Board of Rush University Medical Center, and every participant signs an informed consent, a
repository consent permitting reuse, and an Anatomic Gift Act for brain donation. This study
analysed existing data and enrolled nobody, which is the material fact for a reviewer. The
acknowledgements name the participants, the Rush Alzheimer's Disease Center, the AD Knowledge
Portal and the Allen Institute, all of which follow from the availability section already written.

WHAT IS MARKED RATHER THAN GUESSED. The author list, the affiliations, the funding, the competing
interests and the contribution roles are facts only the authors hold. Each is a yellow-highlighted
placeholder naming exactly what is needed, matching the convention the repository URL already uses.
Writing a plausible author list or a blanket "no competing interests" would be fabricating a
declaration, which is the one thing scaffolding must never do.

STYLE. PAR-1 refuses a paragraph of one or two sentences, because an argument paragraph that
short is an orphaned assertion. A declaration is legitimately one sentence, so review.py now scopes
PAR-1 past the five back-matter sections by name, the same way it already scopes YAS-2 to Results.
BlockText was the wrong escape hatch: prose_units reserves it for display equations and joins the
prose either side of it, so a declaration set that way is measured as part of its neighbour.

PLACEMENT. The author block sits between the title and the Abstract. The declarations sit after the
Methods and before the Supplementary Tables, which is where most journals expect them and where
they do not interrupt the argument.

RUN: .venv/bin/python scripts/audit/apply_submission_scaffolding.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

MARK = "TO BE SUPPLIED"

FRONT = [
    ("Author", f"Author list {MARK}: every author's full name in submission order, with a "
               f"superscript key to the affiliations below and the corresponding author marked."),
    ("BodyText", f"Affiliations {MARK}: one numbered line per institution, and the corresponding "
                 f"author's postal address, electronic mail address and ORCID."),
]

BACK = [
    ("Heading1", "Ethics"),
    ("BodyText",
     "The Religious Orders Study and the Rush Memory and Aging Project were approved by an "
     "Institutional Review Board of Rush University Medical Center. Every participant signed an "
     "informed consent, a repository consent permitting their data to be used in later studies, "
     "and an Anatomic Gift Act agreeing to brain donation at death. The Seattle Alzheimer's "
     "Disease Brain Cell Atlas data analysed here are a public release and were used under the "
     "terms of that release. This study analysed existing data and specimens and enrolled no "
     "participants of its own."),
    ("Heading1", "Acknowledgements"),
    ("BodyText",
     "We thank the participants of the Religious Orders Study and the Rush Memory and Aging "
     "Project, and the staff of the Rush Alzheimer's Disease Center. Data were distributed "
     "through the AD Knowledge Portal, and the Seattle Alzheimer's Disease Brain Cell Atlas is a "
     "public release of the Allen Institute for Brain Science."),
    ("Heading1", "Author contributions"),
    ("BodyText", f"Author contributions {MARK}: the contribution roles each author takes, in the "
                 f"taxonomy the target journal uses, and confirmation that every listed author "
                 f"has read and approved the submitted version."),
    ("Heading1", "Funding"),
    ("BodyText", f"Funding {MARK}: the award numbers supporting this work and supporting the "
                 f"cohort studies whose data it analyses, with the statement each funder requires "
                 f"and any role a funder had in the work."),
    ("Heading1", "Competing interests"),
    ("BodyText", f"Competing interests {MARK}: each author's declaration, which no other person "
                 f"can make on their behalf."),
]


def main() -> None:
    doc = Docx(DOC)
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]

    title = next(i for i, p in enumerate(doc.paras)
                 if raws[i].startswith("Cognitive resilience to Alzheimer"))
    supp = next(i for i, r in enumerate(raws) if r.strip() == "Supplementary Tables")
    print(f"  title at {title}, Supplementary Tables heading at {supp}")

    at = title
    for style, text in FRONT:
        at = doc.add_paragraph(style, text, after=at)
        print(f"  para {at:>4}: {style:<9} {text[:56]}...")

    # BACK goes before the Supplementary heading, which has shifted by the front insertions.
    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    at = next(i for i, r in enumerate(raws) if r.strip() == "Supplementary Tables") - 1
    for style, text in BACK:
        at = doc.add_paragraph(style, text, after=at)
        print(f"  para {at:>4}: {style:<9} {text[:56]}...")

    raws = ["".join(t.text or "" for t in q.iter(W + "t")) for q in doc.paras]
    marked = 0
    for i, r in enumerate(raws):
        if MARK in r:
            doc.format_span(i, MARK, highlight="yellow")
            marked += 1
    print(f"  {marked} placeholders highlighted, matching the repository URL's convention")

    was_ris = RIS.read_bytes()
    try:
        doc.save()
    except Exception:
        RIS.write_bytes(was_ris)
        print("  refused; references.ris restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
