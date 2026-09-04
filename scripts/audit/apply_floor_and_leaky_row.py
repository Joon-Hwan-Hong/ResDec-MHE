"""Two residuals a sweep caught after the serum fix looked complete.

RESIDUAL ONE: THE LEAKY VALUE SURVIVED IN THE LEDGER. Moving the serum figure to 0.3897 changed the
prose and `number_sources.json`, and 0.3878 stayed live anyway. It does not enter through the
sources file; it enters through the derived provenance index, line 200 of
`docs/results/2026-08-24-results-provenance-index.md`, which reads

    | Blood arms vs residual | serum **+0.3878** (`metabolon_final.json:train_only_QC.r`) > ...

and propagates through `provenance_index_verification.json` into `number_ledger.json`. Because the
sources file overrides by number TOKEN, renaming the token to 0.3897 added a row rather than
displacing one. The ledger therefore still certifies 0.3878 against the artifact whose producer says
DO NOT REUSE, so any future sentence carrying that value would pass the gate. The row is repointed
at the leakage-free run, which is the upstream fix; editing the ledger alone would be undone by the
next rebuild.

RESIDUAL TWO: THE SEA-AD TRANSFER P IS A FLOOR AND THE RESULTS READ IT AS A MEASUREMENT.
`efficacy_transport/base/report.json` stores `spearman_p` at 0.0004997501249375312, which is exactly
1/2001, beside `n_perm: 2000`. The Results say the base and full models transferred "both at p
0.0005", which reads as two arms agreeing on a measured value. What it means is that no draw of two
thousand reached either observed value. The manuscript already handles the other floor it quotes
correctly, at "p 0.0196, the smallest value fifty shuffles can give", so this follows that sentence.

The same file's `zero_shot_r2_p` is 0.0009995, two draws rather than none, so the floor is a
property of these two arms and not of the null.

RUN: .venv/bin/python scripts/audit/apply_floor_and_leaky_row.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/manuscript"))

from docx_lib import Docx, _text  # noqa: E402

DOC = ROOT / "docs/manuscript/manuscript.docx"
RIS = ROOT / "docs/manuscript/references.ris"
SOURCES = ROOT / "docs/manuscript/number_sources.json"
LEDGER = ROOT / "docs/manuscript/number_ledger.json"
INDEX = ROOT / "docs/results/2026-08-24-results-provenance-index.md"

OLD_ROW = ("| Blood arms vs residual | serum **+0.3878** "
           "(`metabolon_final.json:train_only_QC.r`) > lipid +0.2393 > oxy +0.1916 > plasma "
           "+0.1242, the last three DERIVED from their own arm artifacts | "
           "`OUT/canonical/modalities_snapshot/metabolon_final.json` | `SCRIPTS/connection/` | "
           "EXP-147..152 | 1.4b |")
NEW_ROW = ("| Blood arms vs residual | serum **+0.3897** "
           "(`serum_heldout_corrected.json:metabolon\\|corrected.r`) > lipid +0.2393 > oxy +0.1916 "
           "> plasma +0.1242, all four from the LEAKAGE-FREE run. The superseded "
           "`metabolon_final.json:train_only_QC.r` gave +0.3878 on the same 1,565 features and the "
           "same 253/194 split; its producer carries an imputation leak and must not be cited | "
           "`OUT/canonical/modalities_snapshot/serum_heldout_corrected.json` | "
           "`SCRIPTS/connection/modalities/serum_heldout_corrected.py` | EXP-147..152, D542 | "
           "1.4b |")

FLOOR_NOTE = ("permutation p for the transfer, at the 1 in 2001 floor of a 2000-draw null, so no "
              "draw reached the observed value")


def main() -> None:
    was = {p: p.read_bytes() for p in (SOURCES, LEDGER, RIS, INDEX)}

    idx = INDEX.read_text()
    if OLD_ROW not in idx:
        raise RuntimeError("the provenance-index row does not match; it has been edited since")
    INDEX.write_text(idx.replace(OLD_ROW, NEW_ROW))
    print("  provenance index row repointed at the leakage-free run")

    src = json.loads(SOURCES.read_text())
    e = src.get("0.0005")
    if e is None:
        src["0.0005"] = {
            "artifact": "outputs/replication/seaad/efficacy_transport/base/report.json",
            "key": ["brackets", "raw", "permutation_null", "spearman_p"],
            "note": FLOOR_NOTE,
        }
    else:
        e["note"] = FLOOR_NOTE
    SOURCES.write_text(json.dumps(src, indent=1, ensure_ascii=False) + "\n")

    try:
        # THE LEDGER READS A CACHE, NOT THE INDEX. `build_number_ledger.py` consumes
        # `provenance_index_verification.json`, which `verify_provenance_index.py` writes from the
        # index doc. Editing the index and rebuilding the ledger leaves the cache stale, which is
        # why the first attempt at this fix reported 0.3878 still live.
        v = subprocess.run([sys.executable, str(ROOT / "scripts/audit/verify_provenance_index.py")],
                           capture_output=True, text=True, cwd=ROOT)
        if v.returncode != 0:
            raise RuntimeError(f"the provenance verification failed:\n{v.stdout[-1500:]}\n{v.stderr[-800:]}")
        for line in v.stdout.strip().splitlines()[-6:]:
            print("  " + line.strip())

        r = subprocess.run([sys.executable, str(ROOT / "scripts/manuscript/build_number_ledger.py"),
                            "--write"], capture_output=True, text=True, cwd=ROOT)
        if r.returncode != 0:
            raise RuntimeError(f"the ledger rebuild failed:\n{r.stdout[-1500:]}")

        led = json.loads(LEDGER.read_text())
        if "0.3878" in led:
            raise RuntimeError(f"0.3878 still in the ledger: {led['0.3878']}")
        print("  0.3878 no longer certifies against anything")

        doc = Docx(DOC)
        hits = [i for i, p in enumerate(doc.paras)
                if "A model trained on ROSMAP was applied unchanged to SEA-AD" in _text(p)]
        if len(hits) != 1:
            raise RuntimeError(f"the transfer paragraph matched {len(hits)} times")
        doc.edit(hits[0], "both at p 0.0005 (",
                 "both at p 0.0005, the smallest value two thousand shuffles can give (")
        print(f"  [{hits[0]:3d}] the transfer p is named as the floor it is")
        doc.save()
    except Exception:
        for p, b in was.items():
            p.write_bytes(b)
        print("  refused; sources, ledger, references.ris and the index restored")
        raise
    print(f"[SAVED] {DOC.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
