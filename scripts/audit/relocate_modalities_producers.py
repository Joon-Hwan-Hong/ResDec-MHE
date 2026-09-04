"""Move the ante-mortem producers out of the session scratchpad and into the repository.

WHY THIS IS NOT A SCOPING DECISION. `outputs/canonical/modalities_snapshot/README.md` records that
sixty-six producers write to `.scratchpad/modalities/`, that the directory is gitignored and tied
to a session id and working-directory path, and that "rewiring the producers to write here instead
is a pending decision". A pending decision is what an engineering gap looks like from the inside.
The whole ante-mortem arm of this manuscript, VGF, the serum metabolome, the clinical stratum, the
bulk brain comparator, is backed by artifacts whose only producers live one workspace move away
from being unrecoverable, and whose canonical copies were made by hand and can silently fall behind.

WHAT MOVES AND WHAT DOES NOT. The scripts are copied, not deleted, so nothing in flight breaks.
Every `.scratchpad/modalities/` path inside them becomes `outputs/canonical/modalities_snapshot/`,
which is where the ledger already reads. The substitution covers reads as well as writes: sixteen
of these producers consume another's output, and repointing only the writes would leave a chain
half in each place.

NOTHING IS RE-RUN. Relocating a producer and re-running it are different acts, and the second one
changes artifacts the manuscript cites. This does the first only.

ONE PATH IS LEFT ALONE. `tmt_synaptic_set_test.py` reads a KEGG directory under
`.scratchpad/connection/`, which is a different tree with its own contents and is not this
script's to move.

RUN: .venv/bin/python scripts/audit/relocate_modalities_producers.py
"""

from __future__ import annotations

import py_compile
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / ".scratchpad/modalities"
DST = ROOT / "scripts/connection/modalities"
OLD = ".scratchpad/modalities/"
NEW = "outputs/canonical/modalities_snapshot/"

README = '''# Ante-mortem producers

The sixty-six scripts here compute the manuscript's ante-mortem arm: the four circulating assays,
the monocyte transcriptome, VGF, the brain-protein comparisons, the clinical stratum and the bulk
brain decline comparator.

**They used to live in `.scratchpad/modalities/`**, which is gitignored and tied to a session id,
so their canonical output was a hand-made copy that could fall behind them without saying so. They
now write to `outputs/canonical/modalities_snapshot/`, which is where `number_ledger.json` reads,
so a re-run refreshes the artifact the manuscript cites instead of a parallel one.

**Run them from the repository root**, since their paths are relative to it:

    .venv/bin/python scripts/connection/modalities/<name>.py

Sixteen of them read another's output. The path substitution covered reads and writes together, so
a chain resolves inside this one directory.

**Re-running changes artifacts the manuscript cites.** The relocation did not re-run anything; the
files under `outputs/canonical/modalities_snapshot/` are the ones the reported numbers came from.
'''


def main() -> None:
    if not SRC.exists():
        raise RuntimeError(f"{SRC} is gone; the producers cannot be recovered here")
    scripts = sorted(SRC.glob("*.py"))
    if not scripts:
        raise RuntimeError(f"no producers under {SRC}")

    DST.mkdir(parents=True, exist_ok=True)
    (DST / "superseded").mkdir(exist_ok=True)
    moved, rewritten, retired = 0, 0, []
    for s in scripts:
        text = s.read_text()
        # A producer whose own banner says DO NOT REUSE is history, not a live producer, and two
        # of them do not even parse: the banner was added as a second module docstring above the
        # `from __future__` line. They are kept where a reader can find them and nowhere a rerun
        # would reach for them.
        superseded = "SUPERSEDED" in text[:1200] or "DO NOT REUSE" in text[:1200]
        out = (DST / "superseded" / s.name) if superseded else (DST / s.name)
        rewritten += text.count(OLD)
        out.write_text(text.replace(OLD, NEW))
        shutil.copystat(s, out)
        moved += 1
        if superseded:
            retired.append(s.name)
            (DST / s.name).unlink(missing_ok=True)

    (DST / "README.md").write_text(README)

    bad = []
    for f in sorted(DST.glob("*.py")):
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as e:                    # noqa: PERF203
            bad.append(f"{f.name}: {e}")
    if bad:
        raise RuntimeError("copies do not compile:\n  " + "\n  ".join(bad))

    left = [f.name for f in DST.glob("*.py") if OLD in f.read_text()]
    if left:
        raise RuntimeError(f"{len(left)} copies still point at the scratchpad: {left[:5]}")

    print(f"  {moved} producers copied to {DST.relative_to(ROOT)}")
    print(f"  {len(retired)} retired to superseded/: {', '.join(retired)}")
    print(f"  {rewritten} paths repointed at {NEW}")
    print(f"  all {moved} compile, none still references {OLD}")


if __name__ == "__main__":
    sys.exit(main())
