# Ante-mortem producers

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
