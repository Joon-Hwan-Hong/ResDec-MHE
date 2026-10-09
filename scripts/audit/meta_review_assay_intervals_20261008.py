"""Fisher-z 95% intervals for the standalone assay correlations displayed in Figure 4C.

Reads the same records the Figure 4 renderer reads and writes one JSON beside its provenance.
The interval is tanh(atanh(r) +/- 1.959964 / sqrt(n - 3)) over the held-out scoring donors.
"""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSAYS = ROOT / "outputs/canonical/modalities_snapshot/serum_heldout_corrected.json"
MONOCYTE = ROOT / "outputs/monocyte_quant/resilience_arm.json"
OUT = ROOT / "outputs/canonical/meta_review_20261008/assay_correlation_intervals.json"
Z = 1.959963984540054


def fisher_interval(r: float, n: int) -> list[float]:
    half = Z / math.sqrt(n - 3)
    return [math.tanh(math.atanh(r) - half), math.tanh(math.atanh(r) + half)]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    assays = json.loads(ASSAYS.read_text())
    mono = json.loads(MONOCYTE.read_text())
    rows = []
    for key, label in (("metabolon", "serum metabolome"), ("baker", "serum lipidome"),
                       ("leiden", "serum oxylipins"), ("somascan", "plasma proteome")):
        rec = assays[f"{key}|corrected"]
        rows.append({"assay": label, "r": rec["r"], "n_scoring": rec["n_heldout"], "n_fitting": rec["n_train"]})
    rows.append({"assay": "monocyte RNA", "r": mono["expression_vs_residual"]["r"],
                 "n_scoring": mono["n_test"], "n_fitting": mono["n_train"]})
    for row in rows:
        row["fisher_95"] = fisher_interval(row["r"], row["n_scoring"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "quantity": "Pearson r between held-out assay prediction and pathology-adjusted cognitive level, with Fisher-z 95% interval",
        "rows": rows,
        "provenance": {"created_utc": datetime.now(timezone.utc).isoformat(),
                       "script": str(Path(__file__).relative_to(ROOT)),
                       "inputs": {str(p.relative_to(ROOT)): sha(p) for p in (ASSAYS, MONOCYTE)}},
    }, indent=1))
    for row in rows:
        print(row["assay"], round(row["r"], 4), row["n_scoring"], [round(x, 4) for x in row["fisher_95"]])


if __name__ == "__main__":
    main()
