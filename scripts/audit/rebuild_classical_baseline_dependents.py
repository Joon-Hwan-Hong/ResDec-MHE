#!/usr/bin/env python
"""Rebuild every artifact that consumes the fifteen classical reference rows, from a new per-fold CSV.

Writes only under ``--out-dir``; the stored artifacts, the manuscript, the ledger and the workbook are
read, never written. Each artifact is rebuilt by its own producer:

- ``seed_variation_wilcoxon_all_baselines.json``: ``build_seed_variation_wilcoxon_panel.build_panel``
  with its classical loader pointed at the new CSV (TabPFN, neural and ResDec-MHE inputs unchanged).
  The two keys the stored file carries beyond the producer's output (the fold-win distribution over
  the 110 comparisons and the note on combining seeds) have no producer; they are recomputed from the
  new panel and the note is carried over verbatim.
- ``baseline_fdr_correction.json``: ``run_baseline_fdr_correction.py`` CLI on the new panel.
- ``baseline_panel_under_selection.json``: that script's ``main`` with its PANEL/OUT constants
  pointed at the new panel and the output folder.
- ``paper_baseline_table.csv`` (the source of ``tables/baseline_table.csv`` and Table S7):
  ``make_baseline_table.py`` CLI with ``--classical-csv`` set to the new CSV.
- ``derived_numbers.json``: a copy of the stored file whose ``composition_only_baselines`` block is
  recomputed by ``derive_manuscript_numbers.composition_only_baselines`` over the new table; no other
  block reads the classical rows.

Then ``change_list.json`` / ``change_list.md``: every ledger token bound to these artifacts with its
stored and rebuilt value, and every Table S7 classical cell (4 dp, as the workbook shows it).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / ".venv/bin/python"
INTERP = ROOT / "outputs/canonical/interpretability"
STORED = {
    "panel": INTERP / "seed_variation_wilcoxon_all_baselines.json",
    "fdr": INTERP / "baseline_fdr_correction.json",
    "under_selection": INTERP / "baseline_panel_under_selection.json",
    "table": ROOT / "tables/baseline_table.csv",
    "derived": ROOT / "docs/manuscript/derived_numbers.json",
}
MODEL_ORDER = ["Ridge", "ElasticNet", "RandomForest", "XGBoost", "PLS"]
SET_ORDER = ["C", "A", "A+C+E"]


def merge_parts(parts_dir: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in sorted(parts_dir.glob("*.csv"))], ignore_index=True)
    df["_m"] = df["model"].map(MODEL_ORDER.index)
    df["_s"] = df["feature_set"].map(SET_ORDER.index)
    df = df.sort_values(["_m", "_s", "fold"]).drop(columns=["_m", "_s"]).reset_index(drop=True)
    dup = df.duplicated(["model", "feature_set", "fold"])
    if dup.any() or len(df) != 75:
        raise RuntimeError(f"expected 75 unique (model, set, fold) rows, got {len(df)} ({dup.sum()} dup)")
    df.to_csv(out_csv, index=False)
    return df


def build_panel(new_csv: Path, out: Path) -> dict:
    sys.path.insert(0, str(ROOT / "scripts/resdec_mhe/interpretability"))
    import build_seed_variation_wilcoxon_panel as W

    stage = out.parent / "_stage_root"
    (stage / "outputs/pipeline").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(new_csv, stage / "outputs/pipeline/baseline_results_classical.csv")
    orig = W._load_classical_per_fold
    W._load_classical_per_fold = lambda _root: orig(stage)
    try:
        panel = W.build_panel(root=ROOT)
    finally:
        W._load_classical_per_fold = orig
    stored = json.loads(STORED["panel"].read_text())
    wins = [v["n_wins_of_5"] for b in panel["per_baseline"].values() for v in b["per_seed"].values()]
    panel["fold_win_distribution_across_110_comparisons"] = {
        f"won_{w}_of_5": wins.count(w) for w in sorted(set(wins), reverse=True)}
    panel["note_on_combining_seeds"] = stored["note_on_combining_seeds"]
    out.write_text(json.dumps(panel, indent=2))
    return panel


def build_fdr(panel_path: Path, out_dir: Path) -> dict:
    subprocess.run([str(PY), str(ROOT / "scripts/resdec_mhe/interpretability/run_baseline_fdr_correction.py"),
                    "--in-path", str(panel_path), "--out-dir", str(out_dir)], check=True, cwd=ROOT)
    return json.loads((out_dir / "baseline_fdr_correction.json").read_text())


def build_under_selection(panel_path: Path, out_dir: Path) -> dict:
    sys.path.insert(0, str(ROOT / "scripts/audit"))
    import baseline_panel_under_selection as U

    U.PANEL, U.OUT = panel_path, out_dir / "baseline_panel_under_selection.json"
    argv = sys.argv
    sys.argv = [argv[0]]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            U.main()
    finally:
        sys.argv = argv
    return json.loads(U.OUT.read_text())


def build_table(classical_csv: Path, out_dir: Path) -> pd.DataFrame:
    subprocess.run([str(PY), str(ROOT / "scripts/resdec_mhe/interpretability/make_baseline_table.py"),
                    "--canonical-dir", "outputs/canonical/p5_canonical_seed42",
                    "--ablation-root", "outputs/canonical", "--baselines-root", "outputs/baselines",
                    "--classical-csv", str(classical_csv), "--tabpfn-dir", "data/canonical",
                    "--out-dir", str(out_dir)], check=True, cwd=ROOT,
                   env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
    return pd.read_csv(out_dir / "paper_baseline_table.csv")


def build_derived(table_csv: Path, out: Path) -> dict:
    sys.path.insert(0, str(ROOT / "scripts/manuscript"))
    import derive_manuscript_numbers as D

    stage = out.parent / "_stage_root"
    (stage / "tables").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(table_csv, stage / "tables/baseline_table.csv")
    root = D.ROOT
    D.ROOT = stage
    try:
        block = D.composition_only_baselines()
    finally:
        D.ROOT = root
    derived = json.loads(STORED["derived"].read_text())
    derived["composition_only_baselines"] = block
    out.write_text(json.dumps(derived, indent=1) + "\n")
    return derived


def _get(blob, key):
    for k in key:
        blob = blob[k]
    return blob


def change_list(new: dict[str, Path], out_dir: Path) -> None:
    ledger = json.loads((ROOT / "docs/manuscript/number_sources.json").read_text())
    by_artifact = {str(p.relative_to(ROOT)): name for name, p in STORED.items()}
    tokens = []
    for tok, v in ledger.items():
        if not isinstance(v, dict) or v.get("artifact") not in by_artifact:
            continue
        name = by_artifact[v["artifact"]]
        if name in ("table",):
            continue
        key = v.get("key")
        if name == "derived" and (not key or key[0] != "composition_only_baselines"):
            continue
        old = _get(json.loads(STORED[name].read_text()), key)
        newv = _get(json.loads(new[name].read_text()), key)
        tokens.append({"token": tok, "artifact": v["artifact"], "key": key, "note": v.get("note"),
                       "stored": old, "rebuilt": newv,
                       "changes": not (isinstance(old, (int, float)) and isinstance(newv, (int, float))
                                       and np.isclose(old, newv, rtol=0, atol=5e-5)) and old != newv})
    t_old = pd.read_csv(STORED["table"]).set_index("model")
    t_new = pd.read_csv(new["table"]).set_index("model")
    cells = []
    cols = {"r2_mean": "Mean R2", "r2_std": "R2 SD", "r2_sem": "R2 SEM", "mae_mean": "Mean absolute error"}
    for m in t_old.index:
        if t_old.loc[m, "source_path"] != "outputs/pipeline/baseline_results_classical.csv":
            continue
        for c, label in cols.items():
            o, n = round(float(t_old.loc[m, c]), 4), round(float(t_new.loc[m, c]), 4)
            cells.append({"row": m, "column": label, "stored": o, "rebuilt": n, "changes": o != n})
    others = [m for m in t_old.index if t_old.loc[m, "source_path"]
              != "outputs/pipeline/baseline_results_classical.csv"]
    unchanged_other = all(np.isclose(t_old.loc[m, "r2_mean"], t_new.loc[m, "r2_mean"], equal_nan=True)
                          for m in others)
    payload = {"ledger_tokens": tokens, "table_s7_classical_cells": cells,
               "table_s7_non_classical_rows_unchanged": bool(unchanged_other)}
    (out_dir / "change_list.json").write_text(json.dumps(payload, indent=1, default=float))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--parts-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args(argv)
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    csv516 = out / "baseline_results_classical_516.csv"
    merge_parts(a.parts_dir, csv516)
    new = {"panel": out / "seed_variation_wilcoxon_all_baselines.json",
           "fdr": out / "baseline_fdr_correction.json",
           "under_selection": out / "baseline_panel_under_selection.json",
           "table": out / "paper_baseline_table.csv",
           "derived": out / "derived_numbers.json"}
    build_panel(csv516, new["panel"])
    build_fdr(new["panel"], out)
    build_under_selection(new["panel"], out)
    build_table(csv516, out)
    build_derived(new["table"], new["derived"])
    change_list(new, out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
