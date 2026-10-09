"""Composition-only baselines at the DLPFC source's native state resolution.

QUESTION. The five composition-only learners of the extended benchmark read each donor's
proportions over the 31 mapped populations. Does a finer partition, the original DLPFC
resource's own 95 states, carry cognitive information that the 31 populations hide?

WHAT IS SHARED WITH THE STORED BENCHMARK. The learners, scaler, inner grid searches and seeds are
``scripts/analysis/run_baselines.run_fold`` with ``cv_tune=True``, imported, so the only thing
that differs between arms is the feature matrix (and, for the prefrontal-only arms, the donors,
with folds inherited rather than redrawn). Proportions are ``cell_counts / total`` exactly as
``run_baselines.extract_features_c`` computes them.

ARMS.
  deployed31_516   31 mapped proportions, 516 donors: must reproduce the stored feature set C.
  state96_516      95 DLPFC states plus the multiregion-component bin, 516 donors.
  native129_516    95 DLPFC states plus the multiregion resource's 34 subclasses, 516 donors:
                   every nucleus at its own source's native resolution.
  deployed31_405   31 mapped proportions, the 405 prefrontal-only donors.
  state95_405      95 DLPFC states, the same 405 donors.
The expression framework's own per-fold R2 is recomputed from its saved out-of-fold predictions on
all 516 donors (reproducing the reported values) and on the 405.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs/canonical/review_cycle_20261009/sampling/composition"
SPLITS = ROOT / "outputs/splits.json"
SPLITS_405 = ROOT / "data/precomputed_native/dlpfc_only_splits.json"
METADATA = ROOT / "data/metadata_ROSMAP/metadata.csv"
DEPLOYED = ROOT / "data/precomputed"
STATE = ROOT / "data/precomputed_native/rosmap_dlpfc_state_95"
MULTI = ROOT / "data/precomputed_native/xiong_multiregion_subclass_34"
STORED = ROOT / "outputs/pipeline/baseline_results_classical.csv"
NESTED = ROOT / "outputs/audit_nested_v2"
CANON42 = ROOT / "outputs/canonical/p5_canonical_seed42"
MODELS = ["Ridge", "ElasticNet", "PLS", "RandomForest", "XGBoost"]
BIN = "<no native label in this component>"
REPORTED = {"labelled_seed42_fold_mean": 0.4550, "nested_fold_mean": 0.4215,
            "best_expression_only_reference_xgboost_A": 0.3518,
            "best_reference_xgboost_ACE": 0.3584,
            "composition31_best_stored": 0.0367, "composition31_worst_stored": -0.0129}
DECISION_BAR = 0.3518 / 2


def _load(path: Path) -> dict:
    return torch.load(path, weights_only=False)


def features(ids: list[str]) -> dict[str, np.ndarray]:
    d31, s96, n129 = [], [], []
    state_order = multi_order = None
    for sid in ids:
        dep = _load(DEPLOYED / f"{sid}.pt")["cell_counts"].double().numpy()
        st = _load(STATE / f"{sid}.pt")
        mu = _load(MULTI / f"{sid}.pt")
        sc, mc = st["cell_counts"].double().numpy(), mu["cell_counts"].double().numpy()
        if state_order is None:
            state_order, multi_order = list(st["cell_type_order"]), list(mu["cell_type_order"])
            if state_order[-1] != BIN or multi_order[0] != BIN or len(state_order) != 96 \
                    or len(multi_order) != 35:
                raise SystemExit("unexpected native roster layout")
        tot = dep.sum()
        # every nucleus has exactly one native label: a DLPFC state or a multiregion subclass
        if not (sc.sum() == tot and mc.sum() == tot and sc[:95].sum() + mc[1:].sum() == tot
                and sc[95] == mc[1:].sum()):
            raise SystemExit(f"{sid}: native counts do not partition the deployed nuclei")
        d31.append(dep / tot)
        s96.append(sc / tot)
        n129.append(np.concatenate([sc[:95], mc[1:]]) / tot)
    return {"deployed31": np.stack(d31).astype(np.float32),
            "state96": np.stack(s96).astype(np.float32),
            "native129": np.stack(n129).astype(np.float32),
            "state_order": state_order, "multi_order": multi_order}


def run_arm(name: str, X: np.ndarray, y: np.ndarray, ids: list[str], splits: dict) -> list[dict]:
    from scripts.analysis.run_baselines import run_fold

    data = {"C": X, "target": y, "subject_ids": ids}
    rows = []
    for model in MODELS:
        for k, fold in enumerate(splits["folds"]):
            t0 = time.time()
            r = run_fold(model, "C", k, data, fold["train"], fold["val"], cv_tune=True)
            r.update(arm=name, n_features=int(X.shape[1]), n_train=len(fold["train"]),
                     n_val=len(fold["val"]), sec=time.time() - t0)
            rows.append(r)
            print(f"{name} {model} fold {k}: R2 {r['r2']:.4f}", flush=True)
    return rows


def _r2(p: np.ndarray, t: np.ndarray) -> float:
    return float(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())


def framework_fold_r2(keep: set[str] | None) -> dict:
    out = {}
    for tag, run in (("nested_seed21", NESTED / "seed21"), ("nested_seed42", NESTED / "seed42"),
                     ("labelled_seed42", CANON42)):
        per = []
        for k in range(5):
            z = np.load(run / f"fold{k}" / "val_predictions_best.npz", allow_pickle=True)
            sid = np.array([str(s) for s in z["subject_ids"]])
            p, t = np.asarray(z["predictions"], float), np.asarray(z["targets"], float)
            m = np.ones(len(sid), bool) if keep is None else np.isin(sid, list(keep))
            per.append({"fold": k, "n": int(m.sum()), "r2": _r2(p[m], t[m]),
                        "stored_r2": float(z["r2"]) if keep is None else None})
        out[tag] = per
    nested = [r["r2"] for t in ("nested_seed21", "nested_seed42") for r in out[t]]
    out["nested_fold_mean"] = float(np.mean(nested))
    out["labelled_seed42_fold_mean"] = float(np.mean([r["r2"] for r in out["labelled_seed42"]]))
    return out


def summarise(rows: pd.DataFrame) -> dict:
    s = {}
    for arm, g in rows.groupby("arm", sort=False):
        per = {m: {"fold_r2": g[g.model == m].sort_values("fold").r2.tolist(),
                   "fold_mean_r2": float(g[g.model == m].r2.mean()),
                   "best_params": g[g.model == m].sort_values("fold").best_params.tolist()}
               for m in MODELS}
        means = {m: v["fold_mean_r2"] for m, v in per.items()}
        s[arm] = {"n_donors": int(g[g.model == MODELS[0]].n_val.sum()),
                  "n_features": int(g.n_features.iloc[0]), "per_learner": per,
                  "best": max(means.items(), key=lambda kv: kv[1]),
                  "worst": min(means.items(), key=lambda kv: kv[1]),
                  "mean_over_learners": float(np.mean(list(means.values())))}
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    splits = json.loads(SPLITS.read_text())
    splits405 = json.loads(SPLITS_405.read_text())
    ids = list(splits["train_val_pool"])
    meta = pd.read_csv(METADATA).set_index("ROSMAP_IndividualID")["cogn_global"]
    if meta.reindex(ids).isna().any():
        raise SystemExit("cogn_global missing for a pool donor")
    y = meta.reindex(ids).to_numpy(np.float32)
    F = features(ids)
    keep405 = set(splits405["train_val_pool"])
    i405 = [i for i, s in enumerate(ids) if s in keep405]
    ids405 = [ids[i] for i in i405]
    if len(ids405) != 405:
        raise SystemExit(f"{len(ids405)} prefrontal-only donors, expected 405")
    if np.abs(F["state96"][i405, 95]).max() != 0:
        raise SystemExit("a prefrontal-only donor carries multiregion nuclei")

    rows = []
    rows += run_arm("deployed31_516", F["deployed31"], y, ids, splits)
    rows += run_arm("state96_516", F["state96"], y, ids, splits)
    rows += run_arm("native129_516", F["native129"], y, ids, splits)
    rows += run_arm("deployed31_405", F["deployed31"][i405], y[i405], ids405, splits405)
    rows += run_arm("state95_405", F["state96"][i405, :95], y[i405], ids405, splits405)
    df = pd.DataFrame(rows)
    df.to_csv(out / "per_fold_r2.csv", index=False)

    stored = pd.read_csv(STORED)
    stored = stored[stored.feature_set == "C"]
    rep = []
    for m in MODELS:
        a = stored[stored.model == m].sort_values("fold").r2.to_numpy()
        b = df[(df.arm == "deployed31_516") & (df.model == m)].sort_values("fold").r2.to_numpy()
        rep.append({"model": m, "stored": a.tolist(), "rerun": b.tolist(),
                    "max_abs_diff": float(np.max(np.abs(a - b))),
                    "stored_mean": float(a.mean()), "rerun_mean": float(b.mean())})

    summ = summarise(df)
    native_best = max(summ[a]["best"][1] for a in ("state96_516", "native129_516", "state95_405"))
    payload = {
        "producer": str(Path(__file__).relative_to(ROOT)),
        "produced_at": datetime.now(tz=timezone.utc).isoformat(),
        "estimand": "per learner, mean over the five frozen validation folds of sklearn r2_score",
        "learners": MODELS, "inner_tuning": "run_baselines.run_fold(cv_tune=True)",
        "seeds": {"RandomForest": 42, "XGBoost": 42, "note": "one fixed configuration, as stored"},
        "fold_sizes_516": [len(f["val"]) for f in splits["folds"]],
        "fold_sizes_405": [len(f["val"]) for f in splits405["folds"]],
        "donor_components": {"dlpfc_only": 405, "both": 40, "multiregion_only": 71},
        "state_roster": F["state_order"], "multiregion_roster": F["multi_order"],
        "reproduction_of_stored_feature_set_C": rep,
        "arms": summ,
        "framework_516": framework_fold_r2(None),
        "framework_405": framework_fold_r2(keep405),
        "reported_comparators": REPORTED,
        "decision_bar_half_expression_reference": DECISION_BAR,
        "best_native_arm_fold_mean_r2": native_best,
        "native_reaches_decision_bar": bool(native_best >= DECISION_BAR),
    }
    (out / "composition_native.json").write_text(json.dumps(payload, indent=2, default=float))
    print(json.dumps({a: {"best": v["best"], "worst": v["worst"]} for a, v in summ.items()},
                     indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
