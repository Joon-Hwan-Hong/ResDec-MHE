"""TabFM A/B - Stage 3: compare TabFM vs the fresh V2_6 (both on the identical prep)
per-fold-mean R2 across the 3 targets and each feature-cap arm. Reads
<ab>/v26/{t}_fold{f}.npz (y_v26) and <ab>/tabfm_mf{MF}/{t}_fold{f}.npz (y_tabfm).
Prints a table + writes <ab>/ab_summary.json. Main-venv (numpy + sklearn).
"""
import argparse, json
from pathlib import Path
import numpy as np
from sklearn.metrics import r2_score

DEPLOYED = {"cogn_global": 0.4189, "gpath_only": 0.1875, "multi_axis": 0.1444}
TARGETS = ("cogn_global", "gpath_only", "multi_axis")


def perfold_mean(dirpath: Path, target: str, key: str):
    r2 = []
    for f in range(5):
        p = dirpath / f"{target}_fold{f}.npz"
        if not p.exists():
            return None, None
        d = np.load(p, allow_pickle=True)
        r2.append(float(r2_score(d["y_true"], d[key])))
    return float(np.mean(r2)), [round(x, 4) for x in r2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ab-dir", required=True)
    ap.add_argument("--mfs", nargs="+", type=int, default=[2000, 500])
    args = ap.parse_args()
    ab = Path(args.ab_dir)

    out = {"deployed_v26": DEPLOYED, "v26_fresh": {}, "tabfm": {}}
    header = f"{'target':16s} {'V2_6':>8s}  " + "  ".join(
        f"{'TabFM_mf'+str(mf):>18s}" for mf in args.mfs)
    print(header)
    print("-" * len(header))
    for t in TARGETS:
        v26m, v26pf = perfold_mean(ab / "v26", t, "y_v26")
        out["v26_fresh"][t] = None if v26m is None else round(v26m, 4)
        row = f"{t:16s} {('--' if v26m is None else f'{v26m:.4f}'):>8s}  "
        out["tabfm"][t] = {}
        for mf in args.mfs:
            tm, tpf = perfold_mean(ab / f"tabfm_mf{mf}", t, "y_tabfm")
            if tm is None:
                row += f"{'--':>18s}  "
                continue
            delta = tm - v26m if v26m is not None else float("nan")
            out["tabfm"][t][f"mf{mf}"] = {
                "mean": round(tm, 4), "per_fold": tpf,
                "delta_vs_v26_fresh": round(delta, 4),
            }
            row += f"{tm:>7.4f} ({delta:+.4f})  "
        print(row)

    # Verdict summary: TabFM competitive/better on residuals AND/OR cogn_global?
    verdict = {}
    for mf in args.mfs:
        wins = {t: (out["tabfm"][t].get(f"mf{mf}", {}).get("delta_vs_v26_fresh"))
                for t in TARGETS if out["tabfm"][t].get(f"mf{mf}")}
        verdict[f"mf{mf}"] = {
            "delta_vs_v26": {t: wins[t] for t in wins},
            "beats_v26_on": [t for t, dv in wins.items() if dv is not None and dv > 0],
        }
    out["verdict"] = verdict
    (ab / "ab_summary.json").write_text(json.dumps(out, indent=2))
    print("\nverdict:", json.dumps(verdict, indent=2))
    print("wrote", ab / "ab_summary.json")


if __name__ == "__main__":
    main()
