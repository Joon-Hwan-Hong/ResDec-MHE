"""Pre-D28 vs post-D28 numeric concordance of the SEA-AD LOCO layer (Task A4).

Analysis only: CPU, no model, no GPU, no re-run. Both output sets are already on
disk. This is the LOCO analogue of the occlusion old-vs-new comparison (which
reported base Spearman exactly 1.0000, residual 0.916-0.992, composite
0.920-0.996, top-ranked cell type unchanged everywhere).

Inputs (verified to exist before any computation):
  post-D28: outputs/replication/seaad/whole_model/loco/<REGION>/loco_per_celltype.json
  pre-D28 : outputs/replication/seaad/whole_model/loco_pre_d28_backup/<REGION>/loco_per_celltype.json

Schema (verified, not assumed): top level = {"per_cell_type": [...], "provenance": {...}}.
Each per_cell_type entry carries a "cell_type" name plus SIX scalar score fields
spanning the three LOCO targets declared in provenance["targets"] =
["residual", "base", "true_composite"]:

  residual       -> delta_r2_vs_canonical        , residual_delta_spearman
  base           -> base_delta_r2                , base_delta_spearman
  true_composite -> true_composite_delta_r2      , true_composite_delta_spearman

Ranking convention is taken from the producer script itself
(scripts/resdec_mhe/interpretability/run_loco_zero_out.py:776,
``df.sort_values("delta_r2_vs_canonical")`` ascending), so the top-ranked cell
type is the MOST NEGATIVE delta, i.e. the cell type whose removal degrades the
score most. The opposite extreme (argmax) is also reported because on SEA-AD the
zero-shot deltas are predominantly positive and a single convention would hide
half the picture.

Cell types are aligned BY NAME, never by independently sorting the two vectors.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path("/host/milan/tank/Joon/proj_ml_snrna")
POST_ROOT = REPO / "outputs/replication/seaad/whole_model/loco"
PRE_ROOT = REPO / "outputs/replication/seaad/whole_model/loco_pre_d28_backup"
FILENAME = "loco_per_celltype.json"

REGIONS = ["AnG", "ITG", "STG", "MTG", "MEC", "LEC", "HIP"]

# (target label, delta-R2 field, delta-Spearman field)
TARGET_FIELDS = [
    ("residual", "delta_r2_vs_canonical", "residual_delta_spearman"),
    ("base", "base_delta_r2", "base_delta_spearman"),
    ("true_composite", "true_composite_delta_r2", "true_composite_delta_spearman"),
]


def verify_inputs() -> None:
    """Hard-fail before any computation if a single expected file is absent."""
    missing = []
    for region in REGIONS:
        for root in (POST_ROOT, PRE_ROOT):
            path = root / region / FILENAME
            if not path.is_file():
                missing.append(str(path))
    if missing:
        raise SystemExit("STOP: missing input file(s):\n  " + "\n  ".join(missing))


def load(root: Path, region: str) -> dict:
    return json.loads((root / region / FILENAME).read_text())


def score_map(doc: dict, field: str) -> dict[str, float]:
    """Cell-type name -> scalar score. Fails loudly on a schema surprise."""
    out: dict[str, float] = {}
    for entry in doc["per_cell_type"]:
        if "cell_type" not in entry:
            raise SystemExit("STOP: per_cell_type entry has no 'cell_type' key")
        if field not in entry:
            raise SystemExit(f"STOP: per_cell_type entry has no '{field}' key")
        name = entry["cell_type"]
        if name in out:
            raise SystemExit(f"STOP: duplicate cell_type '{name}'")
        out[name] = float(entry[field])
    return out


def extreme(names: list[str], vals: np.ndarray, how: str) -> tuple[str, float]:
    """Name + value of the min ('top' = biggest degradation) or max entry."""
    finite = np.isfinite(vals)
    if not finite.any():
        return ("<all non-finite>", float("nan"))
    masked = np.where(finite, vals, np.inf if how == "min" else -np.inf)
    idx = int(np.argmin(masked) if how == "min" else np.argmax(masked))
    return (names[idx], float(vals[idx]))


def main() -> None:
    verify_inputs()
    print("INPUTS VERIFIED: 14/14 files present "
          f"({len(REGIONS)} regions x post-D28 + pre-D28)\n")

    stops: list[str] = []
    rows: list[dict] = []

    for region in REGIONS:
        post = load(POST_ROOT, region)
        pre = load(PRE_ROOT, region)

        pre_prov, post_prov = pre["provenance"], post["provenance"]
        print("=" * 96)
        print(f"REGION {region}")
        print(f"  n_cell_types      pre={pre_prov.get('n_cell_types')}  post={post_prov.get('n_cell_types')}")
        print(f"  n_folds           pre={pre_prov.get('n_folds')}  post={post_prov.get('n_folds')}")
        print(f"  git_commit        pre={pre_prov.get('git_commit', '')[:10]}  post={post_prov.get('git_commit', '')[:10]}")
        print(f"  targets           pre={pre_prov.get('targets')}  post={post_prov.get('targets')}")
        print(f"  canonical_mean_r2 pre={pre_prov.get('canonical_mean_r2'):+.6f}  "
              f"post={post_prov.get('canonical_mean_r2'):+.6f}  "
              f"(delta {post_prov.get('canonical_mean_r2') - pre_prov.get('canonical_mean_r2'):+.6f})")

        # Cell-type roster agreement (alignment is BY NAME, so the rosters must match).
        pre_names = [e["cell_type"] for e in pre["per_cell_type"]]
        post_names = [e["cell_type"] for e in post["per_cell_type"]]
        shared = sorted(set(pre_names) & set(post_names))
        only_pre = sorted(set(pre_names) - set(post_names))
        only_post = sorted(set(post_names) - set(pre_names))
        print(f"  roster            pre={len(pre_names)} post={len(post_names)} "
              f"shared={len(shared)} only_pre={only_pre} only_post={only_post}")
        if only_pre or only_post:
            stops.append(f"{region}: cell-type roster differs between pre and post")

        print(f"  {'target':<15} {'metric':<14} {'spearman':>10} {'p':>10} "
              f"{'nonfin_pre':>10} {'nonfin_post':>11}  top-CT (min delta) pre -> post")
        for target, r2_field, sp_field in TARGET_FIELDS:
            for metric, field in (("delta_r2", r2_field), ("delta_spearman", sp_field)):
                pre_map = score_map(pre, field)
                post_map = score_map(post, field)
                names = [n for n in shared]
                v_pre = np.array([pre_map[n] for n in names], dtype=float)
                v_post = np.array([post_map[n] for n in names], dtype=float)

                nonfin_pre = int((~np.isfinite(v_pre)).sum())
                nonfin_post = int((~np.isfinite(v_post)).sum())

                both_finite = np.isfinite(v_pre) & np.isfinite(v_post)
                if both_finite.sum() < 2:
                    rho, pval = float("nan"), float("nan")
                else:
                    rho, pval = spearmanr(v_pre[both_finite], v_post[both_finite])
                    rho, pval = float(rho), float(pval)

                top_pre, tv_pre = extreme(names, v_pre, "min")
                top_post, tv_post = extreme(names, v_post, "min")
                bot_pre, bv_pre = extreme(names, v_pre, "max")
                bot_post, bv_post = extreme(names, v_post, "max")
                changed_min = top_pre != top_post
                changed_max = bot_pre != bot_post

                flag = "  CHANGED" if changed_min else ""
                arrow = f"{top_pre} ({tv_pre:+.4g}) -> {top_post} ({tv_post:+.4g}){flag}"
                print(f"  {target:<15} {metric:<14} {rho:>10.4f} {pval:>10.3g} "
                      f"{nonfin_pre:>10} {nonfin_post:>11}  {arrow}")

                if not np.isfinite(rho):
                    stops.append(
                        f"{region}/{target}/{metric}: Spearman is NaN "
                        f"(finite pairs = {int(both_finite.sum())})"
                    )
                if nonfin_pre or nonfin_post:
                    stops.append(
                        f"{region}/{target}/{metric}: non-finite values "
                        f"(pre={nonfin_pre}, post={nonfin_post})"
                    )

                rows.append({
                    "region": region, "target": target, "metric": metric,
                    "spearman": rho, "p": pval,
                    "n_pairs": int(both_finite.sum()),
                    "nonfinite_pre": nonfin_pre, "nonfinite_post": nonfin_post,
                    "top_min_pre": top_pre, "top_min_post": top_post,
                    "top_min_val_pre": tv_pre, "top_min_val_post": tv_post,
                    "top_min_changed": changed_min,
                    "top_max_pre": bot_pre, "top_max_post": bot_post,
                    "top_max_val_pre": bv_pre, "top_max_val_post": bv_post,
                    "top_max_changed": changed_max,
                })
        print()

    # ---- Compact matrix: Spearman by region x (target, metric) ----
    print("=" * 96)
    print("SPEARMAN MATRIX (pre-D28 vs post-D28, aligned by cell-type name)\n")
    combos = [(t, m) for t, _, _ in TARGET_FIELDS for m in ("delta_r2", "delta_spearman")]
    header = f"{'region':<8}" + "".join(f"{t[:9]}/{m[6:11]:<8}" for t, m in combos)
    print(header)
    for region in REGIONS:
        line = f"{region:<8}"
        for t, m in combos:
            r = next(x for x in rows if x["region"] == region and x["target"] == t and x["metric"] == m)
            line += f"{r['spearman']:>17.4f}"
        print(line)

    print("\nPER-COMBO RANGE ACROSS THE 7 REGIONS")
    for t, m in combos:
        vals = [r["spearman"] for r in rows if r["target"] == t and r["metric"] == m]
        print(f"  {t:<15} {m:<15} min={min(vals):.4f}  median={float(np.median(vals)):.4f}  max={max(vals):.4f}")

    print("\nTOP-RANKED CELL TYPE CHANGES (rank = most negative delta, the producer's sort order)")
    any_change = False
    for r in rows:
        if r["top_min_changed"]:
            any_change = True
            print(f"  {r['region']:<5} {r['target']:<15} {r['metric']:<15} "
                  f"{r['top_min_pre']} ({r['top_min_val_pre']:+.4g}) -> "
                  f"{r['top_min_post']} ({r['top_min_val_post']:+.4g})")
    if not any_change:
        print("  none (unchanged in every region x target x metric)")

    print("\nOPPOSITE-EXTREME CELL TYPE CHANGES (argmax delta, reported for completeness)")
    any_change = False
    for r in rows:
        if r["top_max_changed"]:
            any_change = True
            print(f"  {r['region']:<5} {r['target']:<15} {r['metric']:<15} "
                  f"{r['top_max_pre']} ({r['top_max_val_pre']:+.4g}) -> "
                  f"{r['top_max_post']} ({r['top_max_val_post']:+.4g})")
    if not any_change:
        print("  none (unchanged in every region x target x metric)")

    # ---- Dynamic range: a rank correlation on a near-zero-spread field is a
    # ranking of noise, so the spread has to be reported next to the rho. ----
    print("\n" + "=" * 96)
    print("DYNAMIC RANGE OF EACH SCORE FIELD (post-D28 values, across the 31 cell types)\n")
    print(f"{'region':<8}{'target':<16}{'metric':<16}{'min':>12}{'max':>12}{'span':>12}{'median|v|':>12}")
    for region in REGIONS:
        post = load(POST_ROOT, region)
        for target, r2_field, sp_field in TARGET_FIELDS:
            for metric, field in (("delta_r2", r2_field), ("delta_spearman", sp_field)):
                v = np.array(list(score_map(post, field).values()), dtype=float)
                print(f"{region:<8}{target:<16}{metric:<16}{v.min():>12.5g}"
                      f"{v.max():>12.5g}{v.max() - v.min():>12.5g}"
                      f"{float(np.median(np.abs(v))):>12.5g}")

    # ---- Value-level (not rank-level) movement of the base delta_r2 field ----
    print("\n" + "=" * 96)
    print("BASE delta_r2: VALUE-LEVEL MOVEMENT (rho is 1.0000, but are the values identical?)\n")
    print(f"{'region':<8}{'max|post-pre|':>15}{'max rel change':>16}{'bitwise identical':>20}")
    for region in REGIONS:
        pre_v = np.array(list(score_map(load(PRE_ROOT, region), "base_delta_r2").values()))
        post_v = np.array(list(score_map(load(POST_ROOT, region), "base_delta_r2").values()))
        absd = float(np.max(np.abs(post_v - pre_v)))
        rel = float(np.nanmax(np.abs((post_v - pre_v) / np.where(pre_v == 0, np.nan, pre_v))))
        print(f"{region:<8}{absd:>15.4g}{rel:>16.4g}{str(bool(np.array_equal(pre_v, post_v))):>20}")

    # ---- Cross-layer reference: the OCCLUSION comparison recomputed by this
    # same by-name alignment, so the two layers are compared apples-to-apples
    # instead of against recalled numbers. ----
    occ_post = REPO / "outputs/replication/seaad/whole_model/occlusion"
    occ_pre = REPO / "outputs/replication/seaad/whole_model/occlusion_pre_d28_backup"
    print("\n" + "=" * 96)
    print("CROSS-LAYER REFERENCE: OCCLUSION pre-vs-post D28, recomputed with this same code\n")
    print(f"{'region':<8}{'base':>12}{'residual':>12}{'composite':>12}"
          f"   top-CT changed? (base/residual/composite)")
    for region in REGIONS:
        fp_post = occ_post / region / "occlusion_per_ct_importance.json"
        fp_pre = occ_pre / region / "occlusion_per_ct_importance.json"
        if not (fp_post.is_file() and fp_pre.is_file()):
            print(f"{region:<8}  (occlusion file absent, skipped)")
            continue
        dp, dq = json.loads(fp_post.read_text()), json.loads(fp_pre.read_text())
        line, changed = f"{region:<8}", []
        for tgt in ("base", "residual", "composite"):
            # per_ct_importance[tgt] is a LIST positionally aligned to the doc's
            # own "cell_types"; zip each side separately, then align by NAME.
            mp = dict(zip(dp["cell_types"], dp["per_ct_importance"][tgt]))
            mq = dict(zip(dq["cell_types"], dq["per_ct_importance"][tgt]))
            names = sorted(set(mp) & set(mq))
            a = np.array([mq[n] for n in names], float)
            b = np.array([mp[n] for n in names], float)
            rho = float(spearmanr(a, b)[0])
            a_all = np.array([mq[n] for n in dq["cell_types"]], float)
            b_all = np.array([mp[n] for n in dq["cell_types"]], float)
            ident = "=" if np.array_equal(a_all, b_all) else f"~{np.max(np.abs(b_all - a_all)):.1e}"
            line += f"{rho:>8.4f}[{ident}]"
            # occlusion importance = mean|Delta|, so top = MAX
            changed.append("Y" if names[int(np.argmax(a))] != names[int(np.argmax(b))] else "N")
        print(line + "   " + "/".join(changed))

    print("\n" + "=" * 96)
    if stops:
        print("STOP CONDITIONS HIT:")
        for s in stops:
            print("  - " + s)
    else:
        print("STOP CONDITIONS HIT: none "
              "(no missing file, no NaN correlation, no non-finite score)")

    out = REPO / ".scratchpad/loco_d28_concordance.json"
    out.write_text(json.dumps(rows, indent=2))
    print(f"\nrows written to {out}")


if __name__ == "__main__":
    main()
