"""Aggregate >=2 TabPFN A/B arm_metrics.json into a single comparison.

Emits ``outputs/tabpfn3_ab/ab_comparison.json`` plus a short markdown table:
per-arm composite and standalone R2/RMSE, the V3-minus-V2_6 delta, and whether
each delta EXCEEDS the noise floor (the pre-registered "real difference" test).

The "real difference" test
--------------------------
The noise floor (``outputs/verify_repro_2.6/noise_floor.json``) records how far a
faithful TabPFN-2.6 re-run drifts from the documented headline on the SAME
metric. We take the run-to-run reproduction wobble as the threshold:
  - composite: ``composite_reproduced.abs_delta_vs_headline_mean_0.4436``
  - standalone: ``tabpfn_standalone_reproduced.abs_delta_vs_headline_mean_0.3994``
A V3-minus-V2_6 mean-of-folds R2 delta counts as a REAL difference only if its
magnitude exceeds the corresponding floor. With a single reproduction run this
floor is a one-sided point estimate of the noise, not a calibrated interval; it
is the conservative, pre-registered bar agreed for this A/B and is reported as
such.

The optional archived headline (``--archived-headline``, a
``best_vs_tabpfn_summary.json``) is recorded for context only; it does not enter
the threshold test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# Metric keys compared per arm. mean_of_folds is the headline statistic (matches
# the canonical R2=0.4436 definition); pooled is reported alongside.
_METRICS = ["mean_of_folds_r2", "mean_of_folds_rmse", "pooled_r2", "pooled_rmse"]


def _load_arm(path: Path) -> dict:
    """Load one arm_metrics.json, keyed for the comparison."""
    d = json.loads(path.read_text())
    arm = d.get("arm", {})
    return {
        "path": str(path),
        "model_version": arm.get("model_version"),
        "top_k": arm.get("top_k"),
        "feature_set": arm.get("feature_set"),
        "composite": d.get("composite", {}),
        "standalone": d.get("standalone_tabpfn", {}),
        "ckpt": d.get("ckpt", {}),
        "provenance": d.get("provenance", {}),
    }


def _floor_from_noise(noise: dict) -> dict:
    """Extract the composite/standalone reproduction floors from noise_floor.json."""
    comp = noise.get("composite_reproduced", {}) or {}
    standalone = noise.get("tabpfn_standalone_reproduced", {}) or {}
    return {
        "composite_mean_of_folds_r2": comp.get(
            "abs_delta_vs_headline_mean_0.4436"
        ),
        "standalone_mean_of_folds_r2": standalone.get(
            "abs_delta_vs_headline_mean_0.3994"
        ),
    }


def _fmt(x) -> str:
    """Format a metric for the markdown table.

    Floats render with a sign and 4 decimals; None renders as ``n/a``.
    """
    if x is None:
        return "n/a"
    return f"{x:+.4f}" if isinstance(x, float) else str(x)


def _md_table(arms: list[dict], block: str) -> str:
    """Render one markdown metrics table for ``composite`` or ``standalone``."""
    lines = [
        f"### {block} metrics",
        "",
        "| arm | model | top_k | mean-folds R2 | mean-folds RMSE | pooled R2 | pooled RMSE |",
        "|-----|-------|-------|---------------|-----------------|-----------|-------------|",
    ]
    for a in arms:
        m = a[block]
        label = f"{a['model_version']}_k{a['top_k']}"
        lines.append(
            f"| {label} | {a['model_version']} | {a['top_k']} | "
            f"{_fmt(m.get('mean_of_folds_r2'))} | {_fmt(m.get('mean_of_folds_rmse'))} | "
            f"{_fmt(m.get('pooled_r2'))} | {_fmt(m.get('pooled_rmse'))} |"
        )
    return "\n".join(lines)


# Provenance keys that MUST match across a V2_6/V3 pair for a same-statistic
# comparison to be valid (identical inputs assumption).
_PROVENANCE_KEYS = ("precomputed_dir", "splits_path", "top_k_dir", "seed")


def _warn_provenance_divergence(v26: dict, v3: dict) -> None:
    """Warn (do not crash) if the paired arms' recorded inputs differ.

    A same-statistic V3-minus-V2_6 comparison assumes identical inputs. If the
    recorded precomputed / splits / top-k / seed provenance differs between the
    two arms, the delta mixes an input change with the model-version change, so
    we print a loud warning pointing at the exact diverging fields.
    """
    p26 = v26.get("provenance") or {}
    p3 = v3.get("provenance") or {}
    diffs = []
    for key in _PROVENANCE_KEYS:
        a = p26.get(key)
        b = p3.get(key)
        if a != b:
            diffs.append(f"{key}: V2_6={a!r} vs V3={b!r}")
    if diffs:
        corner = f"top_k={v3.get('top_k')}/feature_set={v3.get('feature_set')}"
        print(
            f"WARNING: provenance MISMATCH for the {corner} pair; the "
            "V3-minus-V2_6 delta assumes identical inputs but these differ:\n  "
            + "\n  ".join(diffs),
            flush=True,
        )


def _pair_deltas(arms: list[dict], floor: dict) -> list[dict]:
    """Compute V3-minus-V2_6 deltas within each matched top_k, vs the floor.

    Pairs arms by (top_k, feature_set); within a pair, delta = V3 - V2_6 for
    each metric. The exceeds_floor flag applies only to the mean-of-folds R2
    metric (the pre-registered statistic), comparing |delta| against the
    matching reproduction floor.
    """
    by_corner: dict[tuple, dict[str, dict]] = {}
    for a in arms:
        corner = (a["top_k"], a["feature_set"])
        by_corner.setdefault(corner, {})[a["model_version"]] = a

    deltas: list[dict] = []
    for (top_k, feature_set), versions in sorted(
        by_corner.items(), key=lambda kv: (kv[0][0] or 0, str(kv[0][1]))
    ):
        if "V2_6" not in versions or "V3" not in versions:
            deltas.append({
                "top_k": top_k, "feature_set": feature_set,
                "note": (
                    "incomplete pair: need both V2_6 and V3 arms at this corner; "
                    f"have {sorted(versions)}"
                ),
            })
            continue
        v26 = versions["V2_6"]
        v3 = versions["V3"]
        _warn_provenance_divergence(v26, v3)
        entry: dict = {"top_k": top_k, "feature_set": feature_set}
        for block, floor_key in (
            ("composite", "composite_mean_of_folds_r2"),
            ("standalone", "standalone_mean_of_folds_r2"),
        ):
            block_deltas: dict = {}
            for k in _METRICS:
                a = v3[block].get(k)
                b = v26[block].get(k)
                block_deltas[k] = (
                    float(a - b) if a is not None and b is not None else None
                )
            f = floor.get(floor_key)
            d_r2 = block_deltas.get("mean_of_folds_r2")
            if d_r2 is not None and f is not None:
                exceeds = bool(abs(d_r2) > f)
            else:
                exceeds = None
            entry[block] = {
                "delta_v3_minus_v2_6": block_deltas,
                "noise_floor_mean_of_folds_r2": f,
                "abs_delta_mean_of_folds_r2": (
                    abs(d_r2) if d_r2 is not None else None
                ),
                "exceeds_noise_floor": exceeds,
            }
        deltas.append(entry)
    return deltas


def _md_deltas(deltas: list[dict]) -> str:
    """Render the V3-minus-V2_6 delta + real-difference verdict table."""
    lines = [
        "### V3 minus V2_6 (mean-of-folds R2) vs noise floor",
        "",
        "| corner | block | dR2 (V3-V2_6) | |dR2| | noise floor | real difference? |",
        "|--------|-------|---------------|-------|-------------|------------------|",
    ]
    for d in deltas:
        corner = f"k{d.get('top_k')}/{d.get('feature_set')}"
        if "note" in d:
            lines.append(f"| {corner} | - | - | - | - | {d['note']} |")
            continue
        for block in ("composite", "standalone"):
            b = d[block]
            dr2 = b["delta_v3_minus_v2_6"].get("mean_of_folds_r2")
            adr2 = b["abs_delta_mean_of_folds_r2"]
            fl = b["noise_floor_mean_of_folds_r2"]
            ex = b["exceeds_noise_floor"]
            verdict = "n/a" if ex is None else ("YES" if ex else "no")
            lines.append(
                f"| {corner} | {block} | {_fmt(dr2)} | "
                f"{_fmt(adr2)} | {_fmt(fl)} | {verdict} |"
            )
    return "\n".join(lines)


def main(args: argparse.Namespace) -> None:
    arm_paths = [Path(p) for p in args.arm_metrics]
    if len(arm_paths) < 2:
        raise SystemExit("Need >=2 arm_metrics.json paths to compare.")
    arms = [_load_arm(p) for p in arm_paths]

    noise_path = Path(args.noise_floor)
    if noise_path.is_file():
        noise = json.loads(noise_path.read_text())
        floor = _floor_from_noise(noise)
        noise_present = True
    else:
        noise = {}
        floor = {
            "composite_mean_of_folds_r2": None,
            "standalone_mean_of_folds_r2": None,
        }
        noise_present = False

    archived = None
    if args.archived_headline:
        ap = Path(args.archived_headline)
        if ap.is_file():
            archived = {"path": str(ap), "summary": json.loads(ap.read_text())}

    deltas = _pair_deltas(arms, floor)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "real_difference_test": (
            "A V3-minus-V2_6 mean-of-folds R2 delta is a REAL difference iff "
            "|delta| exceeds the TabPFN-2.6 reproduction floor on the same "
            "metric (one reproduction run; conservative pre-registered bar)."
        ),
        "noise_floor": {
            "present": noise_present,
            "path": str(noise_path),
            "floors_used": floor,
        },
        "arms": arms,
        "pairwise_deltas": deltas,
        "archived_headline": archived,
    }
    out_path.write_text(json.dumps(result, indent=2))

    md_lines = [
        "# TabPFN-2.6 vs v3 A/B comparison",
        "",
        result["real_difference_test"],
        "",
        f"Noise floor: {'present' if noise_present else 'MISSING (deltas reported, verdict n/a)'} "
        f"({noise_path})",
        "",
        _md_table(arms, "composite"),
        "",
        _md_table(arms, "standalone"),
        "",
        _md_deltas(deltas),
        "",
    ]
    md_text = "\n".join(md_lines)
    if args.markdown_out:
        Path(args.markdown_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown_out).write_text(md_text)

    print(f"Wrote {out_path}")
    if args.markdown_out:
        print(f"Wrote {args.markdown_out}")
    print()
    print(md_text)


if __name__ == "__main__":
    REPO_ROOT = Path(__file__).resolve().parents[3]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "arm_metrics", nargs="+",
        help="Two or more arm_metrics.json paths (one per arm).",
    )
    p.add_argument(
        "--noise-floor",
        default=str(REPO_ROOT / "outputs/verify_repro_2.6/noise_floor.json"),
        help="noise_floor.json for the real-difference threshold (read-only).",
    )
    p.add_argument(
        "--archived-headline",
        default=None,
        help="Optional archived best_vs_tabpfn_summary.json (context only).",
    )
    p.add_argument(
        "--out",
        default=str(REPO_ROOT / "outputs/tabpfn3_ab/ab_comparison.json"),
        help="Output comparison JSON path.",
    )
    p.add_argument(
        "--markdown-out",
        default=str(REPO_ROOT / "outputs/tabpfn3_ab/ab_comparison.md"),
        help="Output markdown table path (set empty to skip).",
    )
    main(p.parse_args())
