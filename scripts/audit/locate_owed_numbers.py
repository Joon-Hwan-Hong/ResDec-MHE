"""Find, for each owed finding, the artifact and key that holds the number it needs.

WHY THIS EXISTS. COV-2 lists claims the manuscript makes without their numbers, because no
artifact key was ever located for them. Locating one by hand costs a search of a nine-gigabyte
tree; locating all sixteen by hand is where the debt has been sitting.

HOW. Each owed number is matched against every numeric leaf in the small JSON artifacts, at the
precision the inventory printed it. A leaf matches when formatting it to that many decimals
reproduces the token, which is the same rule `checks.check_numbers` applies, so a hit here is a
ledger entry that will pass the gate.

RUN: .venv/bin/python scripts/audit/locate_owed_numbers.py [token ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TREES = ["outputs/canonical", "outputs/replication", "outputs/audit_ig_baseline",
         "outputs/monocyte_quant", "outputs/planted"]
MAX_BYTES = 1_200_000

# Token -> (finding, key-name hints). A bare number matched against every numeric leaf returns
# hundreds of coincidences: 0.263 alone hit 951 keys, from an aux_lambda to a squared projection.
# A number is true of SOMETHING, so the key name has to match too.
WANTED = {
    "0.0650": ("1.8 episodic against perceptual speed", ("delta", "diff", "contrast", "gap")),
    "0.0116": ("1.8 its q", ("q", "fdr", "bh")),
    "0.0588": ("3.11 mean transport margin", ("margin", "contribution", "mean")),
    "0.0882": ("3.11 abundance control rho", ("rho", "spearman", "abundance")),
    "0.7452": ("3.11 abundance control p", ("p",)),
    "0.221": ("4.6 minimum specificity p", ("p", "specific")),
    "0.2674": ("5.10 VGF against the removal ordering", ("rho", "spearman", "loco", "vgf")),
    "0.1775": ("5.10 its p", ("p",)),
    "0.9746": ("5.4 inheritance Pearson", ("pearson", "r", "slope", "fit")),
    "0.0048": ("5.4 its p", ("p",)),
    "0.932": ("7.3 glia label purity", ("purity", "glia", "share", "modal")),
    "0.659": ("7.3 neuron label purity", ("purity", "neuron", "share", "modal")),
    "0.8448": ("A.3 roster mean stability", ("stability", "inclusion", "mean", "frequency")),
    "0.00021": ("B.1 saturated delta R2", ("delta", "dr2", "saturat")),
    "0.00067": ("B.1 its spread", ("sd", "std", "spread")),
    "0.976": ("B.3 floor reproduction, ROSMAP", ("spearman", "concordance", "floor", "reproduc")),
    "0.9968": ("B.3 floor reproduction, SEA-AD", ("spearman", "concordance", "floor", "reproduc")),
    "0.0312": ("C.1 paired p", ("p", "paired", "wilcoxon", "sign")),
    "0.0883": ("C.2 PIT statistic", ("pit", "ks", "stat")),
    "0.263": ("C.2 residual against sigma", ("spearman", "rho", "sigma", "resid")),
    "0.000200": ("C.5 Stouffer p", ("stouffer", "combined", "p")),
    "3.54": ("C.5 Stouffer Z", ("stouffer", "combined", "z")),
}

# Superseded trees. Pre-SEA-AD artifacts are archived, not citable, and they produced a third of
# the noise on the first pass.
SKIP = ("__pre_", "__ARCHIVE", "superseded", "/archive/", "/sae/", "_pre_")


def matches(value, token: str) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    digits = len(token.split(".")[1]) if "." in token else 0
    return f"{float(value):.{digits}f}" == token


def hinted(path: list[str], hints: tuple[str, ...]) -> bool:
    """The key name has to look like the quantity, not merely hold the value."""
    joined = " ".join(path).lower()
    return any(h in joined for h in hints)


def walk(node, path, out, tokens):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, path + [str(k)], out, tokens)
    elif isinstance(node, list):
        for i, v in enumerate(node[:400]):
            walk(v, path + [str(i)], out, tokens)
    else:
        for t in tokens:
            if matches(node, t) and hinted(path, WANTED[t][1]):
                out.setdefault(t, []).append(path)


def main(argv: list[str]) -> int:
    tokens = argv or list(WANTED)
    files = [p for tree in TREES
             for p in (ROOT / tree).rglob("*.json")
             if p.is_file() and p.stat().st_size <= MAX_BYTES
             and not any(s in str(p) for s in SKIP)]
    print(f"scanning {len(files)} artifacts for {len(tokens)} tokens")
    found: dict[str, list[tuple[str, list[str]]]] = {}
    for n, p in enumerate(files):
        if n and n % 2000 == 0:
            print(f"  {n} files")
        try:
            blob = json.loads(p.read_text())
        except Exception:
            continue
        hits: dict = {}
        walk(blob, [], hits, tokens)
        for t, paths in hits.items():
            found.setdefault(t, []).extend((str(p.relative_to(ROOT)), k) for k in paths[:4])

    print()
    for t in tokens:
        label = WANTED.get(t, ("", ()))[0]
        hits = found.get(t, [])
        print(f"{t:>10}  {label}")
        if not hits:
            print("            NOT FOUND in any artifact under 1.2 MB")
        for art, key in hits[:6]:
            print(f"            {art}  {key}")
        if len(hits) > 6:
            print(f"            and {len(hits) - 6} more")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
