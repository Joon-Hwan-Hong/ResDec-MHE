"""Is the MMSE arm's per-cell-type ordering DIFFERENT, or merely NOISY?

D468 found panel_cts_mmse30_lv's ordering is far less floor-reproduced (+0.53) than the other
eight arms (+0.82 to +0.94). Two explanations were left open: a genuinely different phenotype,
or a training-dynamics artifact from the unstandardised 7.2024-sd target.

They make OPPOSITE predictions about the cross-arm structure, and that costs nothing to test:

  DIFFERENT  -> MMSE's observed ordering is internally coherent but points somewhere else. It
                should still correlate strongly with SOMETHING (its own floors, or a subset of
                arms), and the eight others should agree tightly with each other.
  NOISY      -> MMSE's observed ordering correlates weakly with everything, including the
                floors that share its own marginal structure.

Also reports WHERE the divergence sits: if it concentrates in the low-scoring tail it is the
part of the ranking least able to support any claim anyway.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))
from src.analysis.whole_model.transport_concordance import gradient_per_ct_scores

TRIOS = {
    "raw_cognition": "outputs/canonical/interpretability/whole_model/gradient_trio/rosmap",
    "gpath_only": "outputs/canonical/cogn_residual/gpath_only/interpretability/gradient_trio",
    "multi_axis": "outputs/canonical/cogn_residual/multi_axis/interpretability/gradient_trio",
    "copath_all": "outputs/canonical/cogn_residual/copath_all/interpretability/gradient_trio",
    "tdp_st4": "outputs/canonical/cogn_residual/copath_axis_tdp_st4/interpretability/gradient_trio",
    "arteriol": "outputs/canonical/cogn_residual/copath_axis_arteriol_scler/interpretability/gradient_trio",
    "caa_4gp": "outputs/canonical/cogn_residual/copath_axis_caa_4gp/interpretability/gradient_trio",
    "cvda_4gp2": "outputs/canonical/cogn_residual/copath_axis_cvda_4gp2/interpretability/gradient_trio",
    "MMSE": "outputs/canonical/cogn_residual/panel_cts_mmse30_lv/interpretability/gradient_trio",
}
ARM = {"obs": "captum_ig", "gene": "captum_ig_shuffle_gene_axis",
       "marg": "captum_ig_shuffle_marginal_matched"}


def scores(rel, arm):
    p = ROOT / rel / ARM[arm] / "composite_attribution_summary.json"
    return gradient_per_ct_scores(json.loads(p.read_text()))


obs, floors = {}, {}
for k, rel in TRIOS.items():
    obs[k] = scores(rel, "obs")
    floors[k] = {a: scores(rel, a) for a in ("gene", "marg")}
cts = sorted(obs["raw_cognition"])
vec = lambda d: np.array([d[c] for c in cts])

names = list(TRIOS)
print("PAIRWISE SPEARMAN BETWEEN THE ARMS' OBSERVED ORDERINGS")
print("        " + "".join(f"{n[:8]:>9}" for n in names))
M = np.zeros((len(names), len(names)))
for i, a in enumerate(names):
    row = ""
    for j, b in enumerate(names):
        M[i, j] = spearmanr(vec(obs[a]), vec(obs[b])).statistic
        row += f"{M[i,j]:>9.2f}"
    print(f"{a[:8]:<8}{row}")

off = ~np.eye(len(names), dtype=bool)
print("\nMEAN AGREEMENT WITH THE OTHER EIGHT ARMS")
for i, a in enumerate(names):
    m = M[i][off[i]].mean()
    print(f"  {a:<15}{m:>+7.3f}")

print("\nOBSERVED vs ITS OWN FLOORS, and vs the OTHER arms' floors")
print(f"{'arm':<15}{'own gene':>10}{'own marg':>10}{'other floors (mean)':>22}")
for a in names:
    og = spearmanr(vec(obs[a]), vec(floors[a]['gene'])).statistic
    om = spearmanr(vec(obs[a]), vec(floors[a]['marg'])).statistic
    others = [spearmanr(vec(obs[a]), vec(floors[b][k])).statistic
              for b in names if b != a for k in ("gene", "marg")]
    print(f"{a:<15}{og:>+10.3f}{om:>+10.3f}{np.mean(others):>+22.3f}")

print("\nWHERE MMSE DIVERGES: rank of each cell type, observed vs its marginal-matched floor")
o = vec(obs["MMSE"]); f = vec(floors["MMSE"]["marg"])
ro = len(cts) - 1 - np.argsort(np.argsort(o))
rf = len(cts) - 1 - np.argsort(np.argsort(f))
d = ro - rf
order = np.argsort(-np.abs(d))
print(f"{'cell type':<38}{'obs rank':>9}{'floor':>7}{'shift':>7}{'obs score':>12}")
for i in order[:10]:
    print(f"{cts[i]:<38}{ro[i]+1:>9}{rf[i]+1:>7}{d[i]:>+7}{o[i]:>12.4g}")
lo = o <= np.median(o)
print(f"\nmean |rank shift| in the BOTTOM half by observed score: {np.abs(d)[lo].mean():.2f}")
print(f"mean |rank shift| in the TOP half by observed score:    {np.abs(d)[~lo].mean():.2f}")


# ---------------------------------------------------------------------------
# FOLLOW-UP 1. Is the anomaly in MMSE's OBSERVED ordering, or in its FLOORS?
# All nine arms share the same donors and the same pseudobulk; only the TARGET differs, so
# the floors differ only because the trained models differ. If MMSE's floors are the outliers
# among floors, the anomaly lives in the model rather than in the phenotype's ordering.
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("PAIRWISE SPEARMAN BETWEEN THE ARMS' MARGINAL-MATCHED FLOOR ORDERINGS")
print("        " + "".join(f"{n[:8]:>9}" for n in names))
F = np.zeros((len(names), len(names)))
for i, a in enumerate(names):
    row = ""
    for j, b in enumerate(names):
        F[i, j] = spearmanr(vec(floors[a]['marg']), vec(floors[b]['marg'])).statistic
        row += f"{F[i,j]:>9.2f}"
    print(f"{a[:8]:<8}{row}")
print("\nMEAN FLOOR-vs-FLOOR AGREEMENT WITH THE OTHER EIGHT")
for i, a in enumerate(names):
    print(f"  {a:<15}{F[i][off[i]].mean():>+7.3f}")

# ---------------------------------------------------------------------------
# FOLLOW-UP 2. Does the gap survive dropping the uninformative tail?
# The rank shifts concentrate in cell types whose attribution is ~10x below the leaders and
# which are largely not resident in the sampled tissue. If the deficit is tail noise, the
# floor correlation on the top half should return to the other arms' band.
# ---------------------------------------------------------------------------
print("\n" + "=" * 78)
print("FLOOR CORRELATION RESTRICTED TO THE TOP-K CELL TYPES BY OBSERVED SCORE")
print(f"{'arm':<15}{'all 31':>9}{'top 20':>9}{'top 15':>9}{'top 10':>9}")
for a in names:
    o = vec(obs[a]); f = vec(floors[a]['marg'])
    cells = []
    for K in (31, 20, 15, 10):
        idx = np.argsort(-o)[:K]
        cells.append(f"{spearmanr(o[idx], f[idx]).statistic:>+9.3f}")
    print(f"{a:<15}" + "".join(cells))
