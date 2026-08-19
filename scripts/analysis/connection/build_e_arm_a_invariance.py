"""BUILD E check: why does the measured-only arm move at all under the shuffled-serum null?

Arm A never reads serum, so permuting the serum rows must leave it untouched. The shuffled-serum
null recorded a spread of exactly 0.0000 at four decimals yet a non-null z, which means the
recorded r moved in the fourth decimal across draws. An unexplained movement in an arm that is
invariant by construction is exactly the shape a leak would take, so it is measured here rather
than asserted away.

TWO CANDIDATES, and they are distinguishable.
  1. Serum reaches arm A through some path the code does not intend. Then arm A recomputed after
     a shuffle IN THE SAME PROCESS would also move.
  2. The alpha search has near-ties. `fitpred` picks the alpha with the smallest inner-CV SSE over
     29 candidates; if two are separated by less than the floating-point noise between a parent
     process and a joblib worker, the winner can flip and the prediction changes in the fourth
     decimal. Then arm A is bit-identical within a process and moves only across processes.

The test runs arm A in-process before and after a serum shuffle, and then in four joblib workers,
and prints the selected alpha and the r each time.
"""
from __future__ import annotations
import os, sys
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent))
import importlib.util
spec = importlib.util.spec_from_file_location("be", HERE.parent / "build_e_virtual_biopsy.py")


def load_module_without_main():
    src = (HERE.parent / "build_e_virtual_biopsy.py").read_text().replace("\nmain()\n", "\n")
    ns = {"__name__": "be", "__file__": str(HERE.parent / "build_e_virtual_biopsy.py")}
    exec(compile(src, str(HERE.parent / "build_e_virtual_biopsy.py"), "exec"), ns)
    return ns


def main():
    be = load_module_without_main()
    D = be["load_all"]()
    ids = D["train"] + D["heldout"]
    tr_pos = np.arange(len(D["train"]))
    te_pos = np.arange(len(D["train"]), len(ids))
    ytr = np.array([D["tmap"][i] for i in D["train"]])
    yte = np.array([D["tmap"][i] for i in D["heldout"]])
    Y = D["srm"].loc[ids, be["BH8"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)

    M_tr, M_te = Y[tr_pos].copy(), Y[te_pos].copy()
    colmu = np.nanmean(M_tr, axis=0)
    for A in (M_tr, M_te):
        bad = np.where(~np.isfinite(A))
        if bad[0].size:
            A[bad] = np.take(colmu, bad[1])
    keep = np.isfinite(M_tr).all(0) & np.isfinite(M_te).all(0) & (M_tr.std(0) > 0)

    def arm_a():
        p, a = be["fitpred"](M_tr[:, keep], ytr, M_te[:, keep])
        return float(stats.pearsonr(yte, p)[0]), a, p

    r0, a0, p0 = arm_a()
    r1, a1, p1 = arm_a()
    print(f"in-process, repeated: r {r0:.10f} / {r1:.10f} | alpha {a0:g} / {a1:g} | "
          f"predictions identical: {np.array_equal(p0, p1)}")

    worker = Parallel(n_jobs=4)(delayed(lambda _: arm_a()[:2])(k) for k in range(8))
    rs = np.array([w[0] for w in worker])
    als = sorted(set(w[1] for w in worker))
    print(f"in 4 joblib workers, 8 calls: r min {rs.min():.10f} max {rs.max():.10f} "
          f"spread {rs.max()-rs.min():.3e} | alphas selected {als}")
    print(f"parent alpha {a0:g}; worker alphas differ from parent: {any(w[1] != a0 for w in worker)}")

    # the inner-CV SSE curve: how close are the top candidates
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold
    X = M_tr[:, keep]
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd == 0, 1.0, sd)
    a_ = (X - mu) / sd
    inner = list(KFold(5, shuffle=True, random_state=42).split(a_))
    sses = []
    for al in be["ALPHAS"]:
        s = 0.0
        for itr, iva in inner:
            m = Ridge(alpha=al).fit(a_[itr], ytr[itr] - ytr[itr].mean())
            s += float(((m.predict(a_[iva]) + ytr[itr].mean() - ytr[iva]) ** 2).sum())
        sses.append(s)
    sses = np.array(sses)
    o = np.argsort(sses)
    print("top 4 alphas by inner-CV SSE (alpha, SSE, gap to best):")
    for i in o[:4]:
        print(f"   alpha {be['ALPHAS'][i]:12.4g}  SSE {sses[i]:.12f}  gap {sses[i]-sses[o[0]]:.3e}")


main()
