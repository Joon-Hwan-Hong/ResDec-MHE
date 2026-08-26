"""Mutation probe: point each consumer's source at the unprovenanced Wasserstein
file, confirm it refuses by path, restore, and verify byte-identical."""
from __future__ import annotations

import hashlib
import importlib
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path("/host/milan/tank/Joon/proj_ml_snrna")
sys.path.insert(0, str(ROOT))

BACKUP = Path(__file__).parent / "backup"
BACKUP.mkdir(exist_ok=True)

CASES = [
    (
        ROOT / "scripts/resdec_mhe/resilience_ops/build_supp_table_s6.py",
        '_INTERP / "distributional_resilience" / "wasserstein_per_celltype_pseudobulk.json"',
        '_INTERP / "wasserstein_per_celltype.json"',
        "scripts.resdec_mhe.resilience_ops.build_supp_table_s6",
        lambda m: m._build_importance_global(),
    ),
    (
        ROOT / "scripts/resdec_mhe/resilience_ops/fig_s3_interpretability_panel.py",
        'root / "distributional_resilience/wasserstein_per_celltype_pseudobulk.json"',
        'root / "wasserstein_per_celltype.json"',
        "scripts.resdec_mhe.resilience_ops.fig_s3_interpretability_panel",
        lambda m: m.load_method_scores(m._GLOBAL_ROOT),
    ),
]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


for path, good, bad, modname, call in CASES:
    print("=" * 78)
    print(path.name)
    before = sha(path)
    shutil.copy2(path, BACKUP / path.name)
    text = path.read_text()
    assert text.count(good) == 1, f"expected exactly one occurrence in {path}"
    try:
        path.write_text(text.replace(good, bad))
        for cached in [k for k in sys.modules if k.startswith("scripts.resdec_mhe")]:
            del sys.modules[cached]
        mod = importlib.import_module(modname)
        try:
            call(mod)
            print("  MUTATION DID NOT RAISE -- guard is not wired")
        except Exception as exc:  # noqa: BLE001
            frames = traceback.extract_tb(exc.__traceback__)
            print(f"  raised {type(exc).__module__}.{type(exc).__name__}")
            print(f"  raised from {frames[-1].filename}:{frames[-1].lineno}")
            print(f"  message: {exc}")
    finally:
        shutil.copy2(BACKUP / path.name, path)
    after = sha(path)
    print(f"  sha256 before == after: {before == after}  ({before[:16]})")

print("=" * 78)
print(subprocess.run(["git", "diff", "--stat"], cwd=ROOT, capture_output=True, text=True).stdout)
