"""np.array_equal between two observed-arm npz outputs."""
import json
import sys
from pathlib import Path

import numpy as np

a, b = Path(sys.argv[1]), Path(sys.argv[2])
da = np.load(a / "per_subject_attribution.npz", allow_pickle=True)
db = np.load(b / "per_subject_attribution.npz", allow_pickle=True)
assert sorted(da.files) == sorted(db.files), (da.files, db.files)
ok = True
for key in sorted(da.files):
    same = np.array_equal(da[key], db[key])
    ok &= same
    print(f"{key:24s} shape={da[key].shape} dtype={da[key].dtype} array_equal={same}")
sa = json.loads((a / "attention_attribution_summary.json").read_text())
sb = json.loads((b / "attention_attribution_summary.json").read_text())
for s in (sa, sb):
    s.pop("provenance", None)
print(f"summary_json_identical={sa == sb}")
print(f"ALL_ARRAYS_EQUAL={bool(ok)}")
