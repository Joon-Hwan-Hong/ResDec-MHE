"""Mutation probe harness: apply one textual mutation, run named tests, revert."""
import hashlib, subprocess, sys
from pathlib import Path

def run(path, old, new, tests, label):
    p = Path(path); src = p.read_text()
    before = hashlib.md5(src.encode()).hexdigest()
    assert src.count(old) == 1, f"{label}: anchor count {src.count(old)}"
    p.write_text(src.replace(old, new))
    r = subprocess.run(
        [".venv/bin/python", "-m", "pytest", *tests, "-q", "-n0", "--no-header"],
        capture_output=True, text=True,
        env={**__import__("os").environ,
             "SCIPY_ARRAY_API": "1", "PYTHONPATH": str(Path.cwd()), "OMP_NUM_THREADS": "1"},
    )
    p.write_text(src)
    after = hashlib.md5(p.read_text().encode()).hexdigest()
    tail = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "ERROR")) or "passed" in l or "failed" in l]
    print(f"--- {label}\n    reverted_ok={before==after}\n    " + "\n    ".join(tail[-8:]))
