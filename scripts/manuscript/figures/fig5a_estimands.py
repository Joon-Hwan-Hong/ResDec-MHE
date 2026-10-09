"""Panel 5A: prediction reliance and the mixed-method expression/pathology consensus.

The left arm zeros one cell type's expression at prediction time without retraining. Its model
retains pathology and demographic inputs. The right arm combines four statistical fits across
three estimand classes: partial association, mediation and two interaction tests. That aggregate
does not identify interaction-specific evidence by itself. Panel 5D separately reports the external
interaction-sign comparison.

RUN: .venv/bin/python scripts/manuscript/figures/fig5a_estimands.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, OUT, ROOT  # noqa: E402

PANELS = OUT / "panels"
W, H, SCALE = 1780, 300, 3


def html() -> str:
    rows = "".join(
        f'<rect x="1" y="{4 + i * 17}" width="86" height="12" rx="2" '
        f'fill="{C["field"] if i != 2 else "none"}" '
        f'stroke="{C["ink"] if i == 2 else "none"}" stroke-width="1.6" '
        f'stroke-dasharray="{"5 4" if i == 2 else "none"}"/>'
        for i in range(5))
    zero = f'<text x="44" y="48" text-anchor="middle" font-size="13" fill="{C["ink"]}">0</text>'
    return f"""
<style>
  :root {{ --model: {C['model']}; --ink: {C['ink']}; --field: {C['field']}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #fff; font: 400 25px/1.25 Helvetica, Arial, sans-serif;
          color: var(--ink); }}
  .band {{ display: flex; align-items: stretch; height: {H}px; padding: 8px 10px; gap: 26px; }}
  .half {{ flex: 1; display: flex; flex-direction: column; gap: 8px; }}
  .rule {{ width: 2px; background: #d8d8d8; margin: 2px 0 48px; }}
  .title {{ font-size: 27px; font-weight: 600; }}
  .body {{ flex: 1; display: flex; align-items: center; justify-content: center; gap: 14px; }}
  .foot {{ font-size: 22px; color: #5c5c5c; }}
  .box {{ border: 2.5px solid var(--model); border-radius: 7px; padding: 9px 15px;
          color: var(--model); font-weight: 600; white-space: nowrap; }}
  .out {{ border: 2.5px solid var(--model); border-radius: 7px; padding: 9px 15px;
          background: var(--model); color: #fff; font-weight: 600; white-space: nowrap; }}
  .cap {{ font-size: 20px; color: #5c5c5c; white-space: nowrap; text-align: center; }}
  .stack {{ display: flex; flex-direction: column; align-items: center; gap: 6px; }}
  .methods {{ display: flex; flex-direction: column; gap: 7px; }}
  .method {{ border: 1.8px solid var(--ink); border-radius: 5px; padding: 6px 12px;
             font-size: 22px; text-align: center; white-space: nowrap; }}
  .consensus {{ border: 2.5px solid var(--ink); border-radius: 7px; padding: 10px 16px;
                font-weight: 600; white-space: nowrap; }}
</style>
<div class="band">

  <div class="half">
    <div class="title">Cell-type reliance of the prediction</div>
    <div class="body">
      <div class="stack">
        <svg width="92" height="92">{rows}{zero}</svg>
        <div class="cap">zero one cell type's expression<br>at prediction; no retraining</div>
      </div>
      <svg width="50" height="18"><line x1="0" y1="9" x2="36" y2="9" stroke="{C['ink']}"
        stroke-width="2.4"/><polygon points="36,3 48,9 36,15" fill="{C['ink']}"/></svg>
      <div class="box">model</div>
      <svg width="50" height="18"><line x1="0" y1="9" x2="36" y2="9" stroke="{C['ink']}"
        stroke-width="2.4"/><polygon points="36,3 48,9 36,15" fill="{C['ink']}"/></svg>
      <div class="stack">
        <div class="out">cognition</div>
        <div class="cap">change in accuracy</div>
      </div>
    </div>
    <div class="foot">expression, pathology and demographic inputs</div>
  </div>

  <div class="rule"></div>

  <div class="half">
    <div class="title">Cell-type expression associated with pathology and cognition</div>
    <div class="body">
      <div class="methods">
        <div class="method">partial association</div>
        <div class="method">mediation</div>
        <div class="method">interaction tests (two methods)</div>
      </div>
      <svg width="50" height="18"><line x1="0" y1="9" x2="36" y2="9" stroke="{C['ink']}"
        stroke-width="2.4"/><polygon points="36,3 48,9 36,15" fill="{C['ink']}"/></svg>
      <div class="stack">
        <div class="consensus">consensus</div>
        <div class="cap">rank cell types</div>
      </div>
    </div>
    <div class="foot">expression, pathology and cognition</div>
  </div>

</div>
"""


def main() -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    out = PANELS / "fig5a_estimands.png"
    with tempfile.TemporaryDirectory(dir=ROOT / "outputs") as tmp:
        src = Path(tmp) / "panel.html"
        src.write_text(html())
        cmd = ["google-chrome", "--headless", "--disable-gpu", "--no-sandbox",
               f"--user-data-dir={tmp}/profile", "--hide-scrollbars",
               "--default-background-color=FFFFFFFF",
               f"--force-device-scale-factor={SCALE}",
               f"--window-size={W},{H}", f"--screenshot={out}", f"file://{src}"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if not out.exists():
            raise RuntimeError(f"chrome wrote no file\n{r.stderr[-2000:]}")
    crop(out)
    print(f"  wrote {out.relative_to(ROOT)}  {out.stat().st_size/1e3:.0f} kB "
          f"{Image.open(out).size}")


def crop(path: Path, pad: int = 18) -> None:
    """Trim to the ink. Sizing the CSS box to the content leaves a margin that varies with the
    font actually resolved, so the bounding box is measured rather than assumed."""
    im = Image.open(path).convert("RGB")
    a = np.array(im.convert("L"))
    rows = np.where(a.min(axis=1) < 250)[0]
    cols = np.where(a.min(axis=0) < 250)[0]
    box = (max(0, cols.min() - pad), max(0, rows.min() - pad),
           min(a.shape[1], cols.max() + 1 + pad), min(a.shape[0], rows.max() + 1 + pad))
    im.crop(box).save(path)


if __name__ == "__main__":
    main()
