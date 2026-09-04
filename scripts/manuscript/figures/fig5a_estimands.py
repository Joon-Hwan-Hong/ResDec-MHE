"""Panel 5A, the two estimands, as HTML/CSS with inline SVG rendered by headless Chrome.

WHAT IT HAS TO DISSOLVE. Figures 3 and 4 rank cell types by how much the prediction needs them.
Figure 5 ranks cell types by how much they change the slope from pathology to cognition. A reader
who meets the second ranking after the first expects the two to agree, and they answer different
questions from different inputs: the first never sees pathology at all. The footer under each half
names the variables that enter it, which is the shortest statement of the difference.

Blue is the model, as everywhere else. The moderation half carries no entity hue because no model
is fitted in it; its two slopes separate by weight and dash, so the panel survives greyscale.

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
    strike = ""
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
  .cap {{ font-size: 21px; color: #5c5c5c; white-space: nowrap; }}
  .stack {{ display: flex; flex-direction: column; align-items: center; gap: 6px; }}
</style>
<div class="band">

  <div class="half">
    <div class="title">Which cell types the prediction needs</div>
    <div class="body">
      <div class="stack">
        <svg width="92" height="92">{rows}{strike}</svg>
        <div class="cap">one cell type held out</div>
      </div>
      <svg width="50" height="18"><line x1="0" y1="9" x2="36" y2="9" stroke="{C['ink']}"
        stroke-width="2.4"/><polygon points="36,3 48,9 36,15" fill="{C['ink']}"/></svg>
      <div class="box">model</div>
      <svg width="50" height="18"><line x1="0" y1="9" x2="36" y2="9" stroke="{C['ink']}"
        stroke-width="2.4"/><polygon points="36,3 48,9 36,15" fill="{C['ink']}"/></svg>
      <div class="stack">
        <div class="out">cognition</div>
        <div class="cap">loss in accuracy</div>
      </div>
    </div>
    <div class="foot">expression and cognition</div>
  </div>

  <div class="rule"></div>

  <div class="half">
    <div class="title">Which cell types change what pathology costs</div>
    <div class="body">
      <svg width="620" height="188">
        <line x1="46" y1="14" x2="46" y2="152" stroke="{C['ink']}" stroke-width="2.2"/>
        <line x1="46" y1="152" x2="330" y2="152" stroke="{C['ink']}" stroke-width="2.2"/>
        <line x1="56" y1="30" x2="322" y2="136" stroke="{C['ink']}" stroke-width="3.2"/>
        <line x1="56" y1="30" x2="322" y2="62" stroke="{C['field']}" stroke-width="3.2"
          stroke-dasharray="9 6"/>
        <text x="336" y="144" font-size="22" fill="{C['ink']}">low expression</text>
        <text x="336" y="68" font-size="22" fill="{C['field']}">high expression</text>
        <text x="46" y="178" font-size="23" fill="{C['ink']}">pathology</text>
        <text x="-120" y="24" font-size="23" fill="{C['ink']}"
          transform="rotate(-90)">cognition</text>
      </svg>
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
