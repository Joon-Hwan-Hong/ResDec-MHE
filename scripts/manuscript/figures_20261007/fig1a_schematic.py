"""Panel 1A, the model, as HTML/CSS with inline SVG rendered by headless Chrome.

WHY NOT MATPLOTLIB. A schematic is text that must fit inside its box, which matplotlib does not
lay out; a browser does. The palette below is written from style.C so the schematic cannot drift
from the data panels.

RUN: .venv/bin/python scripts/manuscript/figures/fig1a_schematic.py
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import C, OUT, ROOT, load  # noqa: E402

PANELS = OUT / "panels"
# CSS pixels sized to the content, then tripled by the device scale factor so the embedded
# panel is still above 600 dpi at the plate width it occupies.
W, H, SCALE = 1900, 230, 3


def html() -> str:
    cfg = load("docs/manuscript/derived_numbers.json")["configuration"]
    genes = cfg["gene_panel_deployed"]["value"]
    tokens = 5
    arcs = "".join(
        f'<path d="M 14 {12 + i * 17} Q 46 {12 + i * 17} 74 44" fill="none" '
        f'stroke="{C["model"]}" stroke-width="1.6" opacity="{0.35 + 0.13 * (i == 2)}"/>'
        for i in range(tokens))
    boxes = "".join(
        f'<rect x="2" y="{6 + i * 17} " width="12" height="12" rx="2" '
        f'fill="{C["field"] if i != 2 else C["model"]}"/>' for i in range(tokens))
    return f"""
<style>
  :root {{ --model: {C['model']}; --ink: {C['ink']}; --field: {C['field']};
           --null: {C['null']}; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; background: #fff; font: 400 26px/1.25 Helvetica, Arial, sans-serif;
          color: var(--ink); }}
  .band {{ display: flex; align-items: center; gap: 0; height: {H}px; padding: 6px 8px; }}
  .step {{ display: flex; flex-direction: column; align-items: center; gap: 7px; }}
  .box {{ border: 2.5px solid var(--ink); border-radius: 7px; padding: 11px 18px;
          text-align: center; background: #fff; white-space: nowrap; }}
  .box.model {{ border-color: var(--model); color: var(--model); font-weight: 600;
                display: flex; align-items: center; gap: 14px; }}
  .box.out {{ border-color: var(--model); background: var(--model); color: #fff;
              font-weight: 600; }}
  .sub {{ font-size: 21px; color: #5c5c5c; white-space: nowrap; text-align: center; }}
  .sub.model {{ color: var(--model); }}
  .grid {{ display: grid; grid-template-columns: repeat(12, 13px); gap: 2px; }}
  .cell {{ height: 9px; background: var(--field); }}
  .rows {{ display: flex; align-items: center; gap: 7px; }}
  .side {{ font-size: 20px; color: #5c5c5c; writing-mode: vertical-rl;
           transform: rotate(180deg); white-space: nowrap; }}
  .stack {{ display: flex; flex-direction: column; align-items: center; gap: 5px; }}
</style>
<div class="band">

  <div class="step">
    <div class="box">Single nuclei<div class="sub">516 donors</div></div>
  </div>

  <svg class="arrow" width="56" height="20" style="margin:0 15px"><line x1="0" y1="10" x2="42"
    y2="10" stroke="{C['ink']}" stroke-width="2.5"/><polygon points="42,4 54,10 42,16"
    fill="{C['ink']}"/></svg>

  <div class="step">
    <div class="stack">
      <div class="rows">
        <div class="side">31 cell types</div>
        <div class="grid">{'<div class="cell"></div>' * 72}</div>
      </div>
      <div class="sub">{genes:,} genes</div>
    </div>
  </div>

  <svg class="arrow" width="56" height="20" style="margin:0 15px"><line x1="0" y1="10" x2="42"
    y2="10" stroke="{C['ink']}" stroke-width="2.5"/><polygon points="42,4 54,10 42,16"
    fill="{C['ink']}"/></svg>

  <div class="step">
    <div class="box model">
      <svg width="92" height="90" viewBox="0 0 92 90">{arcs}{boxes}
        <circle cx="80" cy="44" r="9" fill="{C['model']}"/></svg>
      <div>Cross-attention encoder
        <div class="sub model">on the tabular residual</div></div>
    </div>
  </div>

  <svg class="arrow" width="56" height="20" style="margin:0 15px"><line x1="0" y1="10" x2="42"
    y2="10" stroke="{C['ink']}" stroke-width="2.5"/><polygon points="42,4 54,10 42,16"
    fill="{C['ink']}"/></svg>

  <div class="step">
    <div class="box out">Predicted cognition</div>
  </div>

</div>
"""


def main() -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    out = PANELS / "fig1a_schematic.png"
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
