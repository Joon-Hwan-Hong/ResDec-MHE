"""Panel 6A, when each measurement was taken, as inline SVG rendered by headless Chrome.

WHAT IT HAS TO DISSOLVE. Every other figure in this paper measures expression at autopsy. Figure 6
relates blood drawn while the donor was alive to a residual that is only defined once the brain has
been examined, and it relates the same draw to the cognitive slope over the visits that follow it.
Those are two different spans from one origin, and a reader cannot recover them from the panels.

No interval is drawn to scale and none is printed here. The draw-to-death medians belong in the
caption, where a number can carry its group and its n.

RUN: .venv/bin/python scripts/manuscript/figures/fig6a_timeline.py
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
W, H, SCALE = 1900, 270, 3

AXIS_Y = 92
DRAW_X, DEATH_X, AUTOPSY_X = 210, 1180, 1330
VISITS = tuple(range(310, DEATH_X - 40, 108))


def html() -> str:
    dots = "".join(f'<circle cx="{x}" cy="{AXIS_Y}" r="7" fill="{C["field"]}"/>' for x in VISITS)
    span = (f'<path d="M {DRAW_X} {AXIS_Y + 46} L {DRAW_X} {AXIS_Y + 62} L {DEATH_X} '
            f'{AXIS_Y + 62} L {DEATH_X} {AXIS_Y + 46}" fill="none" stroke="{C["ink"]}" '
            f'stroke-width="2.4"/>')
    return f"""
<style>
  body {{ margin: 0; background: #fff; font: 400 24px/1.25 Helvetica, Arial, sans-serif;
          color: {C['ink']}; }}
</style>
<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <line x1="120" y1="{AXIS_Y}" x2="{AUTOPSY_X + 90}" y2="{AXIS_Y}" stroke="{C['ink']}"
    stroke-width="2.6"/>
  <polygon points="{AUTOPSY_X + 90},{AXIS_Y - 8} {AUTOPSY_X + 116},{AXIS_Y}
    {AUTOPSY_X + 90},{AXIS_Y + 8}" fill="{C['ink']}"/>

  {dots}
  <circle cx="{DRAW_X}" cy="{AXIS_Y}" r="12" fill="{C['ink']}"/>
  <text x="{DRAW_X}" y="{AXIS_Y - 30}" font-size="25" fill="{C['ink']}" text-anchor="middle"
    font-weight="600">blood draw</text>
  <text x="{(VISITS[0] + VISITS[-1]) // 2}" y="{AXIS_Y - 30}" font-size="23" fill="{C['field']}"
    text-anchor="middle">annual cognitive visits</text>

  <line x1="{DEATH_X}" y1="{AXIS_Y - 16}" x2="{DEATH_X}" y2="{AXIS_Y + 16}" stroke="{C['ink']}"
    stroke-width="2.6"/>
  <text x="{DEATH_X}" y="{AXIS_Y - 30}" font-size="25" fill="{C['ink']}" text-anchor="middle"
    font-weight="600">death</text>

  <circle cx="{AUTOPSY_X}" cy="{AXIS_Y}" r="11" fill="#fff" stroke="{C['ink']}"
    stroke-width="3.4"/>
  <text x="{AUTOPSY_X + 24}" y="{AXIS_Y - 30}" font-size="25" fill="{C['ink']}"
    font-weight="600">autopsy</text>

  {span}
  <text x="{(DRAW_X + DEATH_X) // 2}" y="{AXIS_Y + 92}" font-size="23" fill="{C['ink']}"
    text-anchor="middle">slope of the cognitive composite over these visits</text>

  <line x1="{AUTOPSY_X}" y1="{AXIS_Y + 22}" x2="{AUTOPSY_X}" y2="{AXIS_Y + 62}"
    stroke="{C['ink']}" stroke-width="2.4"/>
  <text x="{AUTOPSY_X + 24}" y="{AXIS_Y + 70}" font-size="23" fill="{C['ink']}">expression and
    pathology</text>
  <text x="{AUTOPSY_X + 24}" y="{AXIS_Y + 100}" font-size="23" fill="{C['ink']}">give cognitive
    resilience</text>
</svg>
"""


def main() -> None:
    PANELS.mkdir(parents=True, exist_ok=True)
    out = PANELS / "fig6a_timeline.png"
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
