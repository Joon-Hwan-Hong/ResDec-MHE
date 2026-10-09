"""Apply the reviewed editable-framework figure and bounded source clarifications."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
import apply_biological_story_20261005 as writer

writer.WORK = ROOT / ".scratchpad/figure1_editable_apply_20261005"
writer.BASELINE = "a08e8f79ab22716c0238441c9358c65c9fc96b30892d5631a44610a8e7a0da00"

if __name__ == "__main__":
    writer.main()
