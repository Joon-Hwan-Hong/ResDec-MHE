"""Apply the explicitly requested six-supplement reduction through native Word guards."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/audit"))
import apply_biological_story_20261005 as writer

writer.WORK = ROOT / ".scratchpad/supplement_cap6_20261005"
writer.BASELINE = "314f136bc5d6eb7a5817bab6b256c9d1490d0fb3e58b6e28490ac31930535a13"

if __name__ == "__main__":
    writer.main()
