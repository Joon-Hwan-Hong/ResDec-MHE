"""Declare which GPU a long run holds, so nothing else steps onto it between its jobs.

WHY A GAUGE IS NOT ENOUGH, MEASURED RATHER THAN ASSUMED. A five-fold run is five processes in a
chain. When one fold exits and the next has not yet allocated, the card reports NO compute process
and a few tens of MiB, which is TRUE and NOT PREDICTIVE. Observed 2026-09-09 15:12:05: fold 1 ended
and fold 2 began in the same second, and a free-card check that landed in that gap returned card 0
as available while an arm was midway through owning it for the next forty minutes. This project has
recorded the same shape twice before, an NFS-blocked trainer releasing and reclaiming while its
gauge read zero.

So a run DECLARES the card it holds, and the declaration is what other work reads.

A RESERVATION IS ONLY AS GOOD AS ITS OWNER. Each file names the PID that made it, and a reservation
whose PID is gone is stale and ignored, so a crashed run cannot hold a card forever. Nothing here
enforces anything: it is a courtesy channel that makes an honest reader safe, and the reader that
matters is the test suite, which now skips rather than crowding a declared card.

THE DIRECTORY IS ON THE SHARED TREE. ``outputs/logs`` is symlinked back to the main checkout from
every worktree, so a reservation made in one worktree is visible from all of them, which is the
whole point: the collision this prevents was between two different pieces of work.

USAGE
-----
    ./py scripts/audit/gpu_reservation.py hold 0 "trajectory arm, five folds"
    ./py scripts/audit/gpu_reservation.py release 0
    ./py scripts/audit/gpu_reservation.py list
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
RESERVATION_DIR = _ROOT / "outputs/logs/gpu_reservations"


def _path(card: int) -> Path:
    return RESERVATION_DIR / f"card{int(card)}.json"


def _pid_alive(pid: int) -> bool:
    return Path(f"/proc/{int(pid)}").exists()


def hold(card: int, note: str, pid: int | None = None) -> Path:
    """Declare that ``pid`` (default: this process's parent shell) holds ``card``."""
    RESERVATION_DIR.mkdir(parents=True, exist_ok=True)
    p = _path(card)
    payload = {
        "card": int(card),
        "pid": int(pid if pid is not None else os.getppid()),
        "note": note,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    p.write_text(json.dumps(payload, indent=1) + "\n")
    return p


def _ancestors(pid: int | None = None) -> set[int]:
    """This process's PID and every ancestor, read from /proc rather than assumed."""
    out: set[int] = set()
    cur = os.getpid() if pid is None else int(pid)
    for _ in range(64):  # a bounded walk; init is 1 and cycles cannot happen
        if cur <= 0 or cur in out:
            break
        out.add(cur)
        try:
            stat = Path(f"/proc/{cur}/stat").read_text()
            cur = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    return out


def release(card: int, pid: int | None = None) -> bool:
    """Drop a reservation, but NEVER SOMEONE ELSE'S LIVE ONE.

    THE RACE THIS CLOSES WAS OBSERVED. A readout driver was killed at 15:48; its EXIT trap ran
    ``release 1`` while it died, which landed AFTER a replacement driver had already taken card 1 at
    15:48:56, and deleted the replacement's reservation. The card then read as unheld while a job
    was on it, which is the exact failure the channel exists to prevent.

    So a release only proceeds when the reservation is the caller's to drop: either the stored PID
    is dead, which makes it stale, or it is this process or one of its ancestors, which is what a
    trap in the owning script looks like. A live reservation belonging to anyone else is refused.
    """
    p = _path(card)
    if not p.exists():
        return False
    try:
        owner = int(json.loads(p.read_text()).get("pid", -1))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        p.unlink()  # unreadable: it can protect nothing
        return True
    if _pid_alive(owner) and owner not in _ancestors(pid):
        return False
    p.unlink()
    return True


def held_cards() -> dict[int, dict]:
    """Cards with a LIVE reservation. A stale one, whose PID is gone, is removed and ignored."""
    out: dict[int, dict] = {}
    if not RESERVATION_DIR.is_dir():
        return out
    for p in sorted(RESERVATION_DIR.glob("card*.json")):
        try:
            d = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not _pid_alive(d.get("pid", -1)):
            try:
                p.unlink()
            except OSError:
                pass
            continue
        out[int(d["card"])] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hold", help="Declare a card held by a PID.")
    h.add_argument("card", type=int)
    h.add_argument("note")
    h.add_argument("--pid", type=int, default=None,
                   help="Owning PID; defaults to the calling shell, so the reservation dies with "
                        "the run rather than outliving it.")
    r = sub.add_parser("release", help="Drop a reservation, if it is the caller's to drop.")
    r.add_argument("card", type=int)
    r.add_argument("--pid", type=int, default=None,
                   help="Treat this PID's ancestry as the caller's, for a trap that runs after the "
                        "owning shell has already gone.")
    sub.add_parser("list", help="Show live reservations.")
    args = ap.parse_args()

    if args.cmd == "hold":
        p = hold(args.card, args.note, args.pid)
        print(f"[HELD] card {args.card} -> {p}")
    elif args.cmd == "release":
        if release(args.card, args.pid):
            print(f"[RELEASED] card {args.card}")
        else:
            held = held_cards().get(int(args.card))
            print(f"[REFUSED] card {args.card} is held by pid {held['pid']} ({held['note']}); "
                  "a live reservation belonging to another run is not yours to drop"
                  if held else f"[NOTHING TO RELEASE] card {args.card}")
    else:
        held = held_cards()
        print(json.dumps(held, indent=1) if held else "no live reservations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
