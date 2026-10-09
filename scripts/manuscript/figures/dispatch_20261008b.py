"""Schema dispatch for the 20261008b (v3) render selection inside ``framework_portfolio.py``.

``framework_portfolio.py`` gains two insertion-only blocks delimited by
``# 20261008b dispatch begin/end``, each nested inside an existing ``# 8 October dispatch``
block. Consequences, each tested:

* 7 October: ``run_frozen_20261007.strip_dispatch`` removes the whole 8 October blocks,
  nested lines included, so the 7 October pinned bytes are recovered as before.
* 8 October: ``strip_20261008b`` removes only the nested blocks and recovers the bytes the
  8 October selection pins. ``load_selection_v2_live`` is the 8 October loader with that one
  allowance for that one file; every other check is the 8 October loader's.
* 20261008b: a v3 contract loads through ``render_selection_20261008b`` and renders through
  ``framework_portfolio_20261008b.render_portfolio``.

While a v3 contract is live, an older contract may render only outside the canonical
figure folder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CANON = ROOT / "outputs/canonical/manuscript_figures"
FRAMEWORK = (HERE / "framework_portfolio.py").resolve()
V2_SCHEMA = "reader-revision-render-selection-v2"
V3_SCHEMA = "reader-revision-render-selection-v3"
BEGIN = b"    # 20261008b dispatch begin\n"
END = b"    # 20261008b dispatch end\n"


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strip_20261008b(data: bytes) -> bytes:
    """Remove every delimited 20261008b block, markers included."""
    out = []
    while BEGIN in data:
        head, rest = data.split(BEGIN, 1)
        if END not in rest:
            raise ValueError("Unterminated 20261008b dispatch block")
        out.append(head)
        data = rest.split(END, 1)[1]
    return b"".join(out) + data


def selection_schema(publication: dict, root=ROOT):
    reference = publication.get("render_selection_contract")
    if reference is None:
        return None
    return json.loads((Path(root) / reference["path"]).read_bytes()).get("schema")


import render_selection_20261008 as _v2  # noqa: E402

_V2_LOAD = _v2.load_selection  # bound at import, so a caller that patches the module cannot recurse


def load_selection_v2_live(publication: dict, root=ROOT):
    """The 8 October loader, accepting ``framework_portfolio.py`` only if stripping the
    20261008b blocks gives its pinned bytes; the pin returned is the live digest."""
    v2 = _v2
    original = v2.sha

    def tolerant(path):
        if Path(path).resolve() == FRAMEWORK:
            return hashlib.sha256(strip_20261008b(FRAMEWORK.read_bytes())).hexdigest()
        return original(path)

    v2.sha = tolerant
    try:
        data, pins = _V2_LOAD(publication, root)
    finally:
        v2.sha = original
    if str(FRAMEWORK) in pins:
        pins[str(FRAMEWORK)] = original(FRAMEWORK)
    return data, pins


def configure_loader(publication: dict, root, current):
    """The loader ``configure_publication`` should use for this contract."""
    schema = selection_schema(publication, root)
    if schema == V3_SCHEMA:
        from render_selection_20261008b import load_selection
        return load_selection
    if schema == V2_SCHEMA:
        return load_selection_v2_live
    return current


def live_schema():
    return selection_schema(json.loads((HERE / "publication_contract.json").read_bytes()))


def guard_canonical(publication_path, destination):
    destination = Path(destination).resolve()
    if (Path(publication_path).resolve() != (HERE / "publication_contract.json").resolve()
            and (destination == CANON.resolve() or CANON.resolve() in destination.parents)
            and live_schema() == V3_SCHEMA):
        raise ValueError("An older contract renders outside the canonical folder while the 20261008b contract is live")


def render_override(publication: dict, root, publication_path, destination):
    """A render function for v2/v3 contracts, or None to keep the original 7 October body."""
    schema = selection_schema(publication, root)
    if schema == V3_SCHEMA:
        from framework_portfolio_20261008b import render_portfolio
        return render_portfolio
    guard_canonical(publication_path, destination)
    if schema == V2_SCHEMA:
        def render_v2(builder, destination, mains, supplements, path):
            import framework_portfolio_20261008 as v2_portfolio

            loader = v2_portfolio.selection.load_selection
            v2_portfolio.selection.load_selection = load_selection_v2_live
            try:
                return v2_portfolio.render_portfolio(builder, destination, mains, supplements, path)
            finally:
                v2_portfolio.selection.load_selection = loader
        return render_v2
    return None
