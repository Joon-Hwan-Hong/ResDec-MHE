"""The 7 October pipeline after the 8 October dispatch insertions.

The 7 October selection pins the exact bytes of ``framework_portfolio.py`` and sixteen
other modules. On 8 October ``framework_portfolio.py`` gained two insertion-only blocks
delimited by ``# 8 October dispatch begin/end``; every other pinned module is unchanged.
For a 7 October contract the ordinary entrypoints use ``load_selection_live``: the 7
October loader's checks, where ``framework_portfolio.py`` passes only if removing the
delimited blocks recovers its pinned bytes. Nothing else in that pipeline differs.

``scripts/manuscript/figures_20261007/`` preserves the complete figure folder as it was
(``FROZEN_MANIFEST.json``), at the same depth as the live folder so every module's
``parents[3]`` is the project root. ``main``/``run`` execute that frozen copy
byte-identically: a child process puts it first on ``sys.path`` and runs its
``build_portfolio.py``, with the 7 October loader's code-pin lookup reading the frozen
files that execute. Frozen output must go outside the canonical figure folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FROZEN = ROOT / "scripts/manuscript/figures_20261007"
LIVE = "scripts/manuscript/figures/"
CANON = ROOT / "outputs/canonical/manuscript_figures"
UV = Path("/home/bic/joonh/.local/bin/uv")
V1_SCHEMA = "reader-revision-render-selection-v1"
V2_SCHEMA = "reader-revision-render-selection-v2"
DISPATCH_BEGIN = b"    # 8 October dispatch begin\n"
DISPATCH_END = b"    # 8 October dispatch end\n"
DISPATCH_EXTENDED = {"scripts/manuscript/figures/framework_portfolio.py"}
V1_FAMILIES = {f"figure{n}": f"figure{n}" for n in range(1, 7)} | {
    "supplementary4": "supplementary/figure_S1", "supplementary2": "supplementary/figure_S2",
    "supplementary3": "supplementary/figure_S3", "supplementary8": "supplementary/figure_S4",
    "supplementary10": "supplementary/figure_S5", "supplementary7": "supplementary/figure_S6",
}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_manifest() -> dict:
    manifest = json.loads((FROZEN / "FROZEN_MANIFEST.json").read_text())
    for relative, digest in manifest["files"].items():
        if sha(FROZEN / relative) != digest:
            raise ValueError(f"Frozen 7 October file changed: {relative}")
    selection = json.loads((FROZEN / "reader_revision_selection_20261007.json").read_text())
    for relative, digest in selection["code_sha256"].items():
        if manifest["files"].get(relative.removeprefix(LIVE)) != digest:
            raise ValueError(f"Frozen copy does not carry the 7 October pinned bytes: {relative}")
    return manifest


def selection_schema(publication: dict, root=ROOT):
    """Schema of the render selection a publication contract names (None if it names none)."""
    reference = publication.get("render_selection_contract")
    if reference is None:
        return None
    return json.loads((Path(root) / reference["path"]).read_bytes()).get("schema")


def strip_dispatch(data: bytes) -> bytes:
    """Remove every delimited 8 October dispatch block, markers included."""
    out = []
    while DISPATCH_BEGIN in data:
        head, rest = data.split(DISPATCH_BEGIN, 1)
        if DISPATCH_END not in rest:
            raise ValueError("Unterminated 8 October dispatch block")
        out.append(head)
        data = rest.split(DISPATCH_END, 1)[1]
    return b"".join(out) + data


def load_selection_live(publication: dict, root=ROOT):
    """The 7 October loader for the live tree, allowing only the delimited dispatch insertions."""
    return load_selection(publication, root, code="live")


def guard_canonical(publication_path, destination):
    """A 7 October contract may not overwrite canonical plates once the 8 October contract is live."""
    default = HERE / "publication_contract.json"
    destination = Path(destination).resolve()
    if (Path(publication_path).resolve() != default.resolve()
            and (destination == CANON.resolve() or CANON.resolve() in destination.parents)
            and selection_schema(json.loads(default.read_bytes())) == V2_SCHEMA):
        raise ValueError("A 7 October contract renders outside the canonical folder while the 8 October contract is live")


def load_selection(publication: dict, root=ROOT, code="frozen"):
    """``render_selection_20261007.load_selection`` with an explicit code-pin source.

    ``code="frozen"`` checks pinned modules against the frozen copies and keys their pins
    by those files (the frozen run). ``code="live"`` checks the live files, accepting a
    dispatch-extended module only when stripping its delimited blocks gives the pinned
    bytes, and keys pins by the live bytes that execute. Every other check is the 7 October
    loader's.
    """
    root = Path(root).resolve()
    reference = publication.get("render_selection_contract")
    if reference is None:
        return None, {}
    path = (root / reference["path"]).resolve()
    if sha(path) != reference["sha256"]:
        raise ValueError("Reviewed render-selection contract changed")
    data = json.loads(path.read_text())
    if data.get("schema") != V1_SCHEMA or set(data.get("routes", {})) != set(V1_FAMILIES):
        raise ValueError("Render selection must name the twelve reviewed figure families")
    pins = {str(path): reference["sha256"]}
    files = frozen_manifest()["files"] if code == "frozen" else None
    for relative, expected in data["code_sha256"].items():
        if code == "frozen":
            if not relative.startswith(LIVE) or files.get(relative.removeprefix(LIVE)) != expected:
                raise ValueError(f"Reviewed renderer/runtime source changed: {relative}")
            pins[str((FROZEN / relative.removeprefix(LIVE)).resolve())] = expected
            continue
        full = (root / relative).resolve()
        live = full.read_bytes()
        digest = hashlib.sha256(live).hexdigest()
        if digest != expected and not (relative in DISPATCH_EXTENDED
                                       and hashlib.sha256(strip_dispatch(live)).hexdigest() == expected):
            raise ValueError(f"Reviewed renderer/runtime source changed: {relative}")
        pins[str(full)] = digest
    for name, record in data["source_files"].items():
        full = (root / record["path"]).resolve()
        if sha(full) != record["sha256"]:
            raise ValueError(f"Reviewed display-source manifest changed: {name}")
        pins[str(full)] = record["sha256"]
    for name, record in data["source_bundles"].items():
        bundle = (root / record["path"]).resolve()
        manifest_path = bundle / "bundle_manifest.json"
        if sha(manifest_path) != record["manifest_sha256"]:
            raise ValueError(f"Reviewed display bundle manifest changed: {name}")
        pins[str(manifest_path)] = record["manifest_sha256"]
        manifest = json.loads(manifest_path.read_text())
        for relative, expected in manifest["files"].items():
            full = (bundle / relative).resolve()
            if not full.is_relative_to(bundle) or sha(full) != expected:
                raise ValueError(f"Reviewed display bundle source changed: {name}/{relative}")
            pins[str(full)] = expected
        for relative, expected in manifest.get("runtime_shared_modules", {}).items():
            full = (root / relative).resolve()
            if sha(full) != expected:
                raise ValueError(f"Immutable display runtime changed: {relative}")
            pins[str(full)] = expected
    for key, route in data["routes"].items():
        if route["family_key"] != key or route["display_key"] != V1_FAMILIES[key]:
            raise ValueError(f"Scientific family/display key mismatch: {key}")
        if route["mode"] not in {"base", "external"}:
            raise ValueError(f"Unreviewed renderer mode: {key}")
        if route["mode"] == "external":
            renderer = route["renderer"]
            if Path(renderer).name != renderer or not renderer.endswith(".py"):
                raise ValueError(f"Renderer must be a pinned local Python module: {key}")
            if f"{LIVE}{renderer}" not in data["code_sha256"]:
                raise ValueError(f"Renderer is not code-pinned: {key}")
            if route["output_arg"] not in {"--out", "--output"}:
                raise ValueError(f"Unsupported renderer output argument: {key}")
            for item in route["arguments"]:
                if isinstance(item, dict) and set(item) not in ({"bundle"}, {"source_file"}):
                    raise ValueError(f"Unreviewed renderer source reference: {key}")
            for field in ("contract_file", "caption_file", "asset_stem"):
                relative = Path(route[field])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(f"Renderer output must stay in its stage: {key}")
    return data, pins


def validate_selection(publication: dict, root=ROOT) -> dict:
    """Pins of a 7 October contract's selection, checked against the frozen code."""
    return load_selection(publication, root, code="frozen")[1]


def is_frozen_contract(path) -> bool:
    """True when ``path`` holds exactly the frozen 7 October publication contract."""
    return Path(path).is_file() and sha(path) == frozen_manifest()["publication_contract_sha256"]


def run(arguments: list[str], output_dir: Path) -> Path:
    output_dir = Path(output_dir).resolve()
    if output_dir == CANON.resolve() or CANON.resolve() in output_dir.parents:
        raise ValueError("The 7 October pipeline writes outside the canonical figure folder; pass --output-dir")
    if not output_dir.is_relative_to(ROOT):
        raise ValueError("The 7 October source map records project-relative paths; output must be inside the project")
    frozen_manifest()
    subprocess.run([str(UV), "run", "--no-sync", "--quiet", str(ROOT / ".venv/bin/python"), str(Path(__file__).resolve()),
                    "--inner", "--output-dir", str(output_dir), "--", *arguments], check=True, cwd=ROOT)
    return output_dir


def inner(arguments: list[str], output_dir: Path):
    frozen_manifest()
    sys.path[:] = [str(FROZEN)] + [p for p in sys.path if Path(p or ".").resolve() != HERE]
    import render_selection_20261007 as frozen_loader

    if Path(frozen_loader.__file__).resolve().parent != FROZEN:
        raise ValueError("The frozen 7 October loader was not the one imported")
    frozen_loader.load_selection = load_selection
    sys.argv = [str(FROZEN / "build_portfolio.py"), *arguments, "--output-dir", str(output_dir)]
    runpy.run_path(str(FROZEN / "build_portfolio.py"), run_name="__main__")
    live = [m.__file__ for m in list(sys.modules.values())
            if getattr(m, "__file__", None) and Path(m.__file__).resolve().parent == HERE
            and Path(m.__file__).resolve() != Path(__file__).resolve()]
    files = frozen_manifest()["files"]
    drift = [f for f in live if files.get(Path(f).name) != sha(f)]
    if drift:
        raise ValueError(f"Live modules with non-frozen bytes were imported: {drift}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inner", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("build_arguments", nargs=argparse.REMAINDER,
                        help="Arguments for the frozen build_portfolio.py after --, e.g. -- --main 2")
    args = parser.parse_args(argv)
    extra = [a for a in args.build_arguments if a != "--"]
    if args.inner:
        inner(extra, args.output_dir.resolve())
        return 0
    print(json.dumps({"output": str(run(extra, args.output_dir))}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
