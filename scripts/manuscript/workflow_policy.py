"""Shared manuscript checks and bounded recovery for local agent and Codex hooks."""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WRITING_CORPUS = ROOT.parent / "writing-style"
MAX_PAYLOAD = 4 * 1024 * 1024
MAX_HANDOFF = 64 * 1024
EVENTS = {
    "SessionStart",
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "Stop",
    "PreCompact",
    "PostCompact",
}
EDIT_ROUTE = (
    "The Word master is docs/manuscript/manuscript.docx. Edit through an explicit apply script "
    "using scripts/manuscript/docx_lib.py and the shared edit gate; preview before saving. "
    "Shell commands receive a reminder and an after-write check, not comprehensive write interception. "
    "A mechanical check pass does not establish scientific completeness or compliance with the "
    "full writing corpus. Do not reactivate historical goals or jobs from recovery text."
)


class HookRefusal(RuntimeError):
    """A check failed, could not run, or encountered an unsupported manuscript write."""


@dataclass(frozen=True)
class DocumentFindings:
    refusals: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def evaluate_document(root: Path, master: Path) -> DocumentFindings:
    """Call existing validators on the same prose, math and citation surfaces as Docx.save()."""
    try:
        from checks import (
            REFUSE,
            check_citation_store,
            check_citations,
            check_math_numbers,
            check_numbers,
            check_style,
        )
        from docx_lib import Docx
        from docx_validate import validate
        from review import review

        ledger = root / "docs/manuscript/number_ledger.json"
        if not ledger.is_file():
            raise HookRefusal(f"number ledger is missing: {ledger}")
        package = validate(master)
        if package:
            return DocumentFindings(tuple("package: " + item for item in package))
        doc = Docx(master)
        listing = doc.listing()
        prose = doc.body_prose() + "\n\n" + "\n\n".join(doc.footnote_text())
        math = "\n".join(p.math for p in listing if p.math)
        findings = (
            check_style(prose)
            + check_numbers(prose, ledger, root)
            + check_math_numbers(math, ledger, root)
            + check_citations(doc.field_keys(), root / "docs/manuscript/references.ris",
                              doc.bibliography().values())
            + check_citation_store(doc.citation_tags(), doc.bibliography())
            + review(master)
        )
        return DocumentFindings(
            tuple(str(f) for f in findings if f.severity == REFUSE),
            tuple(str(f) for f in findings if f.severity != REFUSE),
        )
    except HookRefusal:
        raise
    except Exception as exc:
        raise HookRefusal(
            f"manuscript validators could not complete ({type(exc).__name__}: {exc}); "
            "no successful check was recorded"
        ) from exc


def _signature(path: Path) -> list[int] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def source_paths(root: Path) -> list[Path]:
    """Files whose changes invalidate checks or recovery freshness."""
    paths = [
        root / p
        for p in (
            "docs/manuscript/manuscript.docx",
            "docs/manuscript/number_ledger.json",
            "docs/manuscript/number_sources.json",
            "docs/manuscript/references.ris",
            "docs/manuscript/canonical_terms.json",
            "docs/manuscript/literature_coverage.json",
            "docs/results/2026-08-26-findings-inventory.md",
            "AGENTS.md",
            "agent.md",
            ".codex/hooks.json",
            ".codex/hooks/manuscript.py",
            ".agent/settings.json",
            ".agent/settings.local.json",
            ".agent/hooks/docx_guard.py",
            ".agent/hooks/manuscript_stop_gate.py",
        )
    ]
    paths.extend(sorted((root / "scripts/manuscript").glob("*.py")))
    paths.extend(
        WRITING_CORPUS / name
        for name in (
            "README.md",
            "Scientific_Manuscript_Writing_and_Editing_Standard.docx",
            "yasser-iturria-medina.md",
            "joon-hong-editing.md",
            "review.md",
            "llm-speak.md",
        )
    )
    return sorted(set(paths))


def _artifact_paths(value: object, root: Path) -> set[Path]:
    out: set[Path] = set()
    if isinstance(value, dict):
        if "literature" not in value and isinstance(value.get("artifact"), str):
            out.add(root / value["artifact"])
        for child in value.values():
            out.update(_artifact_paths(child, root))
    elif isinstance(value, list):
        for child in value:
            out.update(_artifact_paths(child, root))
    return out


def fingerprint(root: Path) -> dict[str, list[int] | None]:
    """Stat source and ledger artifact inputs without parsing the Word package."""
    paths = source_paths(root)
    ledger = root / "docs/manuscript/number_ledger.json"
    if not ledger.is_file():
        raise HookRefusal(f"number ledger is missing: {ledger}")
    try:
        entries = json.loads(ledger.read_text(encoding="utf-8"))
        if not isinstance(entries, dict):
            raise TypeError("ledger must be a JSON object")
        paths.extend(sorted(_artifact_paths(entries, root)))
        return {str(p): _signature(p) for p in sorted(set(paths))}
    except Exception as exc:
        raise HookRefusal(
            f"checker inputs could not be read ({type(exc).__name__}: {exc})"
        ) from exc


def check_changed(root: Path, *, force: bool = False) -> tuple[str, ...]:
    """Cache successful complete evaluations only; failed checks are retried."""
    master = root / "docs/manuscript/manuscript.docx"
    if not master.is_file():
        raise HookRefusal(f"manuscript master is missing or unreadable: {master}")
    stamp = root / ".scratchpad/manuscript_workflow_checked.json"
    try:
        before = fingerprint(root)
        try:
            record = json.loads(stamp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if (
            not force
            and isinstance(record, dict)
            and record.get("version") == 1
            and record.get("fingerprint") == before
        ):
            return ()
        captured_out, captured_err = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(captured_out),
            contextlib.redirect_stderr(captured_err),
        ):
            result = evaluate_document(root, master)
        if captured_out.getvalue() or captured_err.getvalue():
            raise HookRefusal(
                "a validator emitted unexpected output: "
                + (captured_err.getvalue() + captured_out.getvalue())[:1000]
            )
        if result.refusals:
            details = "\n  ".join(result.refusals[:15])
            raise HookRefusal(
                f"Mechanical manuscript checks found {len(result.refusals)} refusal(s):"
                f"\n  {details}\nFix or report these findings. This is not a scientific "
                "completion gate."
            )
        if fingerprint(root) != before:
            raise HookRefusal(
                "manuscript or checker inputs changed during validation; "
                "no successful stamp was written; retry against the current files"
            )
        stamp.parent.mkdir(parents=True, exist_ok=True)
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=stamp.parent,
                prefix=".manuscript-check-",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump({"version": 1, "fingerprint": before}, stream, sort_keys=True)
                stream.write("\n")
            os.replace(temporary, stamp)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return result.warnings
    except HookRefusal:
        raise
    except Exception as exc:
        raise HookRefusal(
            f"manuscript check could not complete ({type(exc).__name__}: {exc}); "
            "retry is required"
        ) from exc


def _snippet(path: Path, limit: int) -> str:
    try:
        with path.open("rb") as stream:
            raw = stream.read(limit + 1)
        text = raw[:limit].decode("utf-8", errors="replace")
        return text + (
            "\n[Excerpt ends here; read the full file.]" if len(raw) > limit else ""
        )
    except OSError as exc:
        raise HookRefusal(f"recovery source cannot be read: {path} ({exc})") from exc


def recovery_context(root: Path, *, concise: bool = False) -> str:
    pieces = [
        "Manuscript recovery excerpts; read governing sources in full when relevant. "
        + EDIT_ROUTE
    ]
    if not concise:
        for name, budget in (("AGENTS.md", 4000), ("agent.md", 12000)):
            pieces.append(name + "\n" + _snippet(root / name, budget))
    pieces.append(
        "docs/handoffs/CURRENT.md\n"
        + _snippet(root / "docs/handoffs/CURRENT.md", 2500 if concise else 8000)
    )
    return "\n\n".join(pieces)


def validate_handoff(root: Path) -> None:
    """Check recovery fields and filesystem freshness without inferring completion."""
    path = root / "docs/handoffs/CURRENT.md"
    text = _snippet(path, MAX_HANDOFF)
    if path.stat().st_size > MAX_HANDOFF:
        raise HookRefusal(
            "CURRENT.md exceeds the bounded current-state budget; preserve historical "
            "checkpoints separately and replace the current handoff"
        )
    required = {
        "objective": r"\bobjective\b",
        "completed commits": r"\bcommits?\b",
        "dirty paths and ownership": r"\bdirty\b[\s\S]*\bowner(?:ship|s)?\b|"
        r"\bowner(?:ship|s)?\b[\s\S]*\bdirty\b",
        "validations": r"\bvalidations?\b|\bchecks\b",
        "open decisions": r"\bdecisions?\b",
        "next actions": r"\bnext\b",
        "absolute tool paths": r"/[^\s`]+/(?:uv|python(?:3(?:\.\d+)?)?|node)\b",
    }
    missing = [
        label
        for label, regex in required.items()
        if not re.search(regex, text, re.IGNORECASE)
    ]
    newest = [
        p
        for p in source_paths(root)
        if p.exists() and p.stat().st_mtime_ns > path.stat().st_mtime_ns
    ]
    if missing or newest:
        details = ["missing " + ", ".join(missing)] if missing else []
        details += (
            ["older than " + ", ".join(str(p) for p in newest[:8])] if newest else []
        )
        raise HookRefusal(
            "Update docs/handoffs/CURRENT.md before compaction: " + "; ".join(details)
        )


def _leaf(name: str) -> str:
    return name.rsplit(".", 1)[-1].rsplit("__", 1)[-1]


def protect_direct_write(payload: dict, root: Path) -> str:
    """Reject declared native file-tool targets in the manuscript Word directory."""
    name = payload.get("tool_name")
    if not isinstance(name, str):
        raise HookRefusal("tool_name must be a string")
    tool = _leaf(name)
    ti = payload.get("tool_input")
    if not isinstance(ti, dict):
        if tool in {"Bash", "exec_command", "shell_command", "apply_patch"}:
            raise HookRefusal(f"{tool} tool_input must be an object")
        return ""
    if tool in {"Bash", "exec_command", "shell_command"}:
        command = ti.get("command", ti.get("cmd"))
        if not isinstance(command, str):
            raise HookRefusal("Bash requires a command string")
        return (
            EDIT_ROUTE
            if any(
                t in command
                for t in (".docx", "scripts/manuscript/", "scripts/audit/apply_")
            )
            else ""
        )
    paths = []
    if tool == "apply_patch":
        patch = ti.get("command", ti.get("input", ti.get("patch")))
        if not isinstance(patch, str):
            raise HookRefusal("apply_patch requires a command string")
        paths = re.findall(
            r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$",
            patch,
            re.MULTILINE,
        )
    elif tool in {
        "Write",
        "Edit",
        "MultiEdit",
        "NotebookEdit",
        "write_file",
        "edit_file",
        "delete_file",
        "remove_file",
        "move_file",
        "rename_file",
        "create_file",
        "update_file",
        "append_file",
        "replace_file",
        "write",
        "edit",
        "delete",
        "remove",
        "move",
        "rename",
        "create",
        "append",
    }:
        paths = [
            ti[k]
            for k in (
                "file_path",
                "path",
                "new_path",
                "destination",
                "move_to",
                "source_path",
                "destination_path",
                "target_path",
                "old_path",
                "from_path",
                "to_path",
            )
            if k in ti
        ]
    cwd = Path(payload.get("cwd") or root)
    watched = (root / "docs/manuscript").resolve()
    for raw in paths:
        if not isinstance(raw, str):
            raise HookRefusal("native write target must be a string")
        lexical = Path(os.path.abspath(cwd / raw.strip()))
        target = lexical.resolve()
        if (lexical.suffix.lower() == ".docx" and lexical.is_relative_to(watched)) or (
            target.suffix.lower() == ".docx" and target.is_relative_to(watched)
        ):
            raise HookRefusal(
                "Direct native edits of manuscript .docx files are refused. "
                + EDIT_ROUTE
            )
    return ""


def _context(event: str, text: str) -> dict | None:
    if not text:
        return None
    if event == "Stop":
        return {"systemMessage": text}
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": text}}


def handle(payload: dict, root: Path = ROOT) -> dict | None:
    event = payload.get("hook_event_name")
    if event not in EVENTS:
        raise HookRefusal(f"unsupported hook event: {event!r}")
    if event in {"SessionStart", "PostCompact", "UserPromptSubmit"}:
        return _context(
            event, recovery_context(root, concise=event == "UserPromptSubmit")
        )
    if event == "PreCompact":
        validate_handoff(root)
        return None
    if event == "PreToolUse":
        return _context(event, protect_direct_write(payload, root))
    if event == "Stop":
        active = payload.get("stop_hook_active", False)
        if not isinstance(active, bool):
            raise HookRefusal("stop_hook_active must be boolean")
        if active:
            return {
                "systemMessage": "This turn was already continued by a Stop hook. "
                "Unresolved findings remain unresolved; this release does not certify completion."
            }
    warnings = check_changed(root)
    text = "\n".join(warnings[:12])
    return _context(event, "Manuscript mechanical warnings:\n" + text) if text else None


def cli(platform: str, event_override: str | None = None) -> int:
    """Translate the shared policy into the documented hook response contract."""
    payload: dict = {}
    try:
        raw = sys.stdin.buffer.read(MAX_PAYLOAD + 1)
        if len(raw) > MAX_PAYLOAD:
            raise HookRefusal("hook payload exceeds 4 MiB")
        if not raw.strip() and platform == "agent" and event_override:
            payload = {"hook_event_name": event_override, "cwd": str(ROOT)}
        else:
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise HookRefusal("hook payload must be one JSON object")
            payload = value
        if platform == "codex":
            cwd = payload.get("cwd")
            if not isinstance(cwd, str) or not Path(cwd).is_absolute():
                raise HookRefusal("native hook cwd must be an absolute path")
        if (
            event_override
            and payload.get("hook_event_name", event_override) != event_override
        ):
            raise HookRefusal("hook event does not match this adapter")
        if event_override:
            payload["hook_event_name"] = event_override
        captured_out, captured_err = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(captured_out),
            contextlib.redirect_stderr(captured_err),
        ):
            response = handle(payload)
        if captured_out.getvalue() or captured_err.getvalue():
            raise HookRefusal(
                "a validator emitted unexpected output: "
                + (captured_err.getvalue() + captured_out.getvalue())[:1000]
            )
        if response is not None:
            print(json.dumps(response))
        return 0
    except Exception as exc:  # noqa: BLE001
        message = f"manuscript workflow: {type(exc).__name__}: {exc}"
        if platform == "codex" and payload.get("hook_event_name") == "PreCompact":
            print(
                json.dumps(
                    {"continue": False, "stopReason": message, "systemMessage": message}
                )
            )
            return 0
        print(message, file=sys.stderr)
        return 2
