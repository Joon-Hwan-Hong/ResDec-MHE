"""Export project-scoped visible Codex messages for the author's agent handoff.

The raw session stays in place. Export only user messages and visible assistant
commentary/final text, with source byte offsets. Tool output, internal reasoning,
system/developer instructions and compaction machinery are not conversation prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def export(source: Path, destination: Path) -> dict:
    with source.open("rb") as handle:
        metadata = json.loads(handle.readline())
    payload = metadata.get("payload", {})
    if metadata.get("type") != "session_meta" or payload.get("cwd") != str(ROOT):
        raise ValueError("Session metadata does not identify this project")
    if payload.get("source") != "cli":
        raise ValueError("Select the main CLI session; reviewer sessions belong in the index")
    boundary = source.stat().st_size
    digest, counts = hashlib.sha256(), Counter()
    entries, index, skipped = [], [], Counter()
    consumed = 0
    with source.open("rb") as handle:
        while consumed < boundary:
            offset = consumed
            raw = handle.readline(boundary - consumed)
            if not raw or not raw.endswith(b"\n"):
                break  # an actively appended partial record belongs to the next snapshot
            consumed += len(raw)
            digest.update(raw)
            record = json.loads(raw)
            item = record.get("payload", {})
            if record.get("type") != "response_item" or item.get("type") != "message":
                continue
            role, phase = item.get("role"), item.get("phase")
            if role not in {"user", "assistant"}:
                continue
            if role == "assistant" and phase not in {None, "commentary", "final", "final_answer"}:
                skipped["nonvisible_assistant_channel"] += 1
                continue
            message = "\n".join(block.get("text", "") for block in item.get("content", [])
                                if block.get("type") in {"input_text", "output_text"})
            if not message.strip():
                continue
            if role == "user" and message.startswith("# AGENTS.md instructions"):
                skipped["injected_project_instructions"] += 1
                continue
            counts[role] += 1
            ordinal = len(entries) + 1
            timestamp = record.get("timestamp", "unrecorded")
            heading = f"## {ordinal:03d} — {role} / {phase or 'message'} — {timestamp}"
            entries.append(heading + "\n\n" + message.rstrip() + "\n")
            index.append(dict(entry=ordinal, role=role, phase=phase, timestamp=timestamp,
                              source_byte_offset=offset, source_byte_length=len(raw),
                              message_id=item.get("id"), characters=len(message)))
    destination.mkdir(parents=True, exist_ok=True)
    preamble = (
        "# Codex user and visible assistant transcript\n\n"
        "Historical conversation, in source order. Author instructions are role=user; "
        "assistant statements are historical claims to check against current files. "
        "Read CURRENT.md and the agent takeover handoff before using this history.\n\n"
        f"Project: `{ROOT}`. Main session: `{payload.get('id')}`. "
        f"Original JSONL: `{source}`. Snapshot prefix: {consumed} bytes.\n\n"
    )
    transcript = destination / "user_assistant_transcript.md"
    transcript.write_text(preamble + "\n".join(entries))
    manifest = dict(project=str(ROOT), session_id=payload.get("id"), source=str(source),
                    snapshot_utc=datetime.now(timezone.utc).isoformat(),
                    source_prefix_bytes=consumed, source_prefix_sha256=digest.hexdigest(),
                    visible_message_count=len(entries), role_counts=dict(counts),
                    skipped=dict(skipped), transcript=str(transcript),
                    transcript_sha256=hashlib.sha256(transcript.read_bytes()).hexdigest(),
                    entries=index)
    (destination / "main_session_index.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {key: value for key, value in manifest.items() if key != "entries"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.source.resolve(), args.out.resolve()), indent=2))


if __name__ == "__main__":
    main()
