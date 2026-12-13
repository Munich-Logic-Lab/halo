"""Pack coding-agent session logs into the redacted trajectories archive that competition/submission.yaml lists.

Every log is copied with secrets, email addresses, embedded images and opaque blobs masked; trufflehog then scans
the copies, and each secret it still finds is masked until a scan comes back clean. A secret it cannot mask stops
the run. A Claude Code session brings its subagents' logs along.
"""

import argparse
import json
import logging
import lzma
import re
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

MASK = "[redacted]"
ARCHIVE_LIMIT_BYTES = 10_000_000  # the competition App leaves out a file over 10 MB
SCAN_PASSES = 3
_BLOB_MIN_CHARS = 1000
_BLOB = re.compile(r"[A-Za-z0-9+/=_-]+")
_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}(T[0-9:.]+Z?)?")
_AGENT_DIRS = {".claude": "claude-code", ".codex": "codex"}
_PATTERNS = (
    ("data-url", re.compile(r"data:[\w/+.-]+;base64,[A-Za-z0-9+/=]{100,}"), "[data url removed]"),
    ("private-key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), MASK),
    (
        "token",
        re.compile(
            r"\b(?:sk-(?:or-v1-|ant-|proj-)?[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}"
            r"|github_pat_[A-Za-z0-9_]{30,}|(?:AKIA|ASIA)[0-9A-Z]{16}|a[ks]-[A-Za-z0-9]{20,}|dtn_[A-Za-z0-9]{20,}"
            r"|xox[abposr]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,})"
        ),
        MASK,
    ),
    ("bearer", re.compile(r"(?i)\b(bearer\s+)[\w.~+/=-]{16,}"), rf"\1{MASK}"),
    ("url-password", re.compile(r"(\b[a-z][a-z0-9+.-]*://[^/\s:@]+:)[^@\s/]{4,}(@)"), rf"\1{MASK}\2"),
    (
        "assignment",
        # A key ending in a secret word, then a value holding a digit: tokenizer settings such as
        # `pad_token: "<|endoftext|>"` or `max_tokens: 4096` keep their values.
        re.compile(
            r"(?i)(\b[a-z0-9_]*(?:api_?key|token|secret|password|passwd|access_key|credentials?)[\"']?\s*[:=]\s*[\"']?)"
            r"(?=[\w\-+/=.:]*\d)[\w\-+/=.:]{12,}"
        ),
        rf"\1{MASK}",
    ),
    ("wandb-login", re.compile(r"(wandb login\s+)[0-9a-f]{40}"), rf"\1{MASK}"),
    (
        "email",
        re.compile(r"\b(?!git@|noreply@anthropic\.com)[\w.%+-]+@[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b"),
        "[email]",
    ),
)


def mask_text(text: str, counts: Counter) -> str:
    """Return text with secrets and email addresses masked, or a placeholder when the whole text is one blob."""
    if len(text) >= _BLOB_MIN_CHARS and _BLOB.fullmatch(text):
        counts["blob"] += 1
        return f"[blob removed: {len(text)} chars]"
    for name, pattern, replacement in _PATTERNS:
        text, hits = pattern.subn(replacement, text)
        counts[name] += hits
    return text


def mask_value(value, counts: Counter):
    """Return a parsed JSON value with every string in it passed through mask_text."""
    if isinstance(value, str):
        return mask_text(value, counts)
    if isinstance(value, list):
        return [mask_value(item, counts) for item in value]
    if isinstance(value, dict):
        return {key: mask_value(item, counts) for key, item in value.items()}
    return value


def named_session_files(session: Path) -> list[tuple[str, Path]]:
    """Return (archive name, file) pairs for one session log or folder, with a Claude Code session's subagents."""
    if session.is_dir():
        return [(f"{session.name}/{file.relative_to(session)}", file) for file in sorted(session.rglob("*.jsonl"))]
    if not session.is_file():
        raise FileNotFoundError(f"no session log at {session}")
    subagents = sorted((session.with_suffix("") / "subagents").glob("*.jsonl"))
    return [(session.name, session)] + [(f"{session.stem}/subagents/{file.name}", file) for file in subagents]


def _agent(file: Path) -> str:
    return next((label for folder, label in _AGENT_DIRS.items() if folder in file.parts), "other")


def _models(record: dict) -> set[str]:
    holders = (record.get("message"), record.get("payload"))
    return {
        holder["model"]
        for holder in holders
        if isinstance(holder, dict) and isinstance(holder.get("model"), str) and not holder["model"].startswith("<")
    }


def _save_masked_copy(source: Path, target: Path, until: str | None, counts: Counter) -> dict:
    """Write source's entries to target masked, only those stamped before `until` when it is set; return a summary."""
    target.parent.mkdir(parents=True, exist_ok=True)
    kept = dropped = 0
    stamps, models = [], set()
    with source.open(encoding="utf-8", errors="replace") as src, target.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except ValueError:
                record = None
            stamp = record.get("timestamp") if isinstance(record, dict) else None
            if until is not None and not (isinstance(stamp, str) and stamp < until):
                dropped += 1
                continue
            if record is None:
                counts["unparsed-line"] += 1
                dst.write(mask_text(line.rstrip("\n"), counts) + "\n")
            else:
                dst.write(json.dumps(mask_value(record, counts), ensure_ascii=False, separators=(",", ":")) + "\n")
                if isinstance(record, dict):
                    models |= _models(record)
            if isinstance(stamp, str):
                stamps.append(stamp)
            kept += 1
    return {
        "lines": kept,
        "dropped_lines": dropped,
        "first": min(stamps, default=None),
        "last": max(stamps, default=None),
        "models": sorted(models),
    }


def save_masked_copies(sessions: list[Path], cuts: dict[Path, str], root: Path) -> tuple[list[dict], Counter]:
    """Write masked copies of the sessions under root/sessions; return their index and the masks applied by kind."""
    counts, index = Counter(), []
    for session in sessions:
        until = cuts.get(session.resolve())
        for name, source in named_session_files(session):
            agent = _agent(source.resolve())
            member = Path("sessions") / agent / name
            target = root / member
            if target.exists():
                raise ValueError(f"two session logs map to {member}: pass each session once")
            summary = _save_masked_copy(source, target, until, counts)
            if summary["lines"]:
                index.append({"file": member.as_posix(), "agent": agent, **summary})
            else:
                target.unlink()
    if not index:
        raise ValueError("no session entry is left to pack")
    return index, counts


def _resolve_cuts(values: list[str], sessions: list[Path]) -> dict[Path, str]:
    known = {session.resolve() for session in sessions}
    cuts = {}
    for value in values:
        file, separator, stamp = value.rpartition("=")
        if not separator or not _TIMESTAMP.fullmatch(stamp):
            raise ValueError(f"--until takes FILE=TIME with an ISO 8601 UTC time, got {value!r}")
        path = Path(file).expanduser().resolve()
        if path not in known:
            raise ValueError(f"--until names {file}, which is not one of the sessions to pack")
        cuts[path] = stamp
    return cuts


def _describe(finding: dict, root: Path) -> str:
    where = finding.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {})
    file = Path(where.get("file", "?"))
    shown = file.relative_to(root) if file.is_relative_to(root) else file
    return f"{finding.get('DetectorName', 'unknown')} in {shown}:{where.get('line', '?')}"


def _scan(trufflehog: str, root: Path) -> list[dict]:
    """Return trufflehog's findings under root; no secret is sent to its provider for verification."""
    result = subprocess.run(
        [trufflehog, "filesystem", str(root), "--json", "--no-verification", "--no-update"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"trufflehog exited with {result.returncode}: {result.stderr.strip()[-1000:]}")
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def _parsed_lines(text: str) -> int:
    count = 0
    for line in text.splitlines():
        try:
            json.loads(line)
        except ValueError:
            continue
        count += 1
    return count


def _secret_forms(finding: dict) -> set[str]:
    raws = [raw for raw in (finding.get("Raw"), finding.get("RawV2")) if raw and len(raw) >= 8]
    return {form for raw in raws for form in (raw, json.dumps(raw, ensure_ascii=False)[1:-1])}


def mask_findings(findings: list[dict], root: Path) -> None:
    """Mask every finding's secret in every staged file; raise for one no file holds verbatim or masking would break."""
    texts = {file: file.read_text(encoding="utf-8") for file in root.rglob("*") if file.is_file()}
    forms = [_secret_forms(finding) for finding in findings]
    present = {form for group in forms for form in group if any(form in text for text in texts.values())}
    unmasked = [finding for finding, group in zip(findings, forms, strict=True) if not group & present]
    if unmasked:
        raise RuntimeError(
            "trufflehog found secrets no staged file holds verbatim; mask them at the source and rerun: "
            + ", ".join(_describe(finding, root) for finding in unmasked)
        )
    for file, text in texts.items():
        masked = text
        for form in sorted(present, key=len, reverse=True):
            masked = masked.replace(form, MASK)
        if masked == text:
            continue
        if _parsed_lines(masked) != _parsed_lines(text):
            raise RuntimeError(f"masking a trufflehog finding broke a JSON entry in {file.relative_to(root)}")
        file.write_text(masked, encoding="utf-8")


def _scan_until_clean(trufflehog: str, root: Path) -> Counter:
    """Mask what trufflehog finds under root until a scan comes back clean; return the masks by detector."""
    masked = Counter()
    for attempt in range(SCAN_PASSES + 1):
        findings = _scan(trufflehog, root)
        if not findings:
            return masked
        if attempt == SCAN_PASSES:
            raise RuntimeError(
                f"trufflehog still finds secrets after {SCAN_PASSES} masking passes: "
                + ", ".join(_describe(finding, root) for finding in findings)
            )
        masked.update(finding.get("DetectorName", "unknown") for finding in findings)
        mask_findings(findings, root)
    return masked


def _anonymous(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    return info


def _save_archive(root: Path, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:xz", preset=9 | lzma.PRESET_EXTREME) as tar:
        tar.add(root, arcname=root.name, filter=_anonymous)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sessions", nargs="+", type=Path, help="session logs (.jsonl) or folders of them")
    parser.add_argument(
        "--out", type=Path, required=True, help="archive to write: competition/trajectories/<handle>.tar.xz"
    )
    parser.add_argument("--trufflehog", default="trufflehog", help="path of the trufflehog binary")
    parser.add_argument(
        "--until",
        action="append",
        default=[],
        metavar="FILE=TIME",
        help="keep only the entries of session FILE, and of its subagents, stamped before TIME (ISO 8601, UTC)",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sessions = [session.expanduser() for session in args.sessions]
    cuts = _resolve_cuts(args.until, sessions)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "trajectories"
        index, counts = save_masked_copies(sessions, cuts, root)
        detected = _scan_until_clean(args.trufflehog, root)
        # The index holds only file names, times and model names, and is written after the scan: a masked false
        # positive such as a session ID would otherwise rename the entry that points at its log.
        (root / "index.json").write_text(json.dumps(index, indent=1) + "\n", encoding="utf-8")
        _save_archive(root, args.out)
    logger.info(
        "packed %d logs, %d entries kept, %d dropped by --until",
        len(index),
        sum(entry["lines"] for entry in index),
        sum(entry["dropped_lines"] for entry in index),
    )
    logger.info("masked: %s", ", ".join(f"{kind} {n}" for kind, n in sorted(counts.items()) if n) or "nothing")
    logger.info(
        "masked after trufflehog: %s", ", ".join(f"{kind} {n}" for kind, n in sorted(detected.items())) or "nothing"
    )
    size = args.out.stat().st_size
    logger.info("wrote %s, %.2f MB", args.out, size / 1e6)
    if size > ARCHIVE_LIMIT_BYTES:
        logger.warning("over 10 MB: upload it to Hugging Face and list its https://huggingface.co/ address instead")
    logger.info("names, account names and anything else personal stay in: read the logs before they go public")


if __name__ == "__main__":
    main()
