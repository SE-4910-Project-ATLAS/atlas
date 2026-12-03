"""Requirements traceability check (S4PT-70).

The requirements are mirrored from Confluence in docs/requirements/functional.md and
docs/requirements/non-functional.md. Each one has a heading `### FR-16 · rev 1` and a
`- Services:` line. Code refers to the requirement it implements with a comment
`Implements: FR-16 rev 1`; tests use `Tests: FR-16 rev 1`.

Usage (from the repository root, Python standard library only):

    python scripts/check_requirements.py             # check, used in CI
    python scripts/check_requirements.py --generate  # write docs/requirements/by-service/

Check mode reports:
    error    SOURCE     duplicate ID, missing rev, missing or invalid Services value
    error    STALE      a service view differs from what --generate would write
    error    UNKNOWN    a note names a requirement or rev that does not exist
    error    INVALID    a note has no rev
    warning  OUTDATED   a note names an older rev than the requirement has now
    info     NOT COVERED  a requirement without any Implements: or Tests: note

The exit code is 1 when there is at least one error. In GitHub Actions each problem is
also printed as an annotation, and the result is written to the job summary.
"""

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

SOURCE_FILES = {
    "FR": "docs/requirements/functional.md",
    "NFR": "docs/requirements/non-functional.md",
}
VIEW_DIR = "docs/requirements/by-service"
SERVICES = ("vision-service", "backend", "dashboard", "mobile-app")
ALL = "all"
GENERATE_CMD = "python scripts/check_requirements.py --generate"

# Files that describe the notes (and the tests of this script) are not scanned for notes.
SKIP_PATHS = (
    "docs/requirements",
    "scripts/check_requirements.py",
    "scripts/tests",
    "AGENTS.md",
    "CLAUDE.md",
    ".github/pull_request_template.md",
)
SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".dart_tool",
    "build",
    "dist",
}
MAX_FILE_BYTES = 1_000_000

HEADING_RE = re.compile(r"^###\s+(\S+)(.*)$")
ID_RE = re.compile(r"^(FR|NFR)-(\d{2,})$")
REV_RE = re.compile(r"^\s*·\s*rev\s+(\d+)\s*$")
SECTION_END_RE = re.compile(r"^#{1,3}\s")
SERVICES_RE = re.compile(r"^-\s*Services:(.*)$")
NOTE_ITEM = r"N?FR-\d+(?:\s+rev\s+\d+)?"
NOTE_RE = re.compile(rf"\b(Implements|Tests):\s*({NOTE_ITEM}(?:\s*,\s*{NOTE_ITEM})*)")
NOTE_ITEM_RE = re.compile(r"(N?FR-\d+)(?:\s+rev\s+(\d+))?")


@dataclass
class Requirement:
    id: str
    kind: str
    number: int
    rev: int
    services: tuple[str, ...]
    file: str
    line: int
    body: list[str]

    @property
    def sort_key(self) -> tuple[int, int]:
        return (0 if self.kind == "FR" else 1, self.number)


@dataclass
class Problem:
    severity: str  # "error" or "warning"
    kind: str
    file: str
    line: int
    message: str


@dataclass
class Result:
    requirements: dict[str, Requirement] = field(default_factory=dict)
    problems: list[Problem] = field(default_factory=list)
    implemented: dict[str, list[str]] = field(default_factory=dict)
    tested: dict[str, list[str]] = field(default_factory=dict)

    def error(self, kind: str, file: str, line: int, message: str) -> None:
        self.problems.append(Problem("error", kind, file, line, message))

    def warning(self, kind: str, file: str, line: int, message: str) -> None:
        self.problems.append(Problem("warning", kind, file, line, message))

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def not_covered(self) -> list[Requirement]:
        return [
            r
            for r in sorted(self.requirements.values(), key=lambda r: r.sort_key)
            if r.id not in self.implemented and r.id not in self.tested
        ]


# --- Source files ---------------------------------------------------------------------


def parse_sources(root: Path, result: Result) -> None:
    for kind, rel in SOURCE_FILES.items():
        path = root / rel
        if not path.is_file():
            result.error("SOURCE", rel, 1, f"Source file {rel} is missing.")
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, text in enumerate(lines):
            match = HEADING_RE.match(text)
            if match:
                parse_requirement(kind, rel, lines, index, match, result)


def parse_requirement(
    kind: str, rel: str, lines: list[str], index: int, match: re.Match[str], result: Result
) -> None:
    line_no = index + 1
    req_id, rest = match.group(1), match.group(2)
    id_match = ID_RE.match(req_id)
    if not id_match:
        result.error(
            "SOURCE",
            rel,
            line_no,
            f"Heading '{lines[index]}' is not a requirement. "
            f"Expected '### {kind}-01 · rev 1' (two-digit ID).",
        )
        return
    if id_match.group(1) != kind:
        result.error(
            "SOURCE",
            rel,
            line_no,
            f"{req_id} does not belong in {rel}; it belongs in {SOURCE_FILES[id_match.group(1)]}.",
        )
        return
    if req_id in result.requirements:
        first = result.requirements[req_id]
        result.error(
            "SOURCE", rel, line_no, f"Duplicate ID {req_id} (first at {first.file}:{first.line})."
        )
        return
    rev_match = REV_RE.match(rest)
    if not rev_match or int(rev_match.group(1)) < 1:
        result.error(
            "SOURCE",
            rel,
            line_no,
            f"{req_id} has no valid rev. Expected '### {req_id} · rev 1' (rev 1 or higher).",
        )
        return

    body: list[str] = []
    for text in lines[index + 1 :]:
        if SECTION_END_RE.match(text):
            break
        body.append(text.rstrip())
    while body and not body[-1]:
        body.pop()
    while body and not body[0]:
        body.pop(0)

    services = parse_services(req_id, rel, line_no, body, result)
    if services is None:
        return
    result.requirements[req_id] = Requirement(
        id=req_id,
        kind=kind,
        number=int(id_match.group(2)),
        rev=int(rev_match.group(1)),
        services=services,
        file=rel,
        line=line_no,
        body=body,
    )


def parse_services(
    req_id: str, rel: str, line_no: int, body: list[str], result: Result
) -> tuple[str, ...] | None:
    allowed = ", ".join((*SERVICES, ALL))
    lines = [text for text in body if SERVICES_RE.match(text)]
    if len(lines) != 1:
        problem = "has no" if not lines else "has more than one"
        result.error(
            "SOURCE", rel, line_no, f"{req_id} {problem} '- Services:' line. Allowed: {allowed}."
        )
        return None
    values = [v.strip() for v in SERVICES_RE.match(lines[0]).group(1).split(",")]
    values = [v for v in values if v]
    invalid = [v for v in values if v not in (*SERVICES, ALL)]
    if not values or invalid:
        shown = ", ".join(invalid) if invalid else "(empty)"
        result.error(
            "SOURCE",
            rel,
            line_no,
            f"{req_id} has an invalid Services value: {shown}. Allowed: {allowed}.",
        )
        return None
    if len(set(values)) != len(values):
        result.error("SOURCE", rel, line_no, f"{req_id} lists a service twice.")
        return None
    if ALL in values and len(values) > 1:
        result.error(
            "SOURCE", rel, line_no, f"{req_id}: 'all' cannot be combined with other services."
        )
        return None
    return tuple(values)


# --- Service views --------------------------------------------------------------------


def render_view(service: str, requirements: dict[str, Requirement]) -> str:
    selected = sorted(
        (r for r in requirements.values() if service in r.services or ALL in r.services),
        key=lambda r: r.sort_key,
    )
    out = [
        f"> Generated – do not edit. Source: `{SOURCE_FILES['FR']}` and "
        f"`{SOURCE_FILES['NFR']}`; after changing them run `{GENERATE_CMD}`.",
        "",
        f"# Requirements: {service}",
        "",
        f"The requirements whose Services line includes `{service}` or `all`, "
        "in ID order. Notes in the code: `Implements: FR-xx rev N`, "
        "in tests `Tests: FR-xx rev N` (see `docs/requirements/README.md`).",
    ]
    for kind, title in (("FR", "Functional requirements"), ("NFR", "Non-functional requirements")):
        group = [r for r in selected if r.kind == kind]
        if not group:
            continue
        out += ["", f"## {title}"]
        for req in group:
            out += ["", f"### {req.id} · rev {req.rev}", *req.body]
    return "\n".join(out) + "\n"


def expected_views(requirements: dict[str, Requirement]) -> dict[str, str]:
    return {f"{VIEW_DIR}/{s}.md": render_view(s, requirements) for s in SERVICES}


def check_views(root: Path, result: Result) -> None:
    expected = expected_views(result.requirements)
    for rel, content in expected.items():
        path = root / rel
        if not path.is_file():
            result.error("STALE", rel, 1, f"{rel} is missing. Run: {GENERATE_CMD}")
            continue
        actual = path.read_bytes().decode("utf-8", errors="replace")
        if actual != content:
            line = first_difference(actual, content)
            result.error(
                "STALE",
                rel,
                line,
                f"{rel} differs from the source files (first at line {line}). "
                f"Do not edit it by hand. Run: {GENERATE_CMD}",
            )
    view_dir = root / VIEW_DIR
    if view_dir.is_dir():
        for path in sorted(view_dir.iterdir()):
            rel = f"{VIEW_DIR}/{path.name}"
            if rel not in expected:
                result.error("STALE", rel, 1, f"{rel} is not a generated view. Run: {GENERATE_CMD}")


def first_difference(actual: str, expected: str) -> int:
    a, e = actual.split("\n"), expected.split("\n")
    for number, (x, y) in enumerate(zip(a, e, strict=False), start=1):
        if x != y:
            return number
    return min(len(a), len(e))


def write_views(root: Path, requirements: dict[str, Requirement]) -> list[str]:
    expected = expected_views(requirements)
    view_dir = root / VIEW_DIR
    view_dir.mkdir(parents=True, exist_ok=True)
    for path in view_dir.iterdir():
        if f"{VIEW_DIR}/{path.name}" not in expected and path.is_file():
            path.unlink()
    for rel, content in expected.items():
        (root / rel).write_bytes(content.encode("utf-8"))
    return list(expected)


# --- Notes in the code ----------------------------------------------------------------


def iter_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(
            d for d in dirnames if d not in SKIP_DIRS and not is_skipped(rel_dir + d)
        )
        for name in sorted(filenames):
            rel = rel_dir + name
            if not is_skipped(rel):
                yield rel, Path(dirpath) / name


def is_skipped(rel: str) -> bool:
    return any(rel == p or rel.startswith(p + "/") for p in SKIP_PATHS)


def scan_notes(root: Path, result: Result) -> None:
    for rel, path in iter_files(root):
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            data = path.read_bytes()
        except OSError:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for line_no, line in enumerate(text.splitlines(), start=1):
            for match in NOTE_RE.finditer(line):
                for item in NOTE_ITEM_RE.finditer(match.group(2)):
                    check_note(match.group(1), item, rel, line_no, result)


def check_note(note: str, item: re.Match[str], rel: str, line_no: int, result: Result) -> None:
    req_id, rev = item.group(1), item.group(2)
    req = result.requirements.get(req_id)
    if req is None:
        result.error(
            "UNKNOWN",
            rel,
            line_no,
            f"{note}: {req_id} is not a requirement (IDs have two digits, e.g. FR-01).",
        )
        return
    if rev is None:
        result.error(
            "INVALID", rel, line_no, f"{note}: {req_id} has no rev. Write '{req_id} rev {req.rev}'."
        )
        return
    target = result.implemented if note == "Implements" else result.tested
    target.setdefault(req_id, []).append(f"{rel}:{line_no}")
    if int(rev) > req.rev:
        result.error(
            "UNKNOWN",
            rel,
            line_no,
            f"{note}: {req_id} rev {rev} does not exist; the current rev is {req.rev}.",
        )
    elif int(rev) < req.rev:
        result.warning(
            "OUTDATED",
            rel,
            line_no,
            f"{note}: {req_id} rev {rev} is outdated; the requirement is now rev {req.rev}. "
            f"Check the code against {req.file}, then update the note.",
        )


# --- Output ---------------------------------------------------------------------------


def escape_data(value: str) -> str:
    return value.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def escape_property(value: str) -> str:
    return escape_data(value).replace(":", "%3A").replace(",", "%2C")


def report(result: Result) -> None:
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    for p in result.problems:
        if in_actions:
            print(
                f"::{p.severity} file={escape_property(p.file)},line={p.line},"
                f"title={escape_property(p.kind)}::{escape_data(p.message)}"
            )
        else:
            print(f"{p.severity.upper():8} {p.kind:9} {p.file}:{p.line}  {p.message}")

    fr = sum(1 for r in result.requirements.values() if r.kind == "FR")
    nfr = len(result.requirements) - fr
    warnings = len(result.problems) - len(result.errors)
    not_covered = result.not_covered
    print(
        f"\nRequirements: {fr} FR, {nfr} NFR. Errors: {len(result.errors)}. "
        f"Warnings: {warnings}. Not covered: {len(not_covered)}."
    )
    if not_covered:
        print("NOT COVERED: " + ", ".join(r.id for r in not_covered))
        if in_actions:
            print(
                f"::notice title=NOT COVERED::{len(not_covered)} requirements have no "
                "Implements: or Tests: note yet (information only, see the job summary)."
            )
    write_summary(result, fr, nfr)


def write_summary(result: Result, fr: int, nfr: int) -> None:
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not summary_path:
        return
    warnings = len(result.problems) - len(result.errors)
    not_covered = result.not_covered
    status = "❌ Failed" if result.errors else "✅ Passed"
    out = [
        "## Requirements check",
        "",
        f"{status}: {fr} FR and {nfr} NFR checked.",
        "",
        "| Result | Count | Effect |",
        "| --- | --- | --- |",
        f"| Errors (SOURCE, STALE, UNKNOWN, INVALID) | {len(result.errors)} | fails the check |",
        f"| OUTDATED | {warnings} | warning |",
        f"| NOT COVERED | {len(not_covered)} | information |",
    ]
    if result.problems:
        out += ["", "| Severity | Type | File | Message |", "| --- | --- | --- | --- |"]
        for p in result.problems:
            message = p.message.replace("|", "\\|")
            out.append(f"| {p.severity} | {p.kind} | `{p.file}:{p.line}` | {message} |")
    if not_covered:
        out += [
            "",
            f"<details><summary>NOT COVERED ({len(not_covered)})</summary>",
            "",
            ", ".join(r.id for r in not_covered),
            "",
            "</details>",
        ]
    with open(summary_path, "a", encoding="utf-8") as handle:
        handle.write("\n".join(out) + "\n")


# --- Main -----------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Requirements traceability check (S4PT-70).")
    parser.add_argument(
        "--generate", action="store_true", help=f"write the service views in {VIEW_DIR}/"
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="repository root (default: the parent of scripts/)",
    )
    args = parser.parse_args(argv)
    root = args.root.resolve()

    result = Result()
    parse_sources(root, result)

    if args.generate:
        if result.errors:
            report(result)
            print("Not generated: fix the source files first.")
            return 1
        for rel in write_views(root, result.requirements):
            print(f"Wrote {rel}")
        return 0

    if not any(p.kind == "SOURCE" for p in result.errors):
        check_views(root, result)
    scan_notes(root, result)
    report(result)
    return 1 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())
