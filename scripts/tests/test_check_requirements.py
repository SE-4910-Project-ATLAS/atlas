"""Tests of scripts/check_requirements.py (S4PT-70)."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_requirements.py"
REPO_ROOT = SCRIPT.parents[1]

spec = importlib.util.spec_from_file_location("check_requirements", SCRIPT)
cr = importlib.util.module_from_spec(spec)
sys.modules["check_requirements"] = cr
spec.loader.exec_module(cr)

FUNCTIONAL = """# Functional requirements

## Backend

### FR-10 · rev 1
- Services: backend, dashboard

The system shall do ten.

### FR-02 · rev 1
- Services: vision-service

The system shall do two.
"""

NON_FUNCTIONAL = """# Non-functional requirements

### NFR-01 · rev 1
- Services: all

The system shall be fast.
"""


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    write(tmp_path, cr.SOURCE_FILES["FR"], FUNCTIONAL)
    write(tmp_path, cr.SOURCE_FILES["NFR"], NON_FUNCTIONAL)
    assert run(tmp_path, "--generate") == 0
    return tmp_path


def run(root: Path, *args: str) -> int:
    return cr.main(["--root", str(root), *args])


def check(root: Path) -> cr.Result:
    """Run the check steps and return the result instead of the exit code."""
    result = cr.Result()
    cr.parse_sources(root, result)
    cr.check_views(root, result)
    cr.scan_notes(root, result)
    return result


def kinds(result: cr.Result) -> list[tuple[str, str]]:
    return [(p.severity, p.kind) for p in result.problems]


# --- The real requirement files -------------------------------------------------------


def test_repository_sources_are_valid() -> None:
    result = cr.Result()
    cr.parse_sources(REPO_ROOT, result)
    assert result.errors == []
    assert {r.kind for r in result.requirements.values()} == {"FR", "NFR"}


def test_repository_views_are_up_to_date() -> None:
    result = cr.Result()
    cr.parse_sources(REPO_ROOT, result)
    cr.check_views(REPO_ROOT, result)
    assert result.errors == [], f"Run: {cr.GENERATE_CMD}"


# --- Service views --------------------------------------------------------------------


def test_clean_repository_passes(repo: Path) -> None:
    assert run(repo) == 0


def test_generate_is_deterministic(repo: Path) -> None:
    views = [repo / rel for rel in cr.expected_views({})]
    first = [p.read_bytes() for p in views]
    assert run(repo, "--generate") == 0
    assert [p.read_bytes() for p in views] == first


def test_view_lists_service_and_all_in_id_order(repo: Path) -> None:
    text = (repo / cr.VIEW_DIR / "backend.md").read_text(encoding="utf-8")
    assert text.startswith("> Generated – do not edit.")
    assert "### FR-10 · rev 1" in text
    assert "### FR-02" not in text  # vision-service only
    assert text.index("### FR-10") < text.index("### NFR-01")  # FR before NFR
    vision = (repo / cr.VIEW_DIR / "vision-service.md").read_text(encoding="utf-8")
    assert vision.index("### FR-02") < vision.index("### NFR-01")


def test_view_format(repo: Path) -> None:
    data = (repo / cr.VIEW_DIR / "dashboard.md").read_bytes()
    assert b"\r" not in data
    assert data.endswith(b"\n") and not data.endswith(b"\n\n")


def test_hand_edited_view_is_stale(repo: Path) -> None:
    path = repo / cr.VIEW_DIR / "backend.md"
    path.write_text(path.read_text(encoding="utf-8") + "extra\n", encoding="utf-8")
    result = check(repo)
    assert kinds(result) == [("error", "STALE")]
    assert cr.GENERATE_CMD in result.problems[0].message
    assert run(repo) == 1


def test_missing_and_extra_views_are_stale(repo: Path) -> None:
    (repo / cr.VIEW_DIR / "dashboard.md").unlink()
    write(repo, f"{cr.VIEW_DIR}/notes.md", "hand-written\n")
    assert kinds(check(repo)) == [("error", "STALE"), ("error", "STALE")]
    assert run(repo, "--generate") == 0
    assert not (repo / cr.VIEW_DIR / "notes.md").exists()
    assert run(repo) == 0


def test_source_change_without_generate_is_stale(repo: Path) -> None:
    path = repo / cr.SOURCE_FILES["FR"]
    text = path.read_text(encoding="utf-8").replace("do ten", "do 10")
    path.write_text(text, encoding="utf-8")
    assert ("error", "STALE") in kinds(check(repo))


# --- Source files ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("### FR-10 · rev 1\n- Services: backend\n", "Duplicate ID FR-10"),
        ("### FR-11\n- Services: backend\n", "no valid rev"),
        ("### FR-11 · rev 0\n- Services: backend\n", "no valid rev"),
        ("### FR-11 · rev 1\nNo services line.\n", "has no '- Services:' line"),
        ("### FR-11 · rev 1\n- Services: backend, server\n", "invalid Services value: server"),
        ("### FR-11 · rev 1\n- Services:\n", "invalid Services value: (empty)"),
        ("### FR-11 · rev 1\n- Services: all, backend\n", "'all' cannot be combined"),
        ("### FR-11 · rev 1\n- Services: backend, backend\n", "lists a service twice"),
        ("### NFR-09 · rev 1\n- Services: backend\n", "does not belong in"),
        ("### FR-7 · rev 1\n- Services: backend\n", "not a requirement"),
    ],
)
def test_source_errors(repo: Path, text: str, message: str) -> None:
    write(repo, cr.SOURCE_FILES["FR"], FUNCTIONAL + "\n" + text)
    result = cr.Result()
    cr.parse_sources(repo, result)
    assert [p.kind for p in result.errors] == ["SOURCE"]
    assert message in result.errors[0].message
    assert run(repo, "--generate") == 1  # nothing is generated from broken sources
    assert run(repo) == 1


# --- Notes in the code ----------------------------------------------------------------


def test_outdated_note_is_a_warning(repo: Path) -> None:
    write(repo, "backend/app/zones.py", "# Implements: FR-10 rev 1\n")
    path = repo / cr.SOURCE_FILES["FR"]
    text = path.read_text(encoding="utf-8").replace("FR-10 · rev 1", "FR-10 · rev 2")
    path.write_text(text, encoding="utf-8")
    assert run(repo, "--generate") == 0
    result = check(repo)
    assert kinds(result) == [("warning", "OUTDATED")]
    assert result.problems[0].file == "backend/app/zones.py"
    assert result.problems[0].line == 1
    assert run(repo) == 0  # warnings do not fail the check


@pytest.mark.parametrize(
    ("note", "kind"),
    [
        ("# Implements: FR-99 rev 1", "UNKNOWN"),
        ("# Implements: FR-1 rev 1", "UNKNOWN"),
        ("# Implements: FR-10 rev 2", "UNKNOWN"),
        ("# Tests: FR-10", "INVALID"),
    ],
)
def test_note_errors(repo: Path, note: str, kind: str) -> None:
    write(repo, "backend/tests/test_zones.py", f"\n{note}\n")
    result = check(repo)
    assert kinds(result) == [("error", kind)]
    assert result.problems[0].line == 2
    assert run(repo) == 1


def test_several_ids_in_one_note(repo: Path) -> None:
    write(repo, "dashboard/src/Map.jsx", "// Implements: FR-10 rev 1, NFR-01 rev 1\n")
    result = check(repo)
    assert result.problems == []
    assert set(result.implemented) == {"FR-10", "NFR-01"}


def test_not_covered(repo: Path) -> None:
    write(repo, "vision-service/tests/test_x.py", "# Tests: FR-02 rev 1\n")
    result = check(repo)
    assert [r.id for r in result.not_covered] == ["FR-10", "NFR-01"]


def test_skipped_paths_are_not_scanned(repo: Path) -> None:
    write(repo, "docs/requirements/README.md", "Example: Implements: FR-99 rev 1\n")
    write(repo, "AGENTS.md", "Example: Tests: FR-99\n")
    write(repo, "node_modules/pkg/index.js", "// Implements: FR-99 rev 1\n")
    assert check(repo).problems == []


def test_binary_files_are_ignored(repo: Path) -> None:
    (repo / "model.bin").write_bytes(b"\xff\xfe Implements: FR-99 rev 1")
    assert check(repo).problems == []


# --- Output in GitHub Actions ---------------------------------------------------------


def test_annotations_and_job_summary(
    repo: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = repo / "summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    write(repo, "backend/app/a.py", "x = 1\n# Implements: FR-99 rev 1\n")
    assert run(repo) == 1
    out = capsys.readouterr().out
    assert "::error file=backend/app/a.py,line=2,title=UNKNOWN::" in out
    assert "::notice title=NOT COVERED::" in out
    text = summary.read_text(encoding="utf-8")
    assert "## Requirements check" in text
    assert "❌ Failed" in text
    assert "`backend/app/a.py:2`" in text


def test_annotation_escaping() -> None:
    assert cr.escape_data("50%\nnext") == "50%25%0Anext"
    assert cr.escape_property("a:b,c") == "a%3Ab%2Cc"
