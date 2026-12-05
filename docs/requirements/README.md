# Requirements in the repository

The functional and non-functional requirements are kept in Confluence (Functional
Requirements; Acceptance Criteria & Non-Functional Requirements). This folder mirrors them
with a revision number, so that a team member or an AI agent can see in the repository
which code and tests a requirement change affects (S4PT-70).

| File | What it is | Edited by |
| --- | --- | --- |
| `functional.md` | FR-01 … FR-48 (source file) | hand, only to mirror Confluence |
| `non-functional.md` | NFR-01 … NFR-25 (source file) | hand, only to mirror Confluence |
| `by-service/<service>.md` | The requirements of one service (generated view) | the script, never by hand |

## Format of a requirement

```markdown
### FR-16 · rev 1
- Services: backend
```

- **ID:** stable, two digits (`FR-16`, `NFR-09`). FRs are in `functional.md`, NFRs in
  `non-functional.md`.
- **rev:** starts at 1. Increase it by 1 only when the **meaning** changes (also the
  verification, acceptance criterion or test method), not for typos or formatting.
- **Services:** one or more of `vision-service`, `backend`, `dashboard`, `mobile-app`,
  separated by commas, or `all` alone. A requirement is listed in the view of every
  service it names; `all` lists it in every view.

## Notes in the code

Code that implements a requirement has a comment with the rev it was written for; tests
have a `Tests:` note:

```python
# Implements: FR-16 rev 1
def select_drivers(zone, event): ...

# Tests: FR-16 rev 1
def test_driver_behind_the_vehicle_is_not_selected(): ...
```

- One note per function, class, module or test, not per line. Several IDs in one note are
  separated by commas: `Implements: FR-16 rev 1, NFR-10 rev 1`.
- Any comment style works (`#`, `//`, `/* */`, `<!-- -->`); the check looks for the text
  `Implements:` or `Tests:` followed by the ID and the rev.
- Existing code gets notes when it is next changed; there is no need to add them all at
  once.

## The check: `scripts/check_requirements.py`

```bash
python scripts/check_requirements.py             # check (also runs in CI)
python scripts/check_requirements.py --generate  # write the views in by-service/
```

Python 3 standard library only; run it from any folder.

| Result | Meaning | In CI |
| --- | --- | --- |
| SOURCE | Duplicate ID, missing rev, or missing or invalid `Services:` value in a source file | error, fails |
| STALE | A view in `by-service/` differs from what `--generate` would write | error, fails |
| UNKNOWN | A note names a requirement or a rev that does not exist | error, fails |
| INVALID | A note has no rev (`Implements: FR-16`) | error, fails |
| OUTDATED | A note names an older rev than the requirement has now | warning |
| NOT COVERED | A requirement has no `Implements:` or `Tests:` note yet | information |

OUTDATED is only a warning, so that a requirement change does not block unrelated Pull
Requests. In GitHub Actions each problem is shown as an annotation next to the code in
"Files changed", and the result is written as a table to the job summary.

Files that explain the notes are not scanned: this folder, `AGENTS.md`, `CLAUDE.md`, the
PR template and the script with its tests.

## Workflows

**A requirement changed in Confluence**

1. Mirror the change in `functional.md` or `non-functional.md`; increase the rev if the
   meaning changed.
2. Run `python scripts/check_requirements.py --generate` and commit the source file and
   the views together.
3. Run the check. OUTDATED shows the code and tests written for the old rev. Update them
   (in the same or a follow-up issue), then update the notes to the new rev.

**Implementing a requirement**

1. Read `by-service/<service>.md` for the service you work on.
2. Add `Implements:` and `Tests:` notes with the current rev.
3. List the requirement IDs under "Requirements" in the Pull Request description.

**Never** edit `by-service/` by hand, and never change a requirement to match the code:
change the code, or raise the question in the team.
