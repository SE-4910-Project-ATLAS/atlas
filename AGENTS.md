# Instructions for AI agents and contributors

ATLAS is a monorepo; see `README.md` for the structure, the workflow (Jira issue →
branch → Pull Request) and how to run the checks. This file holds the rules that AI
agents (and people) must follow. `CLAUDE.md` only imports this file, so the rules are
kept in one place.

## Requirements

The requirements are mirrored from Confluence in `docs/requirements/` (details in
`docs/requirements/README.md`).

- **Reading:** before working on a service, read `docs/requirements/by-service/<service>.md`
  (`vision-service`, `backend`, `dashboard` or `mobile-app`).
- **Implementing:** code that implements a requirement gets a comment
  `Implements: FR-16 rev 1`, tests get `Tests: FR-16 rev 1`, with the current rev from the
  requirement heading. One note per function, module or test, not per line.
- **OUTDATED:** when the check reports an outdated note, update the code first so that it
  meets the current text of the requirement, then update the note to the new rev. Never
  only change the rev number.
- **Editing requirements:** only to mirror a change that was already made in Confluence.
  Edit only `docs/requirements/functional.md` or `non-functional.md`, increase the rev by
  1 if the meaning changed, then run `python scripts/check_requirements.py --generate`.
- **Never:**
  - edit files in `docs/requirements/by-service/` directly; they are generated;
  - change a requirement to match the code; change the code, or ask instead.
- **Before finishing:** run `python scripts/check_requirements.py`; it must report no
  errors.
