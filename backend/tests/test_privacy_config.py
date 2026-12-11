"""Configuration that keeps the drivers' coordinates out of logs (S4PT-65, I6, NFR-21)."""

import re
from pathlib import Path

CADDYFILE = Path(__file__).resolve().parents[2] / "caddy" / "Caddyfile"


# Tests: NFR-21 rev 1
def test_caddy_writes_no_access_log() -> None:
    """Caddy writes an access log only with a `log` directive. Positions are sent in
    request bodies, but an access log would still record every driver's requests."""
    lines = [line.split("#", 1)[0] for line in CADDYFILE.read_text("utf-8").splitlines()]

    assert not [line for line in lines if re.match(r"^\s*log(\s|\{|$)", line)]
