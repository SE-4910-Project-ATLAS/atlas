"""Password hashing and tokens of app/auth.py (S4PT-66); no database needed."""

import base64
import json
import logging
from datetime import UTC, datetime, timedelta

import jwt
import pytest

from app import auth

SECRET = "test-secret-for-the-dashboard-login-0123456789"


@pytest.fixture(autouse=True)
def jwt_secret(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.delenv("JWT_TTL_S", raising=False)
    auth.secret.cache_clear()
    yield
    auth.secret.cache_clear()


def test_a_password_matches_its_hash_and_nothing_else() -> None:
    stored = auth.hash_password("correct horse battery")

    assert auth.verify_password("correct horse battery", stored)
    assert not auth.verify_password("correct horse batterY", stored)
    assert not auth.verify_password("", stored)


def test_the_hash_is_salted_and_does_not_contain_the_password() -> None:
    first = auth.hash_password("correct horse battery")
    second = auth.hash_password("correct horse battery")

    assert first != second
    assert first.startswith("scrypt$")
    assert "correct horse battery" not in first


@pytest.mark.parametrize("stored", ["", "plain-text", "md5$abc", "scrypt$1$2$3$!!$!!", "scrypt$x"])
def test_a_malformed_hash_never_matches(stored: str) -> None:
    assert not auth.verify_password("anything", stored)


@pytest.mark.parametrize(
    ("password", "accepted"),
    [("short", False), ("a" * 9, False), ("a" * 10, True), ("a" * 128, True), ("a" * 129, False)],
)
def test_password_length_rule(password: str, accepted: bool) -> None:
    assert (auth.password_problem(password) is None) is accepted


# Tests: FR-34 rev 1
def test_a_token_gives_back_the_operator_and_its_expiry() -> None:
    now = datetime.now(UTC).replace(microsecond=0)

    token, expires = auth.issue_token("operator1", now=now)

    assert expires == now + timedelta(hours=8)
    assert auth.verify_token(token) == ("operator1", expires)


def test_the_token_lifetime_can_be_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_TTL_S", "60")
    now = datetime.now(UTC).replace(microsecond=0)

    _, expires = auth.issue_token("operator1", now=now)

    assert expires == now + timedelta(seconds=60)


def test_an_expired_token_is_refused() -> None:
    token, _ = auth.issue_token("operator1", now=datetime.now(UTC) - timedelta(hours=9))

    with pytest.raises(auth.InvalidToken):
        auth.verify_token(token)


def test_a_token_signed_with_another_secret_is_refused() -> None:
    other = jwt.encode(
        {"sub": "operator1", "iat": datetime.now(UTC), "exp": datetime.now(UTC) + timedelta(1)},
        "another-secret-that-is-long-enough-0123456789",
        algorithm="HS256",
    )

    with pytest.raises(auth.InvalidToken):
        auth.verify_token(other)


def _part(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode().rstrip("=")


def test_an_unsigned_token_is_refused() -> None:
    """A token with "alg": "none" must not be accepted (classic JWT attack)."""
    claims = {"sub": "operator1", "iat": 1, "exp": 4102444800}
    unsigned = f"{_part({'alg': 'none', 'typ': 'JWT'})}.{_part(claims)}.x"

    with pytest.raises(auth.InvalidToken):
        auth.verify_token(unsigned)


@pytest.mark.parametrize("claims", [{"sub": "operator1", "iat": 1}, {"iat": 1, "exp": 4102444800}])
def test_a_token_without_expiry_or_subject_is_refused(claims: dict) -> None:
    token = jwt.encode(claims, SECRET, algorithm="HS256")

    with pytest.raises(auth.InvalidToken):
        auth.verify_token(token)


@pytest.mark.parametrize("token", ["", "abc", "a.b.c", "not a token at all"])
def test_garbage_is_refused(token: str) -> None:
    with pytest.raises(auth.InvalidToken):
        auth.verify_token(token)


def test_a_short_secret_stops_the_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JWT_SECRET", "too-short")
    auth.secret.cache_clear()

    with pytest.raises(RuntimeError, match="at least 32"):
        auth.secret()


def test_without_a_secret_a_random_one_is_used(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("JWT_SECRET", "")
    auth.secret.cache_clear()

    with caplog.at_level(logging.WARNING, logger="atlas.auth"):
        first = auth.secret()

    assert len(first) >= auth.MIN_SECRET_LENGTH
    assert auth.secret() == first  # the same for the whole run
    assert "JWT_SECRET is not set" in caplog.text
