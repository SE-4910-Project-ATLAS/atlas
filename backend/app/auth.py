"""Password hashing, the JWT of the dashboard login (S4PT-66; FR-34, NFR-22, D4) and the
token of the driver app (S4PT-65; I6).

This module has no database code, so it can be tested on its own; the operator accounts
are in app/operators.py.

Passwords are stored as a salted scrypt hash (Python standard library). The token is a JWT
signed with HS256 and JWT_SECRET; it holds the operator's username (`sub`), the time it was
issued (`iat`) and the time it expires (`exp`).

A driver token is a JWT of the same kind for one installation of the driver app: `sub` is
the random driver_id and `role` is "driver". An operator token has no `role`, so neither
kind of token is accepted where the other is expected.

Settings (environment):
    JWT_SECRET  at least 32 characters, shared privately in the team (never committed).
                When it is empty, the backend makes a random secret at start and logs a
                warning: logins then end when the backend restarts, which is fine for
                development but not for the demo.
    JWT_TTL_S   how long a token is valid, in seconds (default 28800 = 8 hours, one shift)
    DRIVER_TOKEN_TTL_DAYS  how long a driver token is valid, in days (default 365)
"""

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
from datetime import UTC, datetime, timedelta
from functools import cache

import jwt

log = logging.getLogger("atlas.auth")

ALGORITHM = "HS256"
MIN_SECRET_LENGTH = 32
DEFAULT_TTL_S = 8 * 60 * 60
DEFAULT_DRIVER_TTL_DAYS = 365
DRIVER_ROLE = "driver"

USERNAME_PATTERN = re.compile(r"^[a-z0-9._-]{3,64}$")  # same rule as the operators table
DRIVER_ID_PATTERN = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 128

# scrypt cost: 2^14 x 8 x 128 bytes = 16 MiB of memory and about 50 ms per hash.
_SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_LEN = 2**14, 8, 1, 32


class InvalidToken(Exception):
    """A token that is missing, malformed, expired or not signed with JWT_SECRET."""


# Passwords


def hash_password(password: str) -> str:
    """A salted scrypt hash: scrypt$N$r$p$<salt>$<hash> (base64)."""
    salt = secrets.token_bytes(16)
    digest = _scrypt(password, salt, _SCRYPT_N, _SCRYPT_R, _SCRYPT_P, _SCRYPT_LEN)
    return "$".join(
        ["scrypt", str(_SCRYPT_N), str(_SCRYPT_R), str(_SCRYPT_P), _b64(salt), _b64(digest)]
    )


def verify_password(password: str, stored: str) -> bool:
    """Whether `password` matches the stored hash; False for a malformed hash."""
    try:
        name, n, r, p, salt, expected = stored.split("$")
        if name != "scrypt":
            return False
        expected_bytes = _unb64(expected)
        digest = _scrypt(password, _unb64(salt), int(n), int(r), int(p), len(expected_bytes))
    except ValueError:
        return False
    return hmac.compare_digest(digest, expected_bytes)


@cache
def dummy_hash() -> str:
    """A hash to check against when the username does not exist, so that a login takes
    the same time for an unknown user and a wrong password (no user enumeration)."""
    return hash_password(secrets.token_urlsafe(16))


def password_problem(password: str) -> str | None:
    """Why a new password is not accepted, or None."""
    if len(password) < MIN_PASSWORD_LENGTH:
        return f"The password must have at least {MIN_PASSWORD_LENGTH} characters."
    if len(password) > MAX_PASSWORD_LENGTH:
        return f"The password must have at most {MAX_PASSWORD_LENGTH} characters."
    return None


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int, length: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=length, maxmem=64 * 2**20
    )


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.b64decode(text.encode("ascii"), validate=True)


# Tokens


@cache
def secret() -> str:
    """JWT_SECRET, or a random secret for this run when it is empty (see the module doc)."""
    configured = os.environ.get("JWT_SECRET", "")
    if not configured:
        log.warning(
            "JWT_SECRET is not set; using a random secret, so logins end when the backend "
            "restarts. Set JWT_SECRET in .env for the demo."
        )
        return secrets.token_urlsafe(48)
    if len(configured) < MIN_SECRET_LENGTH:
        raise RuntimeError(f"JWT_SECRET must have at least {MIN_SECRET_LENGTH} characters")
    return configured


def token_ttl() -> timedelta:
    return timedelta(seconds=int(os.environ.get("JWT_TTL_S", DEFAULT_TTL_S)))


def issue_token(username: str, now: datetime | None = None) -> tuple[str, datetime]:
    """A signed token for the operator and the time it expires."""
    issued = (now or datetime.now(UTC)).replace(microsecond=0)
    expires = issued + token_ttl()
    claims = {"sub": username, "iat": issued, "exp": expires}
    return jwt.encode(claims, secret(), algorithm=ALGORITHM), expires


def verify_token(token: str) -> tuple[str, datetime]:
    """The username and the expiry time of a valid token; InvalidToken otherwise.

    Only HS256 is accepted, so a token with "alg": "none" or another algorithm is refused.
    """
    try:
        claims = jwt.decode(
            token, secret(), algorithms=[ALGORITHM], options={"require": ["sub", "iat", "exp"]}
        )
    except jwt.PyJWTError as error:
        raise InvalidToken(str(error)) from None
    if "role" in claims:  # a driver token
        raise InvalidToken("not an operator token")
    username = claims["sub"]
    if not isinstance(username, str) or not USERNAME_PATTERN.match(username):
        raise InvalidToken("invalid subject")
    return username, datetime.fromtimestamp(claims["exp"], UTC)


def driver_token_ttl() -> timedelta:
    return timedelta(days=int(os.environ.get("DRIVER_TOKEN_TTL_DAYS", DEFAULT_DRIVER_TTL_DAYS)))


def issue_driver_token(driver_id: str, now: datetime | None = None) -> tuple[str, datetime]:
    """A signed token for one installation of the driver app and the time it expires."""
    issued = (now or datetime.now(UTC)).replace(microsecond=0)
    expires = issued + driver_token_ttl()
    claims = {"sub": driver_id, "role": DRIVER_ROLE, "iat": issued, "exp": expires}
    return jwt.encode(claims, secret(), algorithm=ALGORITHM), expires


def verify_driver_token(token: str) -> tuple[str, datetime]:
    """The driver_id and the expiry time of a valid driver token; InvalidToken otherwise.

    An operator token (no `role`) is refused.
    """
    try:
        claims = jwt.decode(
            token,
            secret(),
            algorithms=[ALGORITHM],
            options={"require": ["sub", "role", "iat", "exp"]},
        )
    except jwt.PyJWTError as error:
        raise InvalidToken(str(error)) from None
    if claims["role"] != DRIVER_ROLE:
        raise InvalidToken("not a driver token")
    driver_id = claims["sub"]
    if not isinstance(driver_id, str) or not DRIVER_ID_PATTERN.match(driver_id):
        raise InvalidToken("invalid subject")
    return driver_id, datetime.fromtimestamp(claims["exp"], UTC)
