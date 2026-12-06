"""Operator accounts for the dashboard (S4PT-66; FR-34).

    python -m app.operators add <username>        create an account (asks for the password)
    python -m app.operators password <username>   set a new password
    python -m app.operators remove <username>     delete an account
    python -m app.operators list                  list the accounts

There is no sign-up page: the team creates the accounts. Usernames are 3-64 characters of
a-z, 0-9, ".", "_" and "-". Passwords need at least 10 characters and are stored only as
a salted scrypt hash (app/auth.py). In Docker Compose:

    docker compose exec backend python -m app.operators add operator1
"""

import argparse
import getpass
import sys

import psycopg

from app import auth
from app.db import connect


def normalize(username: str) -> str:
    return username.strip().lower()


def username_problem(username: str) -> str | None:
    if not auth.USERNAME_PATTERN.match(username):
        return "The username must be 3-64 characters of a-z, 0-9, '.', '_' and '-'."
    return None


def create(conn: psycopg.Connection, username: str, password: str) -> None:
    """Create an account; ValueError for an invalid name or password, or an existing name."""
    username = normalize(username)
    problem = username_problem(username) or auth.password_problem(password)
    if problem:
        raise ValueError(problem)
    row = conn.execute(
        "INSERT INTO operators (username, password_hash) VALUES (%s, %s) "
        "ON CONFLICT (username) DO NOTHING RETURNING username",
        (username, auth.hash_password(password)),
    ).fetchone()
    if row is None:
        raise ValueError(f"The operator {username!r} already exists.")


def set_password(conn: psycopg.Connection, username: str, password: str) -> None:
    problem = auth.password_problem(password)
    if problem:
        raise ValueError(problem)
    cursor = conn.execute(
        "UPDATE operators SET password_hash = %s WHERE username = %s",
        (auth.hash_password(password), normalize(username)),
    )
    if cursor.rowcount == 0:
        raise ValueError(f"There is no operator {normalize(username)!r}.")


def remove(conn: psycopg.Connection, username: str) -> None:
    cursor = conn.execute("DELETE FROM operators WHERE username = %s", (normalize(username),))
    if cursor.rowcount == 0:
        raise ValueError(f"There is no operator {normalize(username)!r}.")


def usernames(conn: psycopg.Connection) -> list[str]:
    return [row[0] for row in conn.execute("SELECT username FROM operators ORDER BY username")]


# Implements: FR-34 rev 1
def authenticate(conn: psycopg.Connection, username: str, password: str) -> str | None:
    """The normalized username if the password is right, otherwise None.

    An unknown username is checked against a dummy hash, so it takes as long as a wrong
    password and the answer does not tell which usernames exist.
    """
    username = normalize(username)
    row = conn.execute(
        "SELECT password_hash FROM operators WHERE username = %s", (username,)
    ).fetchone()
    if row is None:
        auth.verify_password(password, auth.dummy_hash())
        return None
    return username if auth.verify_password(password, row[0]) else None


def exists(conn: psycopg.Connection, username: str) -> bool:
    """Whether the account of a token still exists (a removed operator loses access)."""
    row = conn.execute("SELECT 1 FROM operators WHERE username = %s", (username,)).fetchone()
    return row is not None


def _ask_password() -> str:
    first = getpass.getpass("Password: ")
    if getpass.getpass("Repeat the password: ") != first:
        raise ValueError("The two passwords are not the same.")
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.operators",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "password", "remove"):
        commands.add_parser(name).add_argument("username")
    commands.add_parser("list")
    args = parser.parse_args(argv)

    try:
        with connect() as conn:
            if args.command == "add":
                create(conn, args.username, _ask_password())
                print(f"Operator {normalize(args.username)!r} created.")
            elif args.command == "password":
                set_password(conn, args.username, _ask_password())
                print(f"Password of {normalize(args.username)!r} changed.")
            elif args.command == "remove":
                remove(conn, args.username)
                print(f"Operator {normalize(args.username)!r} removed.")
            else:
                print("\n".join(usernames(conn)) or "No operators yet.")
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
